"""Canonical V15 evaluation, with immutable Hub data and bounded head projections."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers

from . import scoring
from .benchmark_data import BLIMP, load_hf_benchmarks


MC_NORMALIZED = ("arc_easy", "arc_challenge", "openbookqa", "hellaswag")
BENCHMARK_KEYS = (*MC_NORMALIZED, "winogrande", "boolq", "mmlu", "lambada", "blimp", "wikitext103", "gsm8k")
EXPECTED_COUNTS = dict(zip(BENCHMARK_KEYS, (2376, 1172, 500, 10042, 1267, 3270, 14042, 5153, 670, 1147070, 200),
                           strict=True))
DATA_SHA256 = "873833dfd5bdfbb50e56b79477cfc7370ee7d567b663e0f14d9784828b83438a"
MAX_TOKENS = 4096
GSM_BATCH_SIZE = 16
WIKITEXT_WINDOW = 1024
WIKITEXT_STRIDE = 512
WIKITEXT_BATCH_SIZE = 4


def evaluation_contract(data, *, dtype="bf16", logit_chunk=scoring.LOGIT_CHUNK):
    def sha256_file(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    source = Path(__file__)
    return dict(
        version=1,
        sources={p.name: sha256_file(p) for p in
                 (source, source.with_name("benchmark_data.py"), source.with_name("scoring.py"), BLIMP)},
        data_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        counts={key: len(items) for key, items in data.items()}, dtype=dtype,
        prompts="uniform raw completion; MC 0-shot; GSM8K fixed 4-shot",
        max_tokens=MAX_TOKENS, gsm8k_n=len(data.get("gsm8k", ())), gsm_batch_size=GSM_BATCH_SIZE,
        gsm_max_new_tokens=scoring.GSM_MAX_NEW_TOKENS, wikitext_window=WIKITEXT_WINDOW,
        wikitext_stride=WIKITEXT_STRIDE, wikitext_batch_size=WIKITEXT_BATCH_SIZE, logit_chunk=logit_chunk,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__),
    )


def require_canonical_data(contract):
    if contract["counts"] != EXPECTED_COUNTS or contract["data_sha256"] != DATA_SHA256:
        raise ValueError(f"V15 data differs from the canonical counts or SHA-256: {contract['data_sha256']}")


@torch.inference_mode()
def evaluate_all(model, tokenizer, data, device, *, dump_path=None, logit_chunk=scoring.LOGIT_CHUNK):
    """Evaluate the 11 V15 suites in canonical order."""
    device = torch.device(device)
    training = model.training
    model.eval()
    result = {}
    scoring.release_memory(device)
    try:
        for name in BENCHMARK_KEYS:
            print(f"[V15] {name}", flush=True)
            if name == "wikitext103":
                result[name] = scoring.score_sliding_ppl(
                    model, tokenizer, data[name], device, window=WIKITEXT_WINDOW,
                    stride=WIKITEXT_STRIDE, batch_size=WIKITEXT_BATCH_SIZE, logit_chunk=logit_chunk,
                )
            elif name == "gsm8k":
                result[name] = scoring.eval_gsm8k_4shot(
                    model, tokenizer, data[name], device, batch_size=GSM_BATCH_SIZE, dump_path=dump_path,
                )
            else:
                evaluate = (scoring.eval_mc_continuations if name in MC_NORMALIZED
                            else getattr(scoring, f"eval_{name}"))
                result[name] = evaluate(model, tokenizer, data[name], device, MAX_TOKENS, logit_chunk=logit_chunk)
        return result
    finally:
        model.train(training)
        scoring.release_memory(device)
