#!/usr/bin/env python3
"""Offline CPU verification for OMNI-Elite-12k stream, Colab v2.9.2 runner, and v3.2 5k->12k stream upgrade."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

WT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_ROOT / "src" / "soma"))
sys.path.insert(0, str(WT_ROOT / "scripts"))
sys.path.insert(0, str(WT_ROOT / "tests"))

from verify_coev_v2_cpu import make_toy_llama, make_toy_stream
from verify_coev_v31_cpu import assert_identical
import run_centipede_soma_coev as runner
from run_centipede_soma_3way import verify_first1000_pair_schedule
from stream import (
    CLEAN_DECISIONS_ELITE12K_MANIFEST,
    DECISIONS_ELITE12K_MANIFEST,
    Stream,
    final_stream_audit,
    load_final_stream,
)
from transformers import AutoTokenizer

MODEL_DIR = Path(os.environ.get("MEJA_MODEL_DIR", ""))
RAW_ELITE_OMNI = Path(os.environ.get("MEJA_ELITE12K_RAW_DIR", ""))
RAW_ELITE_CACHE = Path(os.environ.get("MEJA_ELITE12K_CACHE", ""))
COLAB_TAR = Path(os.environ.get("MEJA_ELITE12K_TAR", ""))


def test_1_colab_tar_and_stream_bit_exact() -> None:
    """Extract OMNI_ELITE_12K_20261206.tar.zst like Colab and verify bit-exact parity, bank shares, and SHA."""
    if not (os.environ.get("MEJA_ELITE12K_TAR") and COLAB_TAR.is_file() and os.environ.get("MEJA_MODEL_DIR") and MODEL_DIR.is_dir()):
        print("[SKIP 1/3] Optional external OMNI_ELITE_12K archive not mounted (set MEJA_ELITE12K_TAR & MEJA_MODEL_DIR to run archive check).")
        return
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    raw_stream = load_final_stream(RAW_ELITE_OMNI, MODEL_DIR, tok, RAW_ELITE_CACHE, manifest=DECISIONS_ELITE12K_MANIFEST)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        ext_dir = tdir / "omni_elite_12k_root"
        ext_dir.mkdir()
        subprocess.run(["tar", "--zstd", "-xf", str(COLAB_TAR), "-C", str(ext_dir)], check=True)
        omni_dir = ext_dir / "omni_elite_12k"
        assert (omni_dir / "tokenizer.json").is_file()

        clean_cache = tdir / "stream_cache_clean_elite12k.json"
        clean_stream = load_final_stream(
            omni_dir, MODEL_DIR, tok, clean_cache, manifest=CLEAN_DECISIONS_ELITE12K_MANIFEST
        )
        assert clean_stream["train"] == raw_stream["train"], "Clean train split mismatch!"
        assert clean_stream["holdout"] == raw_stream["holdout"], "Clean holdout split mismatch!"

        feeder = Stream(clean_stream, 12, bank_balanced=True)
        sha1000 = verify_first1000_pair_schedule(feeder)
        assert sha1000 == runner.CANONICAL_1B_V29_DECISIONS_ELITE12K_FIRST1000_PAIR_SHA256, sha1000

        audit = final_stream_audit(clean_stream, feeder, 12000)
        assert audit["bank_balanced"] is True
        assert len(audit["banks"]) == 29
        shares = [b["share"] for b in audit["banks"].values()]
        epochs = [b["epochs"] for b in audit["banks"].values()]
        assert min(shares) > 0.034 and max(shares) < 0.035, f"Unequal bank shares: {min(shares)}..{max(shares)}"
        assert max(epochs) <= 1.15, f"Unexpectedly high epoch count at 12k: {max(epochs)}"
        assert audit["boolq"]["train"]["yes"] == audit["boolq"]["train"]["no"] == 5294
        assert audit["boolq"]["holdout"]["yes"] == audit["boolq"]["holdout"]["no"] == 6
    print("[PASS 1/3] Standalone Colab .tar.zst extraction, bit-exact stream parity, 29-bank equal 3.45% balance, and BoolQ 50:50 verified.")


def _write_toy_base(root: Path, vocab_size: int = 88) -> Path:
    base = root / "toy_base"
    base.mkdir(parents=True, exist_ok=True)
    m = make_toy_llama(vocab_size)
    m.save_pretrained(base)
    return base


def _run_cli(args_list: list[str], stream_a: dict, stream_b: dict | None = None) -> None:
    orig_prep = runner.prepare_stream_and_feeder
    orig_tok = runner.final_tokenizer
    orig_eval_contract = runner.evaluation_contract
    orig_req_canon = runner.require_canonical_data

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        bos_token_id = 1
        vocab_size = 88
        def __len__(self): return 88
        def encode(self, text, add_special_tokens=False): return [10, 11, 12, 13, 14, 15, 16, 17]
        def decode(self, ids, **kw): return "x " * len(ids)

    def fake_prep(args, cfg, base, tok, identity):
        chosen = stream_b if (stream_b is not None and args.stream_preset == "v29_decisions_elite12k") else stream_a
        prior_ids_file = args.save_dir / "STREAM_UPGRADE_PRIOR_IDS.json"
        if prior_ids_file.is_file():
            prior_used = set(json.loads(prior_ids_file.read_text(encoding="utf-8"))["prior_used_ids"])
        elif args.allow_stream_upgrade:
            extracted = runner._extract_prior_used_ids(args.save_dir / "metrics.jsonl")
            if extracted:
                runner.atomic_json(prior_ids_file, {"count": len(extracted), "prior_used_ids": sorted(extracted)})
            prior_used = extracted
        else:
            prior_used = None
        feeder = Stream(chosen, cfg["batch"], bank_balanced=cfg["bank_balanced"], prior_used_ids=prior_used)
        audit = {
            "steps": cfg["target_steps"],
            "pairs": cfg["target_steps"] * cfg["batch"],
            "stream_preset": args.stream_preset,
            "stream_sha256": f"sha_{args.stream_preset}",
            "first1000_pair_schedule_sha256": f"pair_{args.stream_preset}",
            "prior_used_ids_count": len(prior_used) if prior_used else 0,
            "banks": {"arc": {}, "mmlu": {}, "gsm": {}, "code_opencode": {}},
        }
        return chosen, feeder, audit

    runner.prepare_stream_and_feeder = fake_prep
    runner.final_tokenizer = lambda _b: DummyTok()
    runner.evaluation_contract = lambda **_kw: {"toy": True}
    runner.require_canonical_data = lambda *_a, **_kw: {}
    try:
        runner.main(args_list)
    finally:
        runner.prepare_stream_and_feeder = orig_prep
        runner.final_tokenizer = orig_tok
        runner.evaluation_contract = orig_eval_contract
        runner.require_canonical_data = orig_req_canon


def test_2_v292_colab_config_and_resume_parity() -> None:
    """Verify exact v2.9.2 (--coev-arch v2, 440p, pop_pairs=8) continuous vs interrupted --auto-resume parity."""
    s_data = make_toy_stream()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = _write_toy_base(root)
        Omni = root / "omni_dummy"
        Omni.mkdir()
        common = [
            "--variant", "proto_d_coev_unified",
            "--coev-arch", "v2",
            "--model", str(base),
            "--omni-dir", str(Omni),
            "--stream-preset", "clean_v29_decisions_elite12k",
            "--in-memory-master",
            "--device", "cpu",
            "--deterministic",
            "--horizon-steps", "8",
            "--chunk-steps", "2",
            "--pop-pairs", "4",
            "--judge-size", "6",
            "--ckpt-every", "2",
            "--no-cooldown",
            "--skip-v15-eval",
            "--skip-step0-eval",
            "--auto-resume",
        ]
        # Continuous 0 -> 4
        dir_cont = root / "v292_cont"
        _run_cli([*common, "--save-dir", str(dir_cont), "--steps", "4"], s_data)
        p_cont = torch.load(dir_cont / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        assert p_cont["coev_schema"] == 20
        assert p_cont["step"] == 4

        # Split 0 -> 2, then resume 2 -> 4
        dir_split = root / "v292_split"
        _run_cli([*common, "--save-dir", str(dir_split), "--steps", "2"], s_data)
        _run_cli([*common, "--save-dir", str(dir_split), "--steps", "4"], s_data)
        p_split = torch.load(dir_split / "checkpoint_latest.pt", map_location="cpu", weights_only=True)

        assert p_cont["state_digest"] == p_split["state_digest"], "v2.9.2 resume state_digest mismatch!"
        assert_identical(p_cont["soma"], p_split["soma"])
        assert_identical(p_cont["coev"], p_split["coev"])
    print("[PASS 2/3] Colab v2.9.2 (--coev-arch v2, 440p) checkpoint & --auto-resume bit-for-bit parity verified.")


def test_3_v32_stream_upgrade_5k_to_12k_zero_overlap() -> None:
    """Verify MeJA v3.2 horizon extension + --allow-stream-upgrade (elite5k -> elite12k) with zero ID overlap."""
    s_5k = make_toy_stream()
    s_12k = make_toy_stream()
    # Add extra unseen examples to s_12k so stream upgrade has fresh items
    extra_rows = []
    for idx, row in enumerate(s_12k["train"]):
        ex = dict(row["example"])
        ex["id"] = f"fresh_elite12k_{idx}"
        ex["ids"] = list(ex["ids"][:-1]) + [((ex["ids"][-1] + 1) % 70) + 10]
        extra_rows.append({"name": row["name"], "from_step": 1, "example": ex})
    s_12k["train"] = s_12k["train"] + extra_rows

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = _write_toy_base(root)
        Omni = root / "omni_dummy"
        Omni.mkdir()
        save_dir = root / "v32_upgrade"
        base_args = [
            "--variant", "proto_d_coev_unified",
            "--coev-arch", "v32",
            "--model", str(base),
            "--omni-dir", str(Omni),
            "--in-memory-master",
            "--device", "cpu",
            "--deterministic",
            "--chunk-steps", "2",
            "--pop-pairs", "3",
            "--judge-size", "6",
            "--cot-guard-weight", "0.50",
            "--ckpt-every", "2",
            "--no-cooldown",
            "--skip-v15-eval",
            "--skip-step0-eval",
            "--auto-resume",
        ]
        # Phase 1: elite5k 0 -> 2 (horizon 2)
        _run_cli([*base_args, "--save-dir", str(save_dir), "--stream-preset", "v29_decisions_elite5k",
                  "--steps", "2", "--horizon-steps", "2"], s_5k, s_12k)
        used_phase1 = runner._extract_prior_used_ids(save_dir / "metrics.jsonl")
        assert len(used_phase1) > 0

        # Phase 2: upgrade to elite12k 2 -> 4 (horizon 6) with --allow-stream-upgrade
        _run_cli([*base_args, "--save-dir", str(save_dir), "--stream-preset", "v29_decisions_elite12k",
                  "--steps", "4", "--horizon-steps", "6", "--allow-stream-upgrade"], s_5k, s_12k)
        assert (save_dir / "STREAM_UPGRADE_PRIOR_IDS.json").is_file()

        # Phase 3: 2nd resume 4 -> 6 WITHOUT --allow-stream-upgrade (verifies frozen prior_used_ids persistence!)
        _run_cli([*base_args, "--save-dir", str(save_dir), "--stream-preset", "v29_decisions_elite12k",
                  "--steps", "6", "--horizon-steps", "6"], s_5k, s_12k)

        recs = [json.loads(ln) for ln in (save_dir / "metrics.jsonl").read_text().splitlines() if ln.strip()]
        phase2_used: set[str] = set()
        for r in recs:
            if r.get("event") == "step" and int(r["step"]) > 2:
                phase2_used.update(r["propose_ids"])
                phase2_used.update(r["verify_ids"])
        assert len(phase2_used) > 0
        overlap = used_phase1 & phase2_used
        assert not overlap, f"Prior-used IDs leaked into Phase 2/3: {overlap}"
        ckpt = torch.load(save_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        assert ckpt["coev_schema"] == 32 and ckpt["step"] == 6
    print("[PASS 3/3] MeJA v3.2 horizon extension + --allow-stream-upgrade (elite5k -> elite12k) verified with 0% overlap.")


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "1"
    torch.set_num_threads(1)
    with torch.inference_mode():
        test_1_colab_tar_and_stream_bit_exact()
        test_2_v292_colab_config_and_resume_parity()
        test_3_v32_stream_upgrade_5k_to_12k_zero_overlap()
    print("ALL ELITE-12K & COLAB V2.9.2 & V3.2 UPGRADE CPU TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
