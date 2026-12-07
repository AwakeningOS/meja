#!/usr/bin/env python3
"""Run Centipede-SOMA (Proto-A / Proto-B / Proto-C / Baseline) under the exact SOMA-v5 Final & V15 contract."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]
SOMA_SRC = REPO_ROOT / "src" / "soma"
sys.path.insert(0, str(SOMA_SRC))

from forage import Soma, resolve_cooldown
from mukade_fusion import VARIANTS
from runtime import K2_COMMIT, K2_REPO, K2_REVISION, VRAM_CAP, device_context, emit, final_tokenizer, load_final_model
from storage import atomic_checkpoint, atomic_json
from stream import Stream, digest, final_stream_audit, load_final_stream
from v15_eval import (
    BENCHMARK_KEYS,
    MC_NORMALIZED,
    evaluate_all,
    evaluation_contract,
    load_hf_benchmarks,
    require_canonical_data,
)
from v15_eval.validation import valid_metrics


MINICPM5_1B_COMMIT = "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987"
CANONICAL_1B_FIRST1000_PAIR_SHA256 = "88a298fa43821ca4579cabd2905a77eb9f01f0b13ee6bdd005da8c3e1d45fce9"

BASE_REVISIONS = {
    "openbmb/minicpm5-1b-base": MINICPM5_1B_COMMIT,
    K2_REPO.casefold(): K2_COMMIT,
}
COMMIT = re.compile(r"[\da-f]{40}")
MODEL_FILES = ["*.json", "*.py", "*.jinja", "*.model", "*.tiktoken", "merges.txt", "vocab.*"]


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", choices=VARIANTS, required=True)
    cli.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    cli.add_argument("--revision", help="Hub model revision or local snapshot commit")
    cli.add_argument("--omni-dir", type=Path, required=True, help="OMNI V3 directory containing banks and tokenizer.json")
    cli.add_argument("--stream-cache", type=Path, help="Prepared stream JSON (default: SAVE_DIR/stream_cache.json)")
    cli.add_argument("--save-dir", type=Path, required=True)
    cli.add_argument("--ckpt-dir", type=Path, help="Location of checkpoint_latest.pt (default: SAVE_DIR)")
    cli.add_argument("--mukade-theta", type=Path, default=REPO_ROOT / "assets" / "dwc_v2_1_theta757.pt")
    masters = cli.add_mutually_exclusive_group()
    masters.add_argument("--master-mmap-dir", type=Path, help="FP32 scratch on local disk (default: SAVE_DIR/master-mmap)")
    masters.add_argument("--in-memory-master", action="store_true")
    cli.add_argument("--hf-cache-dir", type=Path)
    cli.add_argument("--offline", action="store_true", help="Use local model and dataset caches only")
    cli.add_argument("--steps", type=int, default=1000, help="Stop step for this run (default: 1000)")
    cli.add_argument("--horizon-steps", type=int, default=3000,
                     help="Schedule horizon matching SOMA-v5 Final (3000 keeps step_limit=2.0 through step 2000)")
    cli.add_argument("--eval-every", type=int, default=1000)
    cli.add_argument("--ckpt-every", type=int, default=1000, help="Save atomic resume checkpoint every N steps")
    cli.add_argument("--wave-batch", type=int, choices=(1, 2, 3, 4), default=4)
    cli.add_argument("--bank-balanced", action=argparse.BooleanOptionalAction, default=True)
    cooldown = cli.add_mutually_exclusive_group()
    cooldown.add_argument("--cooldown-start-step", type=int)
    cooldown.add_argument("--cooldown-start-frac", type=float)
    cooldown.add_argument("--no-cooldown", action="store_true")
    cli.add_argument("--cooldown-min-ratio", type=float, default=0.25)
    cli.add_argument("--skip-step0-eval", action="store_true")
    cli.add_argument("--skip-v15-eval", action="store_true", help="For fast offline CPU unit smoke tests only")
    cli.add_argument("--auto-resume", action="store_true")
    cli.add_argument("--allow-host-migration", action="store_true",
                     help="Allow resuming/evaluating a checkpoint across GPU models or speed-refactored code when model, variant, config, and 1000-step sample schedule match")
    cli.add_argument("--allow-any-cuda", action="store_true", help="Allow Colab L4/A100 BF16 CUDA host")
    cli.add_argument("--vram-cap-gb", type=float)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--preflight-only", action="store_true")
    args = cli.parse_args(argv)

    if min(args.steps, args.horizon_steps, args.eval_every, args.ckpt_every) < 1:
        cli.error("--steps, --horizon-steps, --eval-every, and --ckpt-every must be positive")
    if args.steps > args.horizon_steps:
        cli.error("--steps cannot exceed --horizon-steps")
    if args.vram_cap_gb is not None and not (math.isfinite(args.vram_cap_gb) and args.vram_cap_gb >= 0.001):
        cli.error("--vram-cap-gb must be at least 0.001 and finite")
    if args.vram_cap_gb is not None and not args.allow_any_cuda and args.vram_cap_gb * 1_000_000_000 > VRAM_CAP:
        cli.error("The RTX 3090 profile permits at most 22 GB")

    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    del cfg["model"], cfg["revision"]
    cfg.update(
        variant=args.variant,
        target_steps=args.horizon_steps,
        wave_batch=args.wave_batch,
        bank_balanced=args.bank_balanced,
    )
    if args.variant in ("proto_b_mukade_gate", "proto_c_day_night"):
        if not args.mukade_theta.is_file():
            cli.error(f"Missing Mukade 757p checkpoint: {args.mukade_theta}")
        cfg["mukade_theta_path"] = str(args.mukade_theta.resolve())
        cfg["mukade_theta_sha256"] = digest(args.mukade_theta)

    if not args.no_cooldown:
        cfg["cooldown_min_ratio"] = args.cooldown_min_ratio
        if args.cooldown_start_step is not None:
            cfg["cooldown_start_step"] = args.cooldown_start_step
        else:
            cfg["cooldown_start_frac"] = 2 / 3 if args.cooldown_start_frac is None else args.cooldown_start_frac
    try:
        resolve_cooldown(cfg)
    except ValueError as err:
        cli.error(str(err))
    return args, cfg


def resolve_base(args):
    base = Path(args.model)
    repo = None
    if base.is_dir():
        base = base.resolve()
        commit = base.name if COMMIT.fullmatch(base.name) else args.revision
    else:
        repo = args.model
        revision = args.revision or BASE_REVISIONS.get(repo.casefold(), "main")
        files = MODEL_FILES if args.preflight_only else [*MODEL_FILES, "*.safetensors"]
        base = Path(snapshot_download(repo, revision=revision, cache_dir=args.hf_cache_dir,
                                      local_files_only=args.offline, allow_patterns=files))
        commit = base.name
    raw = json.loads((base / "config.json").read_text(encoding="utf-8"))
    return base, {"repo": repo or raw.get("_name_or_path"), "commit": commit, "model_type": raw["model_type"]}


def model_fingerprint(base, identity):
    index = base / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = [p.name for p in sorted(base.glob("*.safetensors"))]
    if not names or any(not (base / name).is_file() for name in names):
        raise ValueError(f"Missing model safetensor shard in {base}")
    files = sorted(set(names) | {
        p.name for p in base.iterdir() if p.suffix in (".py", ".json", ".jinja") and p.is_file()
        and p.name.startswith(("config", "generation_config", "tokenizer", "special_tokens", "model", "configuration", "chat_template"))
    })
    hashes = {}
    for name in files:
        path = base / name
        blob = path.resolve()
        hashes[name] = (blob.name if path.suffix == ".safetensors" and blob.parent.name == "blobs"
                        and re.fullmatch(r"[\da-f]{64}", blob.name) else digest(path))
    return dict(identity, files=hashes)


def omni_layout(path):
    if (path / "tokenizer.json").is_file() and (path / "banks").is_dir():
        return path
    choices = [p.parent for p in path.glob("*/tokenizer.json") if (p.parent / "banks").is_dir()]
    if len(choices) == 1:
        return choices[0]
    raise ValueError(f"Point --omni-dir at a single OMNI V3 bank directory with tokenizer.json: {path}")


@contextmanager
def exclusive_files(paths):
    with ExitStack() as stack:
        for path in sorted({p.resolve() for p in paths}):
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise ValueError(f"Another Centipede-SOMA process owns {path}") from err
        yield


def verify_first1000_pair_schedule(feeder: Stream) -> str:
    pairs = []
    for step in range(1, 1001):
        prop, ver = feeder.paired_at(step)
        pairs.append((step, [x["example"]["id"] for x in prop], [x["example"]["id"] for x in ver]))
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def preflight(args, cfg, base, tok, identity):
    cache = args.stream_cache or args.save_dir / "stream_cache.json"
    with exclusive_files([cache.with_name(f".{cache.name}.lock")]):
        data = load_final_stream(omni_layout(args.omni_dir), base, tok, cache)
        stream_sha = digest(cache)
    feeder = Stream(data, cfg["batch"], bank_balanced=cfg["bank_balanced"])
    audit = final_stream_audit(data, feeder, cfg["target_steps"])
    audit["stream_sha256"] = stream_sha
    if identity.get("commit") == MINICPM5_1B_COMMIT and cfg["batch"] == 12 and cfg["bank_balanced"]:
        pair_sha = verify_first1000_pair_schedule(feeder)
        audit["first1000_pair_schedule_sha256"] = pair_sha
        if pair_sha != CANONICAL_1B_FIRST1000_PAIR_SHA256:
            raise ValueError(
                f"First-1000-steps sample schedule differs from parent FJPT Full: {pair_sha} != {CANONICAL_1B_FIRST1000_PAIR_SHA256}"
            )
    return feeder, audit


def report_preflight(save_dir, audit):
    atomic_json(save_dir / "STREAM_AUDIT.json", audit)
    pair_tag = audit.get("first1000_pair_schedule_sha256", "n/a")[:16]
    print(f"[preflight] {len(audit['banks'])} banks, {audit['pairs']} pairs in {audit['steps']} horizon steps, "
          f"stream_sha={audit['stream_sha256'][:12]}... pair1k_sha={pair_tag}... (VERIFIED)", flush=True)


def stable_id(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def payload_digest(soma: Soma) -> str:
    h = hashlib.sha256()
    h.update(soma.weights.q_top.detach().float().cpu().numpy().tobytes())
    h.update(soma.weights.confidence.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def checkpoint_id(signature, step: int, state_digest: str = "step0") -> str:
    return stable_id({"signature": signature, "step": step, "state_digest": state_digest})


def save_checkpoint(path, soma, signature):
    state = soma.state(signature)
    s_dig = payload_digest(soma)
    state["state_digest"] = s_dig
    state["checkpoint_id"] = checkpoint_id(signature, soma.step, s_dig)
    try:
        atomic_checkpoint(path, state)
    finally:
        soma.weights.release_master_pages()
    return state["checkpoint_id"]


def invariants_match(old_sig: dict, new_sig: dict) -> bool:
    """Verify scientific invariants (variant, base model commit/weights, hyperparams, sample schedule, V15 data)."""
    if old_sig.get("variant") != new_sig.get("variant"):
        return False
    if old_sig.get("config") != new_sig.get("config"):
        return False
    if old_sig.get("pad") != new_sig.get("pad"):
        return False
    old_m, new_m = old_sig.get("model", {}), new_sig.get("model", {})
    if old_m.get("commit") != new_m.get("commit") or old_m.get("files") != new_m.get("files"):
        return False
    # If both recorded the exact 1000-step schedule hash, require match; older L4 Proto-A contract used identical stream_sha256 or manifest
    p_old = old_sig.get("first1000_pair_schedule_sha256")
    p_new = new_sig.get("first1000_pair_schedule_sha256")
    if p_old is not None and p_new is not None and p_old != p_new:
        return False
    c_old = (old_sig.get("eval_contract") or {}).get("data_sha256")
    c_new = (new_sig.get("eval_contract") or {}).get("data_sha256")
    if c_old is not None and c_new is not None and c_old != c_new:
        return False
    return True


def restore_checkpoint(path, soma, signature, max_stop_step: int, *, allow_migration: bool = False):
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if not 0 < state["step"] <= max_stop_step:
        raise ValueError(f"Checkpoint step {state['step']} is outside requested --steps={max_stop_step}")
    saved_sig = state["signature"]
    if saved_sig != signature:
        if not (allow_migration and invariants_match(saved_sig, signature)):
            raise ValueError("Checkpoint identity differs from requested model, variant, stream, code, or settings")
    if "state_digest" in state:
        s_dig = state["state_digest"]
        expected = checkpoint_id(saved_sig, state["step"], s_dig)
        if state.get("checkpoint_id") != expected:
            raise ValueError("Checkpoint ID mismatch")
        soma.restore(state, saved_sig)
        if payload_digest(soma) != s_dig:
            raise ValueError("Restored Soma state digest mismatch")
        return checkpoint_id(signature, state["step"], s_dig)
    else:
        # Backward compatibility with initial L4 Proto-A checkpoint schema (hashed signature + step only)
        expected_legacy = stable_id({"signature": saved_sig, "step": state["step"]})
        if state.get("checkpoint_id") != expected_legacy:
            raise ValueError("Legacy checkpoint ID mismatch")
        soma.restore(state, saved_sig)
        return checkpoint_id(signature, state["step"], payload_digest(soma))


def iter_valid_jsonl(log_path: Path):
    """Yield valid dict records from a JSONL file, tolerating NUL bytes or FUSE partial-line artifacts."""
    if not log_path.is_file():
        return
    decoder = json.JSONDecoder()
    with log_path.open(encoding="utf-8", errors="replace") as f:
        for raw_ln in f:
            clean = raw_ln.replace("\x00", "").strip()
            if not clean:
                continue
            try:
                rec = json.loads(clean)
                if isinstance(rec, dict):
                    yield rec
                continue
            except json.JSONDecodeError:
                pass
            pos = 0
            n = len(clean)
            while pos < n:
                brace = clean.find("{", pos)
                if brace < 0:
                    break
                try:
                    rec, end = decoder.raw_decode(clean, brace)
                    if isinstance(rec, dict):
                        yield rec
                    pos = end
                except json.JSONDecodeError:
                    pos = brace + 1


def log_has_completed_steps(log_path: Path) -> bool:
    return any(rec.get("event") == "step" for rec in iter_valid_jsonl(log_path))


def eval_complete(path, dump, identity, contract):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    saved_ident = result.get("identity")
    if not isinstance(result, dict) or not isinstance(saved_ident, dict):
        return False
    saved_contract = result.get("contract")
    if not isinstance(saved_contract, dict):
        return False
    def _norm_ident(d: dict) -> dict:
        out = {k: v for k, v in d.items() if k != "checkpoint_id"}
        if isinstance(out.get("files"), dict):
            out["files"] = {fk: fv for fk, fv in out["files"].items() if fk != "chat_template.jinja"}
        return out

    ident_core = _norm_ident(identity)
    saved_core = _norm_ident(saved_ident)
    cont_core = {k: v for k, v in contract.items() if k != "versions"}
    saved_cont_core = {k: v for k, v in saved_contract.items() if k != "versions"}
    if (saved_core != ident_core or saved_cont_core != cont_core
            or result.get("step") != identity["step"] or not valid_metrics(result.get("benchmarks"), contract["counts"])):
        return False
    info = result["benchmarks"]["gsm8k"].get("generation_dump")
    return (isinstance(info, dict) and info.get("file") == dump.name and info.get("rows") == contract["gsm8k_n"]
            and dump.is_file() and info.get("sha256") == digest(dump))


def run_evaluation(soma, tok, data, contract, model_id, save_dir, log, state_id):
    step = soma.step
    out = save_dir / f"EVAL_V15_{step:06d}.json"
    dump = save_dir / f"gsm8k_v15_{step:06d}.jsonl"
    identity = dict(model_id, label=f"Centipede-SOMA ({soma.variant}) @{step}",
                    variant=soma.variant, step=step, checkpoint_id=state_id)
    if eval_complete(out, dump, identity, contract):
        emit(dict(event="full_eval_cached", variant=soma.variant, step=step), log)
        return
    gc.collect()
    if soma.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(soma.device)
    started = time.monotonic()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        devices = [soma.device] if soma.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            scores = evaluate_all(soma.model, tok, data, soma.device, dump_path=dump)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        eval_peak = torch.cuda.max_memory_reserved(soma.device) if soma.device.type == "cuda" else None
        gc.collect()
        if soma.device.type == "cuda":
            torch.cuda.empty_cache()
    if not valid_metrics(scores, contract["counts"]):
        raise ValueError("The evaluator did not produce valid metrics for all 11 suites")
    external = BENCHMARK_KEYS[:7]
    average = sum(scores[key]["acc_norm" if key in MC_NORMALIZED else "acc"] for key in external) / len(external)
    elapsed = time.monotonic() - started
    atomic_json(out, dict(
        step=step,
        variant=soma.variant,
        contract=contract,
        identity=identity,
        benchmarks=scores,
        external7_avg=average,
        eval_seconds=elapsed,
        eval_peak_reserved_bytes=eval_peak,
    ))
    emit(dict(
        event="full_eval",
        variant=soma.variant,
        step=step,
        external7_avg=average,
        arc_easy=scores["arc_easy"]["acc_norm"],
        arc_challenge=scores["arc_challenge"]["acc_norm"],
        openbookqa=scores["openbookqa"]["acc_norm"],
        hellaswag=scores["hellaswag"]["acc_norm"],
        winogrande=scores["winogrande"]["acc"],
        boolq=scores["boolq"]["acc"],
        boolq_yes=scores["boolq"].get("pred_yes_rate", 0.0),
        mmlu=scores["mmlu"]["acc"],
        lambada=scores["lambada"]["acc"],
        blimp=scores["blimp"]["acc"],
        gsm8k=scores["gsm8k"]["acc"],
        wt103_ppl=scores["wikitext103"]["ppl"],
        eval_seconds=round(elapsed, 2),
        eval_peak_reserved_bytes=eval_peak,
        path=out.name,
    ), log)


def run(args, cfg, base, tok, feeder, audit, identity, latest):
    save_dir = args.save_dir
    log = save_dir / "metrics.jsonl"
    if latest.exists() and not args.auto_resume:
        raise FileExistsError(f"{latest} already exists. Use --auto-resume or a new --ckpt-dir.")
    if log.exists() and not args.auto_resume:
        raise FileExistsError(f"{log} already exists. Use --auto-resume or a new --save-dir.")
    if args.auto_resume and not latest.is_file() and log_has_completed_steps(log):
        raise RuntimeError(
            f"Refusing silent restart in {save_dir}: {log.name} contains step records but {latest.name} is missing."
        )

    data = None
    contract = {"skipped": True}
    if not args.skip_v15_eval:
        data = load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=args.offline)
        contract = evaluation_contract(data)
        require_canonical_data(contract)

    model_id = model_fingerprint(base, identity)
    cap = None if args.vram_cap_gb is None else int(args.vram_cap_gb * 1_000_000_000)
    if cap is None and not args.allow_any_cuda:
        cap = VRAM_CAP
    master_dir = None if args.in_memory_master else (args.master_mmap_dir or (save_dir / "master-mmap"))

    sig_cfg = {k: v for k, v in cfg.items() if k != "mukade_theta_path"}

    with (device_context(args.device, allow_any_cuda=args.allow_any_cuda, vram_cap_bytes=cap, cpu_threads=4) as device,
          torch.inference_mode(), ExitStack() as cleanup):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        signature = dict(
            mode="centipede-soma-v1",
            variant=args.variant,
            config=sig_cfg,
            model=model_id,
            stream_sha256=audit["stream_sha256"],
            first1000_pair_schedule_sha256=audit.get("first1000_pair_schedule_sha256"),
            pad=tok.pad_token_id,
            eval_every=args.eval_every,
            eval_contract=contract,
            runtime=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
            code={p.name: digest(p) for p in [Path(__file__), *sorted(SOMA_SRC.glob("*.py"))]},
            torch=str(torch.__version__),
            transformers=transformers.__version__,
        )
        contract_path = save_dir / "RUN_CONTRACT.json"
        if contract_path.is_file():
            existing_contract = json.loads(contract_path.read_text())
            if existing_contract != signature:
                if not (args.allow_host_migration and invariants_match(existing_contract, signature)):
                    raise ValueError(f"Run contract already differs at {contract_path}")
        report_preflight(save_dir, audit)
        model = load_final_model(base, device)
        soma = Soma(model, cfg, tok.pad_token_id, master_mmap_dir=master_dir)
        cleanup.callback(soma.weights.close)
        resumed = latest.is_file()
        state_id = (restore_checkpoint(latest, soma, signature, args.steps, allow_migration=args.allow_host_migration)
                    if resumed else checkpoint_id(signature, 0))
        atomic_json(contract_path, signature)
        emit(dict(
            event="resume" if resumed else "start",
            variant=args.variant,
            step=soma.step,
            target_stop_step=args.steps,
            next_stream_step=soma.step + 1,
            checkpoint_id=state_id,
            total_parameters=sum(p.numel() for p in model.parameters()),
            updated_parameters=sum(m.master.numel() for m in soma.weights.matrices),
            cuda_allocator_cap_bytes=cap if device.type == "cuda" else None,
            master_storage="mmap" if master_dir is not None else "device",
        ), log)

        def evaluate_now():
            if not args.skip_v15_eval:
                run_evaluation(soma, tok, data, contract, model_id, save_dir, log, state_id)

        if not args.skip_v15_eval:
            if resumed and (soma.step % args.eval_every == 0 or soma.step == args.steps):
                evaluate_now()
            elif not resumed and not args.skip_step0_eval:
                evaluate_now()

        while soma.step < args.steps:
            started = time.monotonic()
            propose, verify = feeder.paired_at(soma.step + 1)
            record = soma.update([r["example"] for r in propose], [r["example"] for r in verify])
            if device.type == "cuda":
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            emit(dict(
                event="step",
                seconds=time.monotonic() - started,
                propose_ids=[r["example"]["id"] for r in propose],
                verify_ids=[r["example"]["id"] for r in verify],
                propose_banks=[r["name"] for r in propose],
                verify_banks=[r["name"] for r in verify],
                **record,
            ), log)

            need_eval = (soma.step % args.eval_every == 0 or soma.step == args.steps)
            need_ckpt = need_eval or (soma.step % args.ckpt_every == 0)
            if need_ckpt:
                state_id = save_checkpoint(latest, soma, signature)
                emit(dict(event="checkpoint", variant=args.variant, step=soma.step,
                          checkpoint_id=state_id, path=str(latest)), log)
            if need_eval:
                evaluate_now()

        if master_dir is not None and master_dir.exists() and master_dir.name == "master-mmap":
            soma.weights.close()
            shutil.rmtree(master_dir, ignore_errors=True)
        emit(dict(event="complete", variant=args.variant, step=soma.step, words=soma.words, tokens=soma.tokens), log)


def main(argv=None):
    args, cfg = parse_args(argv)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    latest = (args.ckpt_dir or args.save_dir) / "checkpoint_latest.pt"
    locks = [args.save_dir / ".centipede-soma.lock"]
    if not args.preflight_only:
        locks.append(latest.parent / ".centipede-soma.lock")
    with exclusive_files(locks):
        base, identity = resolve_base(args)
        tok = final_tokenizer(base)
        feeder, audit = preflight(args, cfg, base, tok, identity)
        if args.preflight_only:
            report_preflight(args.save_dir, audit)
        else:
            run(args, cfg, base, tok, feeder, audit, identity, latest)


if __name__ == "__main__":
    main()
