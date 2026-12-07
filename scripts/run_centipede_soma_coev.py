#!/usr/bin/env python3
"""Run Unified Centipede-SOMA v2, v3.1, MeJA v3.2 or Self-Balancing MeJA v3.3 with chunked co-evolution and atomic resume checkpoints."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
import transformers

REPO_ROOT = Path(__file__).resolve().parents[1]
SOMA_SRC = REPO_ROOT / "src" / "soma"
sys.path.insert(0, str(SOMA_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from coev_ganglion import CoevEngine
from forage import Soma, resolve_cooldown
from mukade_fusion import UNIFIED_VARIANT
from run_centipede_soma_3way import (
    CANONICAL_1B_FIRST1000_PAIR_SHA256,
    MINICPM5_1B_COMMIT,
    exclusive_files,
    iter_valid_jsonl,
    model_fingerprint,
    omni_layout,
    report_preflight,
    resolve_base,
    run_evaluation,
    stable_id,
    verify_first1000_pair_schedule,
)
from runtime import VRAM_CAP, device_context, emit, final_tokenizer, load_final_model
from storage import atomic_checkpoint, atomic_json
from stream import (
    CLEAN_DECISIONS_ELITE12K_MANIFEST,
    CLEAN_DECISIONS_ELITE20K_MANIFEST,
    DECISIONS_12K_MANIFEST,
    DECISIONS_29_MANIFEST,
    DECISIONS_6K_MANIFEST,
    DECISIONS_ELITE12K_MANIFEST,
    DECISIONS_ELITE20K_MANIFEST,
    DECISIONS_ELITE5K_MANIFEST,
    FINAL_MANIFEST,
    LONG_MANIFEST,
    UNCAPPED_29_MANIFEST,
    Stream,
    digest,
    final_stream_audit,
    load_final_stream,
)
from v15_eval import MAX_TOKENS, WIKITEXT_BATCH_SIZE, WIKITEXT_STRIDE, WIKITEXT_WINDOW, evaluation_contract, load_hf_benchmarks, require_canonical_data, scoring

COEV_CHECKPOINT_SCHEMA = 20
COEV_V31_CHECKPOINT_SCHEMA = 31
COEV_V32_CHECKPOINT_SCHEMA = 32
COEV_V33_CHECKPOINT_SCHEMA = 33
COEV_SCHEMAS = {
    "v2": COEV_CHECKPOINT_SCHEMA,
    "v31": COEV_V31_CHECKPOINT_SCHEMA,
    "v32": COEV_V32_CHECKPOINT_SCHEMA,
    "v33": COEV_V33_CHECKPOINT_SCHEMA,
}
CANARY_ABORT_EXIT_CODE = 42
CANONICAL_1B_V29_DECISIONS_FIRST1000_PAIR_SHA256 = "617a1d39226ca44ec2b17310a1b9604dd6d6c77c252065ace8bd4903d36f0c00"
CANONICAL_1B_V29_DECISIONS_6K_FIRST1000_PAIR_SHA256 = "dfe09ecdf102df83c081ad77aac84dde0bf3ac8fbf7a02c17b1ebaee81182110"
CANONICAL_1B_V29_DECISIONS_12K_FIRST1000_PAIR_SHA256 = "eba79344b909af8afb68ae81893b0c1895eb1b2d4b0e028cca087774f9220f11"
CANONICAL_1B_V29_DECISIONS_ELITE5K_FIRST1000_PAIR_SHA256 = "eebe1435976ae376b596fd1ea35f7e6dab178902caade32089107866c246cb5b"
CANONICAL_1B_V29_DECISIONS_ELITE12K_FIRST1000_PAIR_SHA256 = "cd11394a125d1db73e2360ecba51ec3f75e9c7f5fd0a5ced0cf84140a506edc6"
CANONICAL_1B_V29_DECISIONS_ELITE20K_FIRST1000_PAIR_SHA256 = "580509cff615a621ba3e005bd3c1580a0d25099bd602502730f4245f9b1d52aa"
CANONICAL_1B_V29_UNCAPPED_FIRST1000_PAIR_SHA256 = "80c4ca4790cb3e72e37d519246bb778aefe9e8ccae24b7e05c1c5af751ea14d6"
CANONICAL_1B_V30_LONG_FIRST1000_PAIR_SHA256 = "7adf474ab23b875033762865aaeec088a7e0f3f465053bdcafeb583c47be9635"


@torch.inference_mode()
def measure_canary_slice(model, tok, data: dict, device: torch.device) -> dict:
    """Fast (~5s on GPU), RNG-isolated forward-only canary check on canonical V15 slices."""
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            bq = scoring.eval_boolq(model, tok, data["boolq"][:512], device, MAX_TOKENS)
            mm = scoring.eval_mmlu(model, tok, data["mmlu"][::25], device, MAX_TOKENS)
            lm = scoring.eval_lambada(model, tok, data["lambada"][:512], device, MAX_TOKENS)
            ae = scoring.eval_mc_continuations(model, tok, data["arc_easy"][:256], device, MAX_TOKENS)
            wt = scoring.score_sliding_ppl(
                model, tok, data["wikitext103"][:120000], device,
                window=WIKITEXT_WINDOW, stride=WIKITEXT_STRIDE, batch_size=WIKITEXT_BATCH_SIZE,
            )
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return dict(
        boolq_acc=float(bq["acc"]),
        boolq_pred_yes_rate=float(bq["pred_yes_rate"]),
        mmlu_acc=float(mm["acc"]),
        lambada_acc=float(lm["acc"]),
        arc_easy_acc_norm=float(ae["acc_norm"]),
        wt_ppl=float(wt["ppl"]),
    )


def run_canary_gate(
    soma,
    coev,
    tok,
    data: dict,
    step: int,
    save_dir: Path,
    log_path: Path,
    *,
    baseline_cache: dict | None = None,
) -> dict:
    t0 = time.monotonic()
    cur = measure_canary_slice(soma.model, tok, data, soma.device)
    pred_yes = cur["boolq_pred_yes_rate"]
    wt_ppl = cur["wt_ppl"]
    base_kl = float(coev.last_base_kl)
    kl_max = float(coev.kl_max)

    reasons: list[str] = []
    wt_ppl_delta: float | None = None
    yes_delta: float | None = None
    boolq_acc_delta: float | None = None
    mmlu_delta: float | None = None
    lambada_delta: float | None = None
    arc_easy_delta: float | None = None
    mean_skill_delta: float | None = None
    if baseline_cache is not None:
        # Note: On BoolQ[:512], untouched MiniCPM5-1B-Base already has pred_yes_rate=0.7520!
        # Always judge Yes-rate drift relative to paired Step-0 baseline_cache, plus extreme ceiling 0.88.
        if not (0.25 <= pred_yes <= 0.88):
            reasons.append(f"boolq_pred_yes_rate={pred_yes:.4f} outside [0.25, 0.88]")
        wt_ppl_delta = wt_ppl - float(baseline_cache["wt_ppl"])
        yes_delta = pred_yes - float(baseline_cache["boolq_pred_yes_rate"])
        boolq_acc_delta = cur["boolq_acc"] - float(baseline_cache["boolq_acc"])
        mmlu_delta = cur["mmlu_acc"] - float(baseline_cache["mmlu_acc"])
        lambada_delta = cur["lambada_acc"] - float(baseline_cache["lambada_acc"])
        arc_easy_delta = cur["arc_easy_acc_norm"] - float(baseline_cache["arc_easy_acc_norm"])
        mean_skill_delta = (mmlu_delta + lambada_delta + arc_easy_delta) / 3.0
        if abs(yes_delta) > 0.12:
            reasons.append(f"boolq_yes_rate_shift={yes_delta:+.4f} exceeds +-0.12")
        if boolq_acc_delta < -0.030:
            reasons.append(f"boolq_acc_delta={boolq_acc_delta:+.4f} < -0.030")
        if mean_skill_delta < -0.020:
            reasons.append(
                f"mean_skill_delta={mean_skill_delta:+.4f} < -0.020 "
                f"(mmlu={mmlu_delta:+.4f}, lambada={lambada_delta:+.4f}, arc_e={arc_easy_delta:+.4f})"
            )
        if wt_ppl_delta > 0.45:
            reasons.append(f"wt_ppl_delta={wt_ppl_delta:+.4f} > +0.45 (wt_ppl={wt_ppl:.4f})")
    else:
        if not (0.35 <= pred_yes <= 0.86):
            reasons.append(f"boolq_pred_yes_rate={pred_yes:.4f} outside [0.35, 0.86]")
        if wt_ppl > 15.0:
            reasons.append(f"wt_ppl={wt_ppl:.4f} > 15.0")

    if kl_max > 0.0 and base_kl > kl_max * 1.05:
        reasons.append(f"base_kl={base_kl:.5f} > {kl_max * 1.05:.5f} (1.05 * kl_max)")

    passed = len(reasons) == 0
    payload = dict(
        event="canary",
        step=int(step),
        passed=passed,
        reasons=reasons,
        boolq_pred_yes_rate=pred_yes,
        boolq_yes_rate_delta=yes_delta,
        boolq_acc_delta=boolq_acc_delta,
        wt_ppl=wt_ppl,
        wt_ppl_delta=wt_ppl_delta,
        mmlu_delta=mmlu_delta,
        lambada_delta=lambada_delta,
        arc_easy_delta=arc_easy_delta,
        mean_skill_delta=mean_skill_delta,
        base_kl=base_kl,
        kl_max=kl_max,
        cont_kl=float(coev.evaluator.last_cont_kl),
        decision_kl=float(coev.evaluator.last_decision_kl),
        kl_p95=float(getattr(coev.evaluator, "last_kl_p95", base_kl)),
        kl_max_pos=float(getattr(coev.evaluator, "last_kl_max_pos", base_kl)),
        elapsed_s=round(time.monotonic() - t0, 2),
        slice_metrics=cur,
    )
    atomic_json(save_dir / f"CANARY_{step:06d}.json", payload)
    emit({k: v for k, v in payload.items() if k != "slice_metrics"}, log_path)
    return payload


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", choices=(UNIFIED_VARIANT,), default=UNIFIED_VARIANT)
    cli.add_argument("--coev-arch", choices=("v2", "v31", "v32", "v33"), default="v2")
    cli.add_argument("--wave3-majority-floor", type=float, default=None,
                     help="Wave 3 cross-bank majority floor for v31/v32/v33 (default: 0.35, zero disables)")
    cli.add_argument("--cot-guard-weight", type=float,
                     help="Optional manual penalty for increased CoT body NLL (v32 default: 0.50; v33 default: 0.0 self-balancing)")
    cli.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    cli.add_argument("--revision", help="Hub model revision or local snapshot commit")
    cli.add_argument("--omni-dir", type=Path, required=True, help="OMNI V3 directory containing banks and tokenizer.json")
    cli.add_argument(
        "--stream-preset",
        choices=("v29_decisions", "v29_decisions_6k", "v29_decisions_12k",
                 "v29_decisions_elite5k", "v29_decisions_elite12k", "clean_v29_decisions_elite12k",
                 "v29_decisions_elite20k", "clean_v29_decisions_elite20k",
                 "v29_uncapped", "v5_3k", "v30_long"),
        default="v29_decisions",
        help="Select a stream manifest, including curated Elite-5k / Elite-12k whitelists with pinned holdouts.",
    )
    cli.add_argument("--stream-cache", type=Path, help="Prepared stream JSON (default: SAVE_DIR/stream_cache_<preset>.json)")
    cli.add_argument("--save-dir", type=Path, required=True)
    cli.add_argument("--ckpt-dir", type=Path, help="Location of checkpoint_latest.pt (default: SAVE_DIR)")
    masters = cli.add_mutually_exclusive_group()
    masters.add_argument("--master-mmap-dir", type=Path, help="FP32 scratch on local disk (default: SAVE_DIR/master-mmap)")
    masters.add_argument("--in-memory-master", action="store_true")
    cli.add_argument("--hf-cache-dir", type=Path)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--horizon-steps", type=int, default=3000)
    cli.add_argument("--chunk-steps", type=int, default=8)
    cli.add_argument("--pop-pairs", type=int, default=8)
    cli.add_argument("--judge-size", type=int, default=29)
    cli.add_argument("--sigma", type=float, default=0.08)
    cli.add_argument("--lr", type=float, default=0.025)
    cli.add_argument("--kl-weight", type=float, default=0.35)
    cli.add_argument("--kl-target", type=float, default=0.020)
    cli.add_argument("--kl-max", type=float, default=0.030, help="Hard Pinsker KL sphere barrier (0 disables)")
    cli.add_argument("--outer-kl-max", type=float, default=0.040,
                     help="Permanent Step-0 Continuation-KL guardrail protecting language fluency/openness (0 disables)")
    cli.add_argument("--anchor-ratchet-blend", type=float, default=0.35,
                     help="Blend validated milestone decision log-probs into reference anchor at V15 evals")
    cli.add_argument("--dec-anchor-ema", type=float, default=0.035,
                     help="Per-chunk proximal EMA on decision anchor positions (~230-step rolling window; 0 disables)")
    cli.add_argument("--kl-adapt-rate", type=float, default=0.08)
    cli.add_argument("--gear-reg", type=float, default=0.005)
    cli.add_argument("--strict-rerollout", action="store_true",
                     help="Re-run full 8-step SOMA rollout on accepted chunks (default: False, uses fast FusedFactorBank commit)")
    cli.add_argument("--deterministic", action="store_true",
                     help="Force strict deterministic algorithms & disable FlashAttention/TF32 (for CPU bitwise tests)")
    cli.add_argument("--canary-step", type=int, default=256,
                     help="Run fast paired Canary gate at this step and exit(42) on drift (0 disables)")
    cli.add_argument("--override-failed-canary", action="store_true",
                     help="Explicitly allow resuming a checkpoint that failed the Canary gate")
    cli.add_argument("--eval-every", type=int, default=1000)
    cli.add_argument("--ckpt-every", type=int, default=200, help="Save atomic resume checkpoint at least every N steps")
    cli.add_argument("--wave-batch", type=int, choices=(1, 2, 3, 4), default=4)
    cli.add_argument("--bank-balanced", action=argparse.BooleanOptionalAction, default=True)
    cooldown = cli.add_mutually_exclusive_group()
    cooldown.add_argument("--cooldown-start-step", type=int)
    cooldown.add_argument("--cooldown-start-frac", type=float)
    cooldown.add_argument("--no-cooldown", action="store_true", default=True,
                          help="Disable fixed cosine schedule decay (default: True; Base-KL + Ganglion govern braking)")
    cooldown.add_argument("--enable-cooldown", dest="no_cooldown", action="store_false",
                          help="Opt in to fixed cosine schedule decay starting at 2/3 of --horizon-steps")
    cli.add_argument("--cooldown-min-ratio", type=float, default=0.25)
    cli.add_argument("--skip-step0-eval", action="store_true")
    cli.add_argument("--skip-v15-eval", action="store_true", help="For fast offline CPU unit tests only")
    cli.add_argument("--auto-resume", action="store_true")
    cli.add_argument("--allow-host-migration", action="store_true")
    cli.add_argument(
        "--allow-stream-upgrade",
        action="store_true",
        help="Allow resuming a checkpoint onto an expanded curated stream while pushing prior used IDs behind resume cursor",
    )
    cli.add_argument("--allow-any-cuda", action="store_true")
    cli.add_argument("--vram-cap-gb", type=float)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--preflight-only", action="store_true")
    args = cli.parse_args(argv)
    if args.wave3_majority_floor is None:
        args.wave3_majority_floor = 0.35 if args.coev_arch in ("v31", "v32", "v33") else 0.0
    if args.cot_guard_weight is None:
        args.cot_guard_weight = 0.50 if args.coev_arch == "v32" else 0.0
    if not math.isfinite(args.cot_guard_weight) or args.cot_guard_weight < 0.0:
        cli.error("--cot-guard-weight must be finite and non-negative")
    if not math.isfinite(args.wave3_majority_floor) or args.wave3_majority_floor < 0.0:
        cli.error("--wave3-majority-floor must be finite and non-negative")

    if min(args.steps, args.horizon_steps, args.chunk_steps, args.pop_pairs, args.judge_size, args.eval_every, args.ckpt_every) < 1:
        cli.error("Step, chunk, population, judge, eval, and ckpt counts must be positive")
    if args.steps > args.horizon_steps:
        cli.error("--steps cannot exceed --horizon-steps")
    if args.eval_every % args.chunk_steps != 0 and args.steps % args.chunk_steps != 0:
        cli.error("--eval-every or --steps should align with --chunk-steps")
    if min(args.sigma, args.lr) <= 0.0 or min(args.kl_weight, args.kl_target, args.kl_max, args.kl_adapt_rate, args.gear_reg) < 0.0:
        cli.error("Invalid ES or KL hyperparameters")
    if args.canary_step < 0:
        cli.error("--canary-step must be >= 0")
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
    if args.coev_arch != "v2" or args.wave3_majority_floor != 0.0:
        cfg.update(coev_arch=args.coev_arch, wave3_majority_floor=args.wave3_majority_floor)
    use_cooldown = (args.cooldown_start_step is not None) or (args.cooldown_start_frac is not None) or (not args.no_cooldown)
    if use_cooldown:
        cfg["cooldown_min_ratio"] = args.cooldown_min_ratio
        if args.cooldown_start_step is not None:
            cfg["cooldown_start_step"] = args.cooldown_start_step
        else:
            cfg["cooldown_start_frac"] = 2 / 3 if args.cooldown_start_frac is None else args.cooldown_start_frac
    resolve_cooldown(cfg)
    return args, cfg


def _extract_prior_used_ids(log_path: Path) -> set[str]:
    used: set[str] = set()
    for rec in iter_valid_jsonl(log_path):
        if rec.get("event") == "step":
            used.update(rec.get("propose_ids") or ())
            used.update(rec.get("verify_ids") or ())
    return used


def prepare_stream_and_feeder(args, cfg, base, tok, identity):
    manifest_map = {
        "v29_decisions": DECISIONS_29_MANIFEST,
        "v29_decisions_6k": DECISIONS_6K_MANIFEST,
        "v29_decisions_12k": DECISIONS_12K_MANIFEST,
        "v29_decisions_elite5k": DECISIONS_ELITE5K_MANIFEST,
        "v29_decisions_elite12k": DECISIONS_ELITE12K_MANIFEST,
        "clean_v29_decisions_elite12k": CLEAN_DECISIONS_ELITE12K_MANIFEST,
        "v29_decisions_elite20k": DECISIONS_ELITE20K_MANIFEST,
        "clean_v29_decisions_elite20k": CLEAN_DECISIONS_ELITE20K_MANIFEST,
        "v29_uncapped": UNCAPPED_29_MANIFEST,
        "v5_3k": FINAL_MANIFEST,
        "v30_long": LONG_MANIFEST,
    }
    sha_map = {
        "v29_decisions": CANONICAL_1B_V29_DECISIONS_FIRST1000_PAIR_SHA256,
        "v29_decisions_6k": CANONICAL_1B_V29_DECISIONS_6K_FIRST1000_PAIR_SHA256,
        "v29_decisions_12k": CANONICAL_1B_V29_DECISIONS_12K_FIRST1000_PAIR_SHA256,
        "v29_decisions_elite5k": CANONICAL_1B_V29_DECISIONS_ELITE5K_FIRST1000_PAIR_SHA256,
        "v29_decisions_elite12k": CANONICAL_1B_V29_DECISIONS_ELITE12K_FIRST1000_PAIR_SHA256,
        "clean_v29_decisions_elite12k": CANONICAL_1B_V29_DECISIONS_ELITE12K_FIRST1000_PAIR_SHA256,
        "v29_decisions_elite20k": CANONICAL_1B_V29_DECISIONS_ELITE20K_FIRST1000_PAIR_SHA256,
        "clean_v29_decisions_elite20k": CANONICAL_1B_V29_DECISIONS_ELITE20K_FIRST1000_PAIR_SHA256,
        "v29_uncapped": CANONICAL_1B_V29_UNCAPPED_FIRST1000_PAIR_SHA256,
        "v5_3k": CANONICAL_1B_FIRST1000_PAIR_SHA256,
        "v30_long": CANONICAL_1B_V30_LONG_FIRST1000_PAIR_SHA256,
    }
    manifest = manifest_map[args.stream_preset]
    cache = args.stream_cache or args.save_dir / f"stream_cache_{args.stream_preset}.json"
    with exclusive_files([cache.with_name(f".{cache.name}.lock")]):
        stream_data = load_final_stream(omni_layout(args.omni_dir), base, tok, cache, manifest=manifest)
        stream_sha = digest(cache)
    prior_ids_file = args.save_dir / "STREAM_UPGRADE_PRIOR_IDS.json"
    if prior_ids_file.is_file():
        prior_used: set[str] | None = set(json.loads(prior_ids_file.read_text(encoding="utf-8"))["prior_used_ids"])
    elif args.allow_stream_upgrade:
        extracted = _extract_prior_used_ids(args.save_dir / "metrics.jsonl")
        if extracted:
            atomic_json(prior_ids_file, {"count": len(extracted), "prior_used_ids": sorted(extracted)})
        prior_used = extracted
    else:
        prior_used = None
    feeder = Stream(stream_data, cfg["batch"], bank_balanced=cfg["bank_balanced"], prior_used_ids=prior_used)
    audit = final_stream_audit(stream_data, feeder, cfg["target_steps"])
    audit["stream_preset"] = args.stream_preset
    audit["stream_sha256"] = stream_sha
    audit["prior_used_ids_count"] = len(prior_used) if prior_used else 0
    if identity.get("commit") == MINICPM5_1B_COMMIT and cfg["batch"] == 12 and cfg["bank_balanced"]:
        clean_feeder = feeder if not prior_used else Stream(stream_data, cfg["batch"], bank_balanced=cfg["bank_balanced"])
        pair_sha = verify_first1000_pair_schedule(clean_feeder)
        audit["first1000_pair_schedule_sha256"] = pair_sha
        expected_sha = sha_map[args.stream_preset]
        if pair_sha != expected_sha and not args.allow_stream_upgrade:
            raise ValueError(
                f"First-1000-steps sample schedule mismatch for preset={args.stream_preset}: {pair_sha} != {expected_sha}"
            )
    return stream_data, feeder, audit


def coev_digest(soma: Soma, coev: CoevEngine) -> str:
    h = hashlib.sha256()
    h.update(soma.weights.q_top.detach().float().cpu().numpy().tobytes())
    h.update(soma.weights.confidence.detach().float().cpu().numpy().tobytes())
    h.update(coev.es.theta.detach().float().cpu().numpy().tobytes())
    gear_keys = {
        "v2": ("gear",),
        "v31": ("gear_exp", "gear_desc"),
        "v32": ("gear_exp", "gear_cot", "gear_snap"),
        "v33": ("gear_exp", "gear_cot", "gear_snap"),
    }[coev.coev_arch]
    for key in gear_keys:
        h.update(coev.state[key].detach().float().cpu().numpy().tobytes())
    if getattr(coev, "self_balancing", False):
        h.update(
            np.array(
                [
                    coev.ema_quiz_rate,
                    coev.ema_cot_rate,
                    coev.ema_quiz_spread,
                    coev.ema_cot_spread,
                    coev.ema_gain_spread,
                    float(coev.spread_calibrated),
                ],
                dtype=np.float64,
            ).tobytes()
        )
    return h.hexdigest()


def save_coev_checkpoint(
    path: Path,
    soma: Soma,
    coev: CoevEngine,
    signature: dict,
    *,
    canary_status: str = "not_reached",
    canary_reasons: list[str] | None = None,
) -> str:
    soma_state = soma.state(signature)
    s_dig = coev_digest(soma, coev)
    cid = stable_id({"signature": signature, "step": soma.step, "state_digest": s_dig})
    payload = dict(
        coev_schema=COEV_SCHEMAS[coev.coev_arch],
        checkpoint_id=cid,
        state_digest=s_dig,
        step=soma.step,
        signature=signature,
        soma=soma_state,
        coev=coev.state_dict(),
        canary_status=canary_status,
        canary_reasons=list(canary_reasons or ()),
    )
    try:
        atomic_checkpoint(path, payload)
    finally:
        soma.weights.release_master_pages()
    return cid


def horizon_only_match(old_sig: dict, new_sig: dict) -> bool:
    """Allow extending --horizon-steps / --steps on the same host & code when --no-cooldown is active."""
    old_t = (old_sig.get("config") or {}).get("target_steps")
    new_t = (new_sig.get("config") or {}).get("target_steps")
    if old_t == new_t:
        return False
    old_c = deepcopy_sig_without_horizon(old_sig, keep_code=True)
    new_c = deepcopy_sig_without_horizon(new_sig, keep_code=True)
    return old_c is not None and old_c == new_c


def deepcopy_sig_without_horizon(sig: dict, *, keep_code: bool = False) -> dict | None:
    cfg = dict(sig.get("config") or {})
    if resolve_cooldown(cfg) is not None:
        return None
    cfg.pop("target_steps", None)
    cs = dict(sig.get("coev_settings") or {})
    for flex_k in ("outer_kl_max", "kl_max", "anchor_ratchet_blend", "dec_anchor_ema"):
        cs.pop(flex_k, None)
    out = dict(sig)
    out["config"] = cfg
    out["coev_settings"] = cs
    if not keep_code:
        out.pop("code", None)
    return out


def coev_invariants_match(old_sig: dict, new_sig: dict, *, allow_stream_upgrade: bool = False) -> bool:
    if old_sig.get("mode", "centipede-soma-coev-v2") != new_sig.get("mode", "centipede-soma-coev-v2"):
        return False
    for key in ("variant", "pad"):
        if old_sig.get(key) != new_sig.get(key):
            return False
    old_cs = dict(old_sig.get("coev_settings") or {})
    new_cs = dict(new_sig.get("coev_settings") or {})
    for flex_k in ("pop_pairs", "judge_size", "outer_kl_max", "kl_max", "kl_target", "anchor_ratchet_blend", "dec_anchor_ema"):
        old_cs.pop(flex_k, None)
        new_cs.pop(flex_k, None)
    if old_cs != new_cs:
        return False
    old_cfg = dict(old_sig.get("config") or {})
    new_cfg = dict(new_sig.get("config") or {})
    old_cfg.pop("wave_batch", None)
    new_cfg.pop("wave_batch", None)
    if resolve_cooldown(old_cfg) is None and resolve_cooldown(new_cfg) is None:
        old_cfg.pop("target_steps", None)
        new_cfg.pop("target_steps", None)
    if old_cfg != new_cfg:
        return False
    old_m, new_m = old_sig.get("model", {}), new_sig.get("model", {})
    old_files = {k: v for k, v in (old_m.get("files") or {}).items() if k != "chat_template.jinja"}
    new_files = {k: v for k, v in (new_m.get("files") or {}).items() if k != "chat_template.jinja"}
    if old_m.get("commit") != new_m.get("commit") or old_files != new_files:
        return False
    if not allow_stream_upgrade:
        p_old, p_new = old_sig.get("first1000_pair_schedule_sha256"), new_sig.get("first1000_pair_schedule_sha256")
        if p_old is not None and p_new is not None:
            if p_old != p_new:
                return False
        elif old_sig.get("stream_sha256") != new_sig.get("stream_sha256"):
            return False
    return True


def restore_coev_checkpoint(
    path: Path,
    soma: Soma,
    coev: CoevEngine,
    signature: dict,
    max_stop_step: int,
    *,
    allow_migration: bool = False,
    allow_stream_upgrade: bool = False,
    override_failed_canary: bool = False,
) -> tuple[str, str, list[str]]:
    payload = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    schema = COEV_SCHEMAS[coev.coev_arch]
    if payload.get("coev_schema") != schema:
        raise ValueError("Incompatible Unified Centipede-SOMA checkpoint schema")
    c_status = str(payload.get("canary_status", "not_reached"))
    c_reasons = list(payload.get("canary_reasons", ()))
    if c_status == "failed" and not override_failed_canary:
        raise SystemExit(CANARY_ABORT_EXIT_CODE)
    if not 0 < payload["step"] <= max_stop_step:
        raise ValueError(f"Checkpoint step {payload['step']} is outside --steps={max_stop_step}")
    saved_sig = payload["signature"]
    if saved_sig != signature:
        if not (
            horizon_only_match(saved_sig, signature)
            or (
                (allow_migration or allow_stream_upgrade)
                and coev_invariants_match(saved_sig, signature, allow_stream_upgrade=allow_stream_upgrade)
            )
        ):
            raise ValueError("Checkpoint signature differs from requested co-evolution settings")
    expected = stable_id({"signature": saved_sig, "step": payload["step"], "state_digest": payload["state_digest"]})
    if payload.get("checkpoint_id") != expected:
        raise ValueError("Corrupted checkpoint_id")
    soma.restore(payload["soma"], saved_sig)
    coev.load_state_dict(payload["coev"])
    if coev_digest(soma, coev) != payload["state_digest"]:
        raise ValueError("Restored Soma + CoevEngine state digest mismatch")
    cid = stable_id({"signature": signature, "step": soma.step, "state_digest": payload["state_digest"]})
    return cid, c_status, c_reasons


def log_has_steps(log_path: Path) -> bool:
    return any(rec.get("event") in ("step", "chunk") for rec in iter_valid_jsonl(log_path))


def run(args, cfg, base, tok, stream_data, feeder, audit, identity, latest):
    save_dir = args.save_dir
    log = save_dir / "metrics.jsonl"
    if latest.exists() and not args.auto_resume:
        raise FileExistsError(f"{latest} already exists. Pass --auto-resume or choose a fresh --save-dir.")
    if log.exists() and not args.auto_resume:
        raise FileExistsError(f"{log} already exists. Pass --auto-resume or choose a fresh --save-dir.")
    if args.auto_resume and not latest.is_file() and log_has_steps(log):
        raise RuntimeError(f"Refusing silent restart in {save_dir}: {log.name} has progress but {latest.name} is missing.")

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

    coev_settings = dict(
        chunk_steps=args.chunk_steps,
        pop_pairs=args.pop_pairs,
        judge_size=args.judge_size,
        sigma=args.sigma,
        lr=args.lr,
        kl_weight_init=args.kl_weight,
        kl_target=args.kl_target,
        kl_max=args.kl_max,
        outer_kl_max=args.outer_kl_max,
        anchor_ratchet_blend=args.anchor_ratchet_blend,
        dec_anchor_ema=args.dec_anchor_ema,
        kl_adapt_rate=args.kl_adapt_rate,
        gear_reg=args.gear_reg,
        strict_rerollout=bool(args.strict_rerollout),
    )
    if args.coev_arch != "v2" or args.wave3_majority_floor != 0.0:
        coev_settings.update(coev_arch=args.coev_arch, wave3_majority_floor=args.wave3_majority_floor)
    if args.coev_arch == "v32" or args.cot_guard_weight != 0.0:
        coev_settings["cot_guard_weight"] = args.cot_guard_weight

    with (
        device_context(
            args.device,
            allow_any_cuda=args.allow_any_cuda,
            vram_cap_bytes=cap,
            cpu_threads=4,
            deterministic=args.deterministic,
        ) as device,
        torch.inference_mode(),
        ExitStack() as cleanup,
    ):
        torch.use_deterministic_algorithms(bool(args.deterministic))
        torch.set_float32_matmul_precision("highest" if args.deterministic else "high")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        signature = dict(
            mode=f"centipede-soma-coev-{args.coev_arch}",
            variant=args.variant,
            config=cfg,
            coev_settings=coev_settings,
            deterministic=bool(args.deterministic),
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
            existing = json.loads(contract_path.read_text())
            if existing != signature and not (
                horizon_only_match(existing, signature)
                or (
                    (args.allow_host_migration or args.allow_stream_upgrade)
                    and coev_invariants_match(existing, signature, allow_stream_upgrade=args.allow_stream_upgrade)
                )
            ):
                raise ValueError(f"Run contract mismatch at {contract_path}")

        report_preflight(save_dir, audit)
        model = load_final_model(base, device)
        canary_base_cache: dict | None = None
        if not args.skip_v15_eval and 0 < args.canary_step <= args.steps:
            cbase_path = save_dir / "CANARY_BASE_000000.json"
            if cbase_path.is_file():
                canary_base_cache = json.loads(cbase_path.read_text(encoding="utf-8"))
            else:
                canary_base_cache = measure_canary_slice(model, tok, data, device)
                atomic_json(cbase_path, canary_base_cache)

        soma = Soma(model, cfg, tok.pad_token_id, master_mmap_dir=master_dir)
        cleanup.callback(soma.weights.close)

        # IMPORTANT: Initialize CoevEngine BEFORE restore_coev_checkpoint so Step-0 Base theta_0
        # anchor log-probabilities are always cached from the exact untouched pretrained base model!
        coev = CoevEngine(
            soma,
            stream_data,
            tokenizer=tok,
            pop_pairs=args.pop_pairs,
            judge_size=args.judge_size,
            sigma=args.sigma,
            lr=args.lr,
            kl_weight=args.kl_weight,
            kl_target=args.kl_target,
            kl_max=args.kl_max,
            outer_kl_max=args.outer_kl_max,
            kl_adapt_rate=args.kl_adapt_rate,
            gear_reg=args.gear_reg,
            dec_anchor_ema=args.dec_anchor_ema,
            strict_rerollout=args.strict_rerollout,
            coev_arch=args.coev_arch,
            cot_guard_weight=args.cot_guard_weight,
        )

        resumed = latest.is_file()
        canary_status = "not_reached"
        canary_reasons: list[str] = []
        if resumed:
            state_id, canary_status, canary_reasons = restore_coev_checkpoint(
                latest, soma, coev, signature, args.steps,
                allow_migration=args.allow_host_migration,
                allow_stream_upgrade=args.allow_stream_upgrade,
                override_failed_canary=args.override_failed_canary,
            )
            # Respect explicit CLI KL ceilings/targets on resume / horizon extension
            coev.kl_target = float(args.kl_target)
            coev.kl_max = float(args.kl_max)
            coev.outer_kl_max = float(args.outer_kl_max)
            coev._sync_soma_action_scale()
            if not args.override_failed_canary and 0 < args.canary_step <= soma.step:
                c_file = save_dir / f"CANARY_{args.canary_step:06d}.json"
                if c_file.is_file() and not json.loads(c_file.read_text(encoding="utf-8")).get("passed", True):
                    raise SystemExit(CANARY_ABORT_EXIT_CODE)
        else:
            state_id = stable_id({"signature": signature, "step": 0, "state_digest": "step0"})
        atomic_json(contract_path, signature)
        emit(dict(
            event="resume" if resumed else "start",
            variant=args.variant,
            step=soma.step,
            chunk=coev.chunk,
            target_stop_step=args.steps,
            ganglion_parameters=coev.net.num_params,
            checkpoint_id=state_id,
            total_parameters=sum(p.numel() for p in model.parameters()),
            updated_parameters=sum(m.master.numel() for m in soma.weights.matrices),
            master_storage="mmap" if master_dir is not None else "device",
        ), log)

        def evaluate_now():
            if not args.skip_v15_eval:
                run_evaluation(soma, tok, data, contract, model_id, save_dir, log, state_id)

        def log_has_ratchet_at(step_num: int) -> bool:
            return any(
                rec.get("event") == "anchor_ratchet" and int(rec.get("step", -1)) == step_num
                for rec in iter_valid_jsonl(log)
            )

        def eval_milestone_healthy(step_num: int) -> bool:
            ev_path = save_dir / f"EVAL_V15_{step_num:06d}.json"
            if not ev_path.is_file():
                return True
            try:
                b = json.loads(ev_path.read_text(encoding="utf-8")).get("benchmarks", {})
                ppl = float(b.get("wikitext103", {}).get("ppl", 14.0))
                yes_r = float(b.get("boolq", {}).get("pred_yes_rate", 0.70))
                return ppl <= 15.0 and (0.25 <= yes_r <= 0.88)
            except Exception:
                return True

        def maybe_ratchet_anchor():
            coev.evaluator.anchor_kl_only(soma.model)
            if (
                args.anchor_ratchet_blend > 0.0
                and soma.step > 0
                and soma.step < args.steps
                and soma.step not in coev.ratcheted_steps
                and not log_has_ratchet_at(soma.step)
                and eval_milestone_healthy(soma.step)
                and (args.outer_kl_max <= 0.0 or coev.evaluator.last_cont_step0_kl <= args.outer_kl_max * 0.85)
            ):
                coev.evaluator.ratchet_reference_anchor(
                    soma.model, blend=args.anchor_ratchet_blend, decision_only=True
                )
                coev.ratcheted_steps.add(int(soma.step))
                # Leave coev.kl_weight undisturbed under continuous per-chunk integral homeostasis!
                coev._sync_soma_action_scale()
                new_cid = save_coev_checkpoint(
                    latest, soma, coev, signature, canary_status=canary_status, canary_reasons=canary_reasons
                )
                emit(dict(
                    event="anchor_ratchet",
                    step=soma.step,
                    blend=args.anchor_ratchet_blend,
                    decision_only=True,
                    step0_kl=coev.evaluator.last_step0_kl,
                    cont_step0_kl=coev.evaluator.last_cont_step0_kl,
                    dec_step0_kl=coev.evaluator.last_dec_step0_kl,
                    kl_weight_after=coev.kl_weight,
                ), log)
                return new_cid
            return None

        if not args.skip_v15_eval:
            if resumed and (soma.step % args.eval_every == 0 or soma.step == args.steps):
                evaluate_now()
            elif not resumed and not args.skip_step0_eval:
                evaluate_now()

        if resumed and soma.step > 0 and soma.step % args.eval_every == 0 and soma.step < args.steps:
            ratchet_cid = maybe_ratchet_anchor()
            if ratchet_cid is not None:
                state_id = ratchet_cid

        last_ckpt_step = soma.step
        while soma.step < args.steps:
            chunk_len = min(args.chunk_steps, args.steps - soma.step)
            # Stop chunk cleanly at eval or canary milestone boundaries if needed
            next_eval = ((soma.step // args.eval_every) + 1) * args.eval_every
            if next_eval < soma.step + chunk_len:
                chunk_len = next_eval - soma.step
            if 0 < args.canary_step <= args.steps and soma.step < args.canary_step < soma.step + chunk_len:
                chunk_len = args.canary_step - soma.step

            pairs = [feeder.paired_at(soma.step + i + 1) for i in range(chunk_len)]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.monotonic()
            step_recs, chunk_rec = coev.run_chunk(pairs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - t0
            peak_mem = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0

            chunk_rec.update(
                chunk_seconds=round(elapsed, 4),
                seconds_per_step=round(elapsed / max(1, chunk_len), 4),
                vec_align_last=step_recs[-1]["vec_align"],
                wave_offdiag_mean=round(
                    sum(float(r.get("wave_offdiag_max", 0.0)) for r in step_recs) / max(1, len(step_recs)), 4
                ),
                peak_reserved_bytes=peak_mem,
            )
            batch_lines = []
            for s_rec in step_recs:
                rec_out = dict(event="step", **s_rec)
                s_line = json.dumps(rec_out, allow_nan=False, separators=(",", ":"))
                print(s_line, flush=True)
                batch_lines.append(s_line)
            c_line = json.dumps(chunk_rec, allow_nan=False, separators=(",", ":"))
            print(c_line, flush=True)
            batch_lines.append(c_line)
            with log.open("a", encoding="utf-8") as f_batch:
                f_batch.write("\n".join(batch_lines) + "\n")
                f_batch.flush()

            need_canary = (not args.skip_v15_eval) and (0 < args.canary_step <= args.steps) and (soma.step == args.canary_step)
            need_eval = (soma.step % args.eval_every == 0 or soma.step == args.steps)
            need_ckpt = need_canary or need_eval or ((soma.step - last_ckpt_step) >= args.ckpt_every)
            if need_canary:
                canary_res = run_canary_gate(
                    soma, coev, tok, data, soma.step, save_dir, log, baseline_cache=canary_base_cache
                )
                canary_status = "passed" if canary_res["passed"] else "failed"
                canary_reasons = list(canary_res.get("reasons", ()))
                state_id = save_coev_checkpoint(
                    latest, soma, coev, signature, canary_status=canary_status, canary_reasons=canary_reasons
                )
                last_ckpt_step = soma.step
                emit(dict(event="checkpoint", variant=args.variant, step=soma.step, chunk=coev.chunk,
                          checkpoint_id=state_id, canary_status=canary_status, path=str(latest)), log)
                if not canary_res["passed"]:
                    soma.weights.close()
                    sys.exit(CANARY_ABORT_EXIT_CODE)
            elif need_ckpt:
                # Mandatory atomic checkpoint BEFORE V15 evaluation so zero training work is ever lost!
                state_id = save_coev_checkpoint(
                    latest, soma, coev, signature, canary_status=canary_status, canary_reasons=canary_reasons
                )
                last_ckpt_step = soma.step
                emit(dict(event="checkpoint", variant=args.variant, step=soma.step, chunk=coev.chunk,
                          checkpoint_id=state_id, canary_status=canary_status, path=str(latest)), log)
            if need_eval:
                evaluate_now()
                ratchet_cid = maybe_ratchet_anchor()
                if ratchet_cid is not None:
                    state_id = ratchet_cid

        if master_dir is not None and master_dir.exists() and master_dir.name == "master-mmap":
            soma.weights.close()
            shutil.rmtree(master_dir, ignore_errors=True)
        emit(dict(event="complete", variant=args.variant, step=soma.step, chunk=coev.chunk,
                  words=soma.words, tokens=soma.tokens), log)


def main(argv=None):
    args, cfg = parse_args(argv)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    latest = (args.ckpt_dir or args.save_dir) / "checkpoint_latest.pt"
    locks = [args.save_dir / ".centipede-soma-coev.lock"]
    if not args.preflight_only:
        locks.append(latest.parent / ".centipede-soma-coev.lock")
    with exclusive_files(locks):
        base, identity = resolve_base(args)
        tok = final_tokenizer(base)
        stream_data, feeder, audit = prepare_stream_and_feeder(args, cfg, base, tok, identity)
        if args.preflight_only:
            report_preflight(args.save_dir, audit)
        else:
            run(args, cfg, base, tok, stream_data, feeder, audit, identity, latest)


if __name__ == "__main__":
    main()
