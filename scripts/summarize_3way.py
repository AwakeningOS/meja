#!/usr/bin/env python3
"""Generate and validate unified 11-benchmark V15 comparison table for Centipede-SOMA 3-way trial."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "assets"

CANONICAL_V15_DATA_SHA256 = "873833dfd5bdfbb50e56b79477cfc7370ee7d567b663e0f14d9784828b83438a"
MC_NORMALIZED = frozenset(("arc_easy", "arc_challenge", "openbookqa", "hellaswag"))
CANONICAL_COUNTS = {
    "arc_easy": 2376,
    "arc_challenge": 1172,
    "openbookqa": 500,
    "hellaswag": 10042,
    "winogrande": 1267,
    "boolq": 3270,
    "mmlu": 14042,
    "lambada": 5153,
    "blimp": 670,
    "wikitext103": 1147070,
    "gsm8k": 200,
}

EXTERNAL7 = (
    ("arc_easy", "acc_norm", "ARC-E*"),
    ("arc_challenge", "acc_norm", "ARC-C*"),
    ("openbookqa", "acc_norm", "OBQA*"),
    ("hellaswag", "acc_norm", "Hella*"),
    ("winogrande", "acc", "WinoG"),
    ("boolq", "acc", "BoolQ"),
    ("mmlu", "acc", "MMLU"),
)


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _accuracy(row: dict, n: int, key: str, correct: str) -> bool:
    right = row.get(correct)
    return (type(right) is int and 0 <= right <= n and _number(row.get(key))
            and abs(row[key] - right / n) <= 1e-4)


def check_benchmarks(benchmarks: dict, *, require_boolq_breakdown: bool = True) -> bool:
    if not isinstance(benchmarks, dict) or set(benchmarks.keys()) != set(CANONICAL_COUNTS.keys()):
        return False
    for name, n in CANONICAL_COUNTS.items():
        row = benchmarks[name]
        if not isinstance(row, dict):
            return False
        if name == "wikitext103":
            if not (_number(row.get("nll")) and _number(row.get("ppl")) and row["ppl"] > 0.0
                    and type(row.get("tokens")) is int and row["tokens"] > 0):
                return False
            continue
        if row.get("total") != n:
            return False
        if name in MC_NORMALIZED:
            if not (_accuracy(row, n, "acc", "correct_raw") and _accuracy(row, n, "acc_norm", "correct_norm")):
                return False
        elif not _accuracy(row, n, "acc", "correct"):
            return False
        if name == "boolq" and require_boolq_breakdown:
            yes, no = row.get("yes_total"), row.get("no_total")
            if not (type(yes) is type(no) is int and yes > 0 and no > 0 and yes + no == n
                    and _accuracy(row, yes, "yes_acc", "yes_correct")
                    and _accuracy(row, no, "no_acc", "no_correct")):
                return False
    return True


def verify_arm_eval_file(path: Path, expected_variant: str, expected_step: int = 1000) -> bool:
    if not path.is_file():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if raw.get("step") != expected_step or raw.get("variant") != expected_variant:
        return False
    contract = raw.get("contract") or {}
    if contract.get("data_sha256") != CANONICAL_V15_DATA_SHA256:
        return False
    if not check_benchmarks(raw.get("benchmarks"), require_boolq_breakdown=True):
        return False
    dump_info = raw["benchmarks"]["gsm8k"].get("generation_dump") or {}
    dump_path = path.parent / f"gsm8k_v15_{expected_step:06d}.jsonl"
    if not dump_path.is_file() or dump_info.get("rows") != 200:
        return False
    with dump_path.open("rb") as f:
        sha = (hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest())
    return dump_info.get("sha256") == sha


def load_entry(label: str, path: Path, *, expected_variant: str | None = None, expected_step: int | None = None) -> dict:
    if not path.is_file():
        return {"label": label, "status": "PENDING", "path": str(path)}
    if expected_variant is not None and expected_step is not None:
        if not verify_arm_eval_file(path, expected_variant, expected_step):
            return {"label": label, "status": "INVALID_OR_INCOMPLETE", "path": str(path)}
    raw = json.loads(path.read_text(encoding="utf-8"))
    b = raw["benchmarks"]
    strict_boolq = expected_variant is not None
    if not check_benchmarks(b, require_boolq_breakdown=strict_boolq):
        return {"label": label, "status": "INVALID_METRICS", "path": str(path)}
    ext7 = sum(b[k][m] for k, m, _ in EXTERNAL7) / len(EXTERNAL7)
    return {
        "label": label,
        "status": "OK",
        "path": str(path),
        "ext7": ext7 * 100.0,
        "arc_easy": b["arc_easy"]["acc_norm"] * 100.0,
        "arc_challenge": b["arc_challenge"]["acc_norm"] * 100.0,
        "openbookqa": b["openbookqa"]["acc_norm"] * 100.0,
        "hellaswag": b["hellaswag"]["acc_norm"] * 100.0,
        "winogrande": b["winogrande"]["acc"] * 100.0,
        "boolq": b["boolq"]["acc"] * 100.0,
        "mmlu": b["mmlu"]["acc"] * 100.0,
        "lambada": b["lambada"]["acc"] * 100.0,
        "blimp": b["blimp"]["acc"] * 100.0,
        "wt103_ppl": b["wikitext103"]["ppl"],
        "gsm8k": b["gsm8k"]["acc"] * 100.0,
        "data_sha256": (raw.get("contract") or {}).get("data_sha256"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--verify-arm", nargs=2, metavar=("VARIANT", "EVAL_JSON"),
                    help="Exit 0 iff the arm's V15 JSON and GSM8K dump pass full integrity validation")
    ap.add_argument("--expected-step", type=int, default=1000)
    args = ap.parse_args()

    if args.verify_arm:
        variant, json_path = args.verify_arm
        ok = verify_arm_eval_file(Path(json_path), variant, args.expected_step)
        sys.exit(0 if ok else 1)

    out_dir = args.results_dir
    specs = [
        ("Base (Step 0, Unified V15)", ASSETS / "unified_base_minicpm5_1b.json", None, None),
        ("Official Instruct (Ref)", ASSETS / "unified_minicpm5_1b_instruct.json", None, None),
        ("FJPT Full @1000 (Seed 1)", ASSETS / "fjpt_full_EVAL_V15_001000.json", None, None),
        ("FJPT Full @2000 (Seed 1)", ASSETS / "fjpt_full_EVAL_V15_002000.json", None, None),
        ("FJPT Full @3000 (Seed 1)", ASSETS / "fjpt_full_s1_EVAL_V15_003000.json", None, None),
        ("FJPT Full @3000 (Seed 2)", ASSETS / "fjpt_full_s2_EVAL_V15_003000.json", None, None),
        ("Plan A: No Jacobian @3000", ASSETS / "plan_a_no_jacobian_003000.json", None, None),
        ("Plan A: No Annealing @3000", ASSETS / "plan_a_no_annealing_003000.json", None, None),
    ]
    for leg_lbl, leg_sub, leg_var in (
        ("Proto-A: Hybrid-Jacobian @1000", "proto_a_hybrid_jac_1000", "proto_a_hybrid_jac"),
        ("Proto-B: +Mukade-Gate @1000", "proto_b_mukade_gate_1000", "proto_b_mukade_gate"),
        ("Proto-C: +Day-Night @1000", "proto_c_day_night_1000", "proto_c_day_night"),
    ):
        leg_path = out_dir / leg_sub / "EVAL_V15_001000.json"
        if leg_path.is_file():
            specs.append((leg_lbl, leg_path, leg_var, 1000))
    if out_dir.is_dir():
        for d_dir in sorted(out_dir.glob("proto_d_coev_unified_*")):
            if not d_dir.is_dir():
                continue
            run_tag = d_dir.name.removeprefix("proto_d_coev_unified_")
            for ev_file in sorted(d_dir.glob("EVAL_V15_*.json")):
                try:
                    st_num = int(ev_file.stem.split("_")[-1])
                except ValueError:
                    continue
                specs.append((f"Proto-D: Unified-Coev @{st_num} ({run_tag}st)", ev_file, "proto_d_coev_unified", st_num))
    rows = [load_entry(lbl, p, expected_variant=v, expected_step=s) for lbl, p, v, s in specs]
    base_ext7 = rows[0].get("ext7", 0.0)
    fjpt3k_ext7 = rows[4].get("ext7", base_ext7)

    lines = [
        "# Unified Centipede-SOMA Summary (`MiniCPM5-1B-Base`, Canonical Unified V15)",
        "",
        "| Model / Variant | Ext7 Avg | vs Base | vs FJPT@3k | ARC-E* | ARC-C* | OBQA* | Hella* | WinoG | BoolQ | MMLU | LAMBADA | BLiMP | WT103 PPL | GSM8K |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["status"] != "OK":
            lines.append(f"| **{r['label']}** | *({r['status']})* | — | — | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        d_base = r["ext7"] - base_ext7
        d_fjpt = r["ext7"] - fjpt3k_ext7
        lines.append(
            f"| **{r['label']}** | **{r['ext7']:.2f}%** | {d_base:+.2f} | {d_fjpt:+.2f} "
            f"| {r['arc_easy']:.2f} | {r['arc_challenge']:.2f} | {r['openbookqa']:.2f} "
            f"| {r['hellaswag']:.2f} | {r['winogrande']:.2f} | {r['boolq']:.2f} | {r['mmlu']:.2f} "
            f"| {r['lambada']:.2f} | {r['blimp']:.2f} | {r['wt103_ppl']:.2f} | **{r['gsm8k']:.2f}%** |"
        )

    md_text = "\n".join(lines) + "\n"
    print("\n" + md_text, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SUMMARY_3WAY_1000.md").write_text(md_text, encoding="utf-8")
    (out_dir / "SUMMARY_3WAY_1000.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
