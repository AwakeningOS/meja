#!/usr/bin/env python3
"""Generate publication-quality vector PDF and 300-DPI PNG figures for the MeJA paper directly from primary V15 JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "results" / "v15_evals"
FIG_DIR = ROOT / "paper" / "figures"


def load_eval(rel_path: str) -> dict:
    p = EVAL_ROOT / rel_path
    d = json.loads(p.read_text(encoding="utf-8"))
    b = d["benchmarks"]
    ae_n = b["arc_easy"]["acc_norm"] * 100.0
    ae_r = b["arc_easy"]["acc"] * 100.0
    ac = b["arc_challenge"]["acc_norm"] * 100.0
    ob = b["openbookqa"]["acc_norm"] * 100.0
    hs = b["hellaswag"]["acc_norm"] * 100.0
    wg = b["winogrande"]["acc"] * 100.0
    bq = b["boolq"]["acc"] * 100.0
    by = b["boolq"]["pred_yes_rate"]
    mm = b["mmlu"]["acc"] * 100.0
    lm = b["lambada"]["acc"] * 100.0
    bl = b["blimp"]["acc"] * 100.0
    gs = b["gsm8k"]["acc"] * 100.0
    wp = b["wikitext103"]["ppl"]
    e7 = d["external7_avg"] * 100.0
    a10 = (ae_n + ac + ob + hs + wg + bq + mm + lm + bl + gs) / 10.0
    step = int(d.get("identity", {}).get("step", d.get("step", 0)) or 0)
    if step == 0 and "EVAL_V15_" in p.name:
        digits = "".join(ch for ch in p.stem.split("EVAL_V15_")[-1][:6] if ch.isdigit())
        if digits:
            step = int(digits)
    return dict(
        step=step, avg10=a10, ext7=e7, arc_e=ae_n, arc_e_raw=ae_r, arc_c=ac,
        obqa=ob, hella=hs, wino=wg, boolq=bq, boolq_yes=by, mmlu=mm,
        lambada=lm, blimp=bl, gsm8k=gs, ppl=wp,
    )


def load_series(folder: str, steps: list[int], base: dict) -> list[dict]:
    out = [dict(base, step=0)]
    for s in steps:
        out.append(load_eval(f"{folder}/EVAL_V15_{s:06d}.json"))
        out[-1]["step"] = s
    return out


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def save_both(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig1_pareto(base: dict, inst: dict, fjpt_s1: dict, fjpt_s2: dict, v292: list[dict], v32: list[dict], v33: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): Avg10_norm vs WikiText-103 PPL (Non-Destructive Frontier)
    ax1.scatter(base["ppl"], base["avg10"], s=95, color="#374151", marker="o", zorder=5, label="Pretrained Base (Step 0)")
    ax1.scatter(inst["ppl"], inst["avg10"], s=115, color="#dc2626", marker="X", zorder=6, label="Official Instruct (Backprop SFT/RL)")

    fjpt_pts = [base, load_eval("01_fjpt_parent/EVAL_V15_001000.json"), load_eval("01_fjpt_parent/EVAL_V15_002000.json"), fjpt_s1]
    ax1.plot([p["ppl"] for p in fjpt_pts], [p["avg10"] for p in fjpt_pts], color="#9ca3af", lw=1.6, ls="--", marker="s", ms=4.5, label="Parent FJPT (0→3k)")
    ax1.scatter(fjpt_s2["ppl"], fjpt_s2["avg10"], s=40, color="#9ca3af", marker="s")

    ax1.plot([p["ppl"] for p in v292], [p["avg10"] for p in v292], color="#0284c7", lw=2.2, alpha=0.9, label="MeJA v2.9.2 (440p, 0→12k)")
    ax1.scatter(v292[-1]["ppl"], v292[-1]["avg10"], s=95, color="#0284c7", marker="*", zorder=7)

    ax1.plot([p["ppl"] for p in v32], [p["avg10"] for p in v32], color="#7c3aed", lw=1.8, alpha=0.8, label="MeJA v3.2 (1,971p, 0→12k)")
    ax1.plot([p["ppl"] for p in v33], [p["avg10"] for p in v33], color="#059669", lw=1.8, alpha=0.85, label="MeJA v3.3 (2,009p, 0→20k)")
    ax1.scatter(v33[-2]["ppl"], v33[-2]["avg10"], s=75, color="#059669", marker="D", zorder=6)

    ax1.annotate("MeJA v2.9.2 @12k\n(53.90%, PPL 14.17)", xy=(v292[-1]["ppl"], v292[-1]["avg10"]),
                 xytext=(15.4, 53.88), arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.1),
                 fontsize=8.2, fontweight="bold", color="#0369a1")
    ax1.annotate("Alignment Tax:\nWT103 PPL 14.02 → 24.08\n(Avg10: 52.22%)", xy=(inst["ppl"], inst["avg10"]),
                 xytext=(18.4, 52.58), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
                 fontsize=8.0, color="#b91c1c")
    ax1.set_xlabel("WikiText-103 Perplexity ↓ (Lower = Preserved Fluency)")
    ax1.set_ylabel("10-Benchmark Macro-Average (Avg10, %) ↑")
    ax1.set_title("(a) Capability vs. Fluency Preservation Frontier")
    ax1.set_xlim(13.6, 25.0)
    ax1.set_ylim(51.9, 54.28)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Per-Benchmark Delta vs Base
    metrics = [
        ("lambada", "LAMBADA"),
        ("hella", "HellaSwag"),
        ("blimp", "BLiMP"),
        ("arc_e", "ARC-Easy"),
        ("gsm8k", "GSM8K"),
        ("mmlu", "MMLU"),
        ("obqa", "OBQA"),
        ("boolq", "BoolQ"),
    ]
    x = np.arange(len(metrics))
    w = 0.27
    d_inst = [inst[k] - base[k] for k, _ in metrics]
    d_292 = [v292[-1][k] - base[k] for k, _ in metrics]
    d_33 = [v33[-1][k] - base[k] for k, _ in metrics]

    ax2.axhline(0.0, color="#374151", lw=1.0)
    ax2.bar(x - w, d_inst, width=w, color="#ef4444", alpha=0.85, label="Official Instruct (Backprop)")
    ax2.bar(x, d_292, width=w, color="#0284c7", alpha=0.92, label="MeJA v2.9.2 @12k (440p)")
    ax2.bar(x + w, d_33, width=w, color="#059669", alpha=0.90, label="MeJA v3.3 @20k (2,009p)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in metrics], rotation=22, ha="right")
    ax2.set_ylabel("Score Change vs. Pretrained Base (pt)")
    ax2.set_title("(b) Per-Task Gain / Forgetting Profile vs. Base")
    ax2.set_ylim(-19.8, 15.2)
    ax2.annotate("-18.4 pt", xy=(0 - w, d_inst[0]), xytext=(-0.48, -16.5), fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig1_pareto_non_destructive")


def plot_fig2_scaling(base: dict, inst: dict, fjpt: list[dict], v27: list[dict], v292: list[dict], v32: list[dict], v33: list[dict]):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    panels = [
        (axes[0, 0], "avg10", "(a) 10-Benchmark Macro-Average (Avg10, %) ↑", True),
        (axes[0, 1], "ext7", "(b) 7-Benchmark External Average (Ext7, %) ↑", True),
        (axes[1, 0], "arc_e", "(c) ARC-Easy Normalized Accuracy (%) ↑", True),
        (axes[1, 1], "lambada", "(d) LAMBADA Contextual Completion (%) ↑", False),
    ]

    for ax, key, title, show_inst in panels:
        ax.axhline(base[key], color="#6b7280", lw=1.1, ls=":", label=f"Base ({base[key]:.2f}%)")
        if show_inst:
            ax.axhline(inst[key], color="#dc2626", lw=1.2, ls="--", alpha=0.85, label=f"Official Instruct ({inst[key]:.2f}%)")

        ax.plot([p["step"] / 1000 for p in fjpt], [p[key] for p in fjpt], color="#9ca3af", lw=1.7, ls="--", marker="s", ms=4, label="Parent FJPT (3k)")
        ax.plot([p["step"] / 1000 for p in v27], [p[key] for p in v27], color="#f59e0b", lw=1.7, ls="-.", marker="^", ms=4, label="Fixed-KL Wall v2.7 (3k)")
        ax.plot([p["step"] / 1000 for p in v292], [p[key] for p in v292], color="#0284c7", lw=2.3, marker="o", ms=3.8, label="MeJA v2.9.2 (440p, 12k)")
        ax.plot([p["step"] / 1000 for p in v32], [p[key] for p in v32], color="#7c3aed", lw=2.0, marker="v", ms=3.5, alpha=0.85, label="MeJA v3.2 (1,971p, 12k)")
        ax.plot([p["step"] / 1000 for p in v33], [p[key] for p in v33], color="#059669", lw=2.3, marker="D", ms=3.4, label="MeJA v3.3 (2,009p, 20k)")

        ax.set_title(title)
        ax.set_xlabel("Optimization Steps (thousands, zero .backward())")
        ax.set_xlim(-0.4, 20.6)
        if key == "lambada":
            ax.set_ylim(54.45, 59.82)
            ax.text(
                2.8, 54.66,
                f"Official Instruct drops to {inst['lambada']:.2f}% (-18.4 pt)",
                fontsize=7.8, color="#b91c1c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fca5a5", alpha=0.95),
            )
        ax.legend(loc="lower right" if key in ("arc_e", "lambada") else "best", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig2_20k_scaling_trajectories")


def plot_fig3_ablations(base: dict, v292_orig: list[dict], v292_bos1: list[dict], v292_clean: list[dict], v32_clean: list[dict], v33_clean: list[dict]):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel (a): Early failure modes vs Two-tier proximal breakthrough (@1k-3k)
    proto_a = load_eval("02_early_prototypes_failed/proto_a_hybrid_jac_001000.json")
    proto_c = load_eval("02_early_prototypes_failed/proto_c_day_night_001000.json")
    v27_3k = load_eval("03_v27_fixed_kl_wall/EVAL_V15_003000.json")
    v30_1k = load_eval("05_v30_gram_merge_negative/EVAL_V15_001000.json")
    fjpt_3k = load_eval("01_fjpt_parent/EVAL_V15_003000_seed1.json")
    v29_3k = load_eval("04_v29_proximal_breakthrough/EVAL_V15_003000.json")

    names_a = ["Base", "Proto-C\nDay/Night", "Proto-A\nAsync", "v2.7\nFixed KL", "FJPT\n@3k", "v3.0\nGram QP", "MeJA v2.9\nProximal"]
    vals_a = [base["ext7"], proto_c["ext7"], proto_a["ext7"], v27_3k["ext7"], fjpt_3k["ext7"], v30_1k["ext7"], v29_3k["ext7"]]
    cols_a = ["#6b7280", "#ef4444", "#f87171", "#f59e0b", "#9ca3af", "#a855f7", "#0284c7"]
    bars = ax1.bar(np.arange(len(names_a)), vals_a, color=cols_a, width=0.58)
    ax1.axhline(base["ext7"], color="#374151", ls=":", lw=1.0)
    ax1.set_xticks(np.arange(len(names_a)))
    ax1.set_xticklabels(names_a, fontsize=7.5)
    ax1.set_ylim(51.1, 52.75)
    ax1.set_ylabel("External 7-Task Average (Ext7, %)")
    ax1.set_title("(a) Control & Homeostasis Ablations")
    for b_rect, v in zip(bars, vals_a):
        ax1.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # Panel (b): Controller complexity vs multi-task balance (@12k Clean)
    v31_2k = load_eval("07_v31_1498p_cot_shortcut_fail/EVAL_V15_002000.json")
    c_labels = ["Avg10 (%)", "Ext7 (%)", "MMLU (%)", "GSM8K (%)"]
    xc = np.arange(len(c_labels))
    wc = 0.20
    s_440 = [v292_clean[-1]["avg10"], v292_clean[-1]["ext7"], v292_clean[-1]["mmlu"], v292_clean[-1]["gsm8k"]]
    s_1498 = [v31_2k["avg10"], v31_2k["ext7"], v31_2k["mmlu"], v31_2k["gsm8k"]]
    s_1971 = [v32_clean[-1]["avg10"], v32_clean[-1]["ext7"], v32_clean[-1]["mmlu"], v32_clean[-1]["gsm8k"]]
    s_2009 = [v33_clean[12]["avg10"], v33_clean[12]["ext7"], v33_clean[12]["mmlu"], v33_clean[12]["gsm8k"]]

    ax2.bar(xc - 1.5 * wc, s_440, width=wc, color="#0284c7", label="v2.9.2 (440p, 1-Clutch @12k)")
    ax2.bar(xc - 0.5 * wc, s_1498, width=wc, color="#f59e0b", label="v3.1 (1,498p, 2-Clutch @2k)")
    ax2.bar(xc + 0.5 * wc, s_1971, width=wc, color="#7c3aed", label="v3.2 (1,971p, 3-Clutch @12k)")
    ax2.bar(xc + 1.5 * wc, s_2009, width=wc, color="#059669", label="v3.3 (2,009p, Self-Bal @12k)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels)
    ax2.set_ylim(24.0, 56.5)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Ganglion Size & Clutch Decomposition")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel (c): Data scarcity 2nd-epoch dip & BOS=1 bug vs Clean zero-repeat Elite-12k on GSM8K
    ax3.plot([p["step"] / 1000 for p in v292_orig], [p["gsm8k"] for p in v292_orig],
             color="#d97706", lw=1.9, ls="--", marker="^", ms=4.5, label="Small-Pool Stream (5.3k GSM → 2nd-epoch dip)")
    ax3.plot([p["step"] / 1000 for p in v292_bos1], [p["gsm8k"] for p in v292_bos1],
             color="#dc2626", lw=1.8, ls=":", marker="x", ms=5, label="Elite-12k w/ BOS=1 (</s>) Tokenizer Bug")
    ax3.plot([p["step"] / 1000 for p in v292_clean], [p["gsm8k"] for p in v292_clean],
             color="#0284c7", lw=2.2, marker="o", ms=4, label="Clean Elite-12k (0.96 ep mean, BOS=0)")
    ax3.axvline(5.0, color="#d97706", lw=0.9, ls=":", alpha=0.7)
    ax3.text(5.15, 35.3, "1.0 epoch exhausted\n(5,342 GSM items)", fontsize=7.4, color="#b45309")
    ax3.set_xlabel("Optimization Steps (thousands)")
    ax3.set_ylabel("GSM8K 4-Shot Exact Match (%)")
    ax3.set_title("(c) Epoch Recycling & Tokenizer Forensics")
    ax3.set_ylim(24.6, 37.2)
    ax3.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.94)

    fig.tight_layout()
    save_both(fig, "fig3_ablations_and_failure_modes")


def plot_fig4_boundary(base: dict, v292: list[dict], v33: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel (a): Target Loss Token Share in 29-Bank OMNI_ELITE_12K
    cats = [
        "General Prose &\nDialogue (12/29)",
        "Math & Multi-Step\nCoT (7/29)",
        "Code & Tool\nJSON (3/29)",
        "Science 4-Choice\nMC (6/29)",
        "Yes/No Reading\nBoolQ (1/29)",
    ]
    sched_share = [41.38, 24.14, 10.34, 20.69, 3.45]
    loss_share = [54.73, 35.10, 9.58, 0.55, 0.05]
    y = np.arange(len(cats))
    h = 0.35
    ax1.barh(y - h / 2, sched_share, height=h, color="#93c5fd", label="Example Schedule Share (%)")
    bars_l = ax1.barh(y + h / 2, loss_share, height=h, color="#0284c7", label="Supervised Target-Token Share (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Percentage of 29-Bank Stream (%)")
    ax1.set_title("(a) Schedule vs. Target-Token Budget (OMNI_ELITE_12K)", pad=8)
    ax1.set_xlim(0, 63)
    for rect, v in zip(bars_l, loss_share):
        ax1.text(v + 0.8, rect.get_y() + rect.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.0, fontweight="bold", color="#0369a1")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Relative Gain over 20,000 Steps: Generative/Reasoning Climb vs Prompt-Bound Plateau
    steps_k = [p["step"] / 1000 for p in v33]
    ax2.axhline(0.0, color="#374151", lw=1.0, ls=":")
    ax2.plot(steps_k, [p["lambada"] - base["lambada"] for p in v33], color="#059669", lw=2.2, marker="o", ms=3.5, label="LAMBADA (+4.09 pt @20k)")
    ax2.plot(steps_k, [p["arc_e"] - base["arc_e"] for p in v33], color="#0284c7", lw=2.2, marker="s", ms=3.5, label="ARC-Easy (+3.70 pt @20k)")
    ax2.plot(steps_k, [p["obqa"] - base["obqa"] for p in v33], color="#7c3aed", lw=1.8, marker="^", ms=3.5, label="OpenBookQA (+1.40 pt @20k)")
    ax2.plot(steps_k, [p["boolq"] - base["boolq"] for p in v33], color="#d97706", lw=1.9, ls="--", marker="d", ms=3.5, label="BoolQ (+0.64 pt plateau)")
    ax2.plot([p["step"] / 1000 for p in v292], [p["mmlu"] - base["mmlu"] for p in v292], color="#dc2626", lw=1.9, ls="-.", marker="v", ms=3.5, label="MMLU v2.9.2 (+2.01 pt @12k, 1-tok cap)")

    ax2.set_xlabel("Optimization Steps (thousands)")
    ax2.set_ylabel("Accuracy Gain over Step-0 Base (pt)")
    ax2.set_title("(b) Multi-Token Reasoning Climb vs. 1-Token Prompt-Bound Ceiling", pad=8)
    ax2.set_xlim(-0.4, 20.6)
    ax2.set_ylim(-0.75, 5.15)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    fig.tight_layout(pad=1.2)
    save_both(fig, "fig4_token_budget_and_boundary")


def main():
    setup_style()
    base = load_eval("00_baselines/base_minicpm5_1b_step0.json")
    inst = load_eval("00_baselines/official_minicpm5_1b_instruct.json")
    fjpt_s1 = load_eval("01_fjpt_parent/EVAL_V15_003000_seed1.json")
    fjpt_s1["step"] = 3000
    fjpt_s2 = load_eval("01_fjpt_parent/EVAL_V15_003000_seed2.json")
    fjpt_s2["step"] = 3000

    fjpt = [
        dict(base, step=0),
        dict(load_eval("01_fjpt_parent/EVAL_V15_001000.json"), step=1000),
        dict(load_eval("01_fjpt_parent/EVAL_V15_002000.json"), step=2000),
        fjpt_s1,
    ]
    v27 = load_series("03_v27_fixed_kl_wall", [1000, 2000, 3000], base)
    v292_clean = load_series("10_v292_elite12k_clean", list(range(1000, 13000, 1000)), base)
    v32_clean = load_series("11_v32_elite12k_clean", list(range(1000, 13000, 1000)), base)
    v33_clean = load_series("12_v33_elite20k_clean", list(range(1000, 21000, 1000)), base)

    v292_orig = [dict(base, step=0)]
    for s in (1000, 2000, 5000, 6000, 7000):
        rec = load_eval(f"06_v292_decisions_original/EVAL_V15_{s:06d}.json")
        rec["step"] = s
        v292_orig.append(rec)
    v292_bos1 = load_series("09_v292_elite12k_bos1_bug", [1000, 2000, 3000, 4000, 5000], base)

    plot_fig1_pareto(base, inst, fjpt_s1, fjpt_s2, v292_clean, v32_clean, v33_clean)
    plot_fig2_scaling(base, inst, fjpt, v27, v292_clean, v32_clean, v33_clean)
    plot_fig3_ablations(base, v292_orig, v292_bos1, v292_clean, v32_clean, v33_clean)
    plot_fig4_boundary(base, v292_clean, v33_clean)
    print("Generated all 4 publication figures (PDF + PNG) in", FIG_DIR)


if __name__ == "__main__":
    main()
