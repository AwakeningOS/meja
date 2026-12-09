# Metameric Jacobian Co-Evolution (MeJA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991661.svg)](https://doi.org/10.5281/zenodo.24991661)

**Non-Destructive Long-Horizon Forward-Only Post-Training of Large Language Models via Tiny Decentralized Ganglia**

**Author**: Yusuke Maeda (AwakeningOS)  
**Paper (alphaXiv)**: [2612.metameric-jacobian-co-evolution-meja](https://www.alphaxiv.org/abs/2612.metameric-jacobian-co-evolution-meja) · **Permanent DOI (Zenodo)**: [10.5281/zenodo.24991661](https://doi.org/10.5281/zenodo.24991661) · **GitHub**: [AwakeningOS/meja](https://github.com/AwakeningOS/meja) · **Hugging Face**: [AwakeningOS/meja](https://huggingface.co/AwakeningOS/meja)

- **English Preprint (arXiv PDF, 11 pages)**: [`paper/main.pdf`](paper/main.pdf) | **Markdown**: [`paper/paper_en.md`](paper/paper_en.md) | **LaTeX Source**: [`paper/main.tex`](paper/main.tex)
- **Japanese Preprint (日本語論文 PDF, 10 pages)**: [`paper/draft_ja.pdf`](paper/draft_ja.pdf) | **Markdown**: [`paper/draft_ja.md`](paper/draft_ja.md)
- **Master Benchmark Ledger (All 81 Verified JSONs across 13 Series)**: [`docs/MASTER_BENCHMARK_LEDGER.md`](docs/MASTER_BENCHMARK_LEDGER.md) & [`results/v15_evals/`](results/v15_evals/)
- **Reproducibility, SHA-256 Contract Audit & 13-Gram Decontamination**: [`docs/REPRODUCIBILITY_AND_CODE_AUDIT.md`](docs/REPRODUCIBILITY_AND_CODE_AUDIT.md)

---

## Overview

**MeJA** (*Metameric Jacobian Adaptation*) updates all internal linear projections of a pretrained causal LLM in standard BFloat16 `torch.inference_mode()` with **zero backpropagation (`.backward()`)**, **zero forward-mode autodiff (JVPs)**, and **zero inference-time LoRA adapters**. Instead of hand-locking layers or decaying a global learning rate on a fixed schedule, every internal projection shares an identical recurrent controller (**`CentipedeGanglion`, 440 parameters / ~1.8 KB in FP32**) co-evolved in state-consistent 8-step chunks (`FusedFactorBank` single-`addmm` replay) alongside hybrid Jacobian pullbacks ($I_d + B_\ell$ residual surrogates × exact closed-form GQA+RoPE and SwiGLU transpose-Jacobian pullbacks).

Long-horizon stability without alignment-tax forgetting is achieved via:
1. **All-Wave Input-Mean Orthogonalization ($V_w \hat{\mu}_x \equiv 0$)**: Eliminates unconditional logit-bias drift caused by hidden-state anisotropy.
2. **Two-Tier KL Homeostasis**: Permanently locks 96 multi-domain continuation tokens (16 passages × 6 trailing tokens across STEM, arithmetic CoT, Python code, and prose) to Step 0 (`outer_kl_max = 0.040`) while advancing up to 96 decision-boundary tokens through a rolling proximal window (`dec_anchor_ema = 0.035`), breaking the 3,000-step forward-only freeze wall with zero cosine cooldown (`12.50–12.55 GB` peak reserved VRAM on a single 24 GB GPU).

![Capability-Fluency Pareto Frontier](paper/figures/fig1_pareto_non_destructive.png)

---

## Headline Unified V15 Results (`MiniCPM5-1B-Base`, 168 Controlled Matrices)

| Model / Configuration | Steps | Ganglion | Avg10 (raw) ↑ | Ext7 ↑ | GSM8K | MMLU | BoolQ | ARC-E (raw) | ARC-C | OBQA | Hella | Wino | LAMB | BLiMP | WT103 PPL ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pretrained Base (Step 0)** | 0 | — | 52.65 (52.99) | 51.52 | 30.50 | 39.15 | 68.90 | 66.46 (69.95) | 36.86 | 33.60 | **56.86** | 58.80 | 55.33 | 80.00 | **14.02** |
| **Official Instruct (Backprop SFT/RL)** | — | — | 52.22 (52.56) | 52.19 | **43.00** | **53.17** | **72.45** | 63.21 (66.62) | 38.14 | 33.40 | 48.77 | 56.20 | 36.95 | 76.87 | 24.08 |
| **Parent FJPT Full (Seed 1)** | 3k | None | 52.54 (52.71) | 51.79 | 27.00 | 40.97 | 66.05 | 68.35 (69.99) | 38.31 | 34.00 | 56.20 | 58.64 | 56.06 | 79.85 | 14.88 |
| **Parent FJPT Full (Seed 2)** | 3k | None | 52.33 (52.67) | 51.98 | 24.50 | 41.37 | 68.81 | 67.38 (70.71) | 38.31 | 33.40 | 56.02 | 58.56 | 55.44 | 79.55 | 14.72 |
| **MeJA v2.9.2 (Clean-12k @12k)** | 12k | **440p** | **53.90** (54.11) | 52.15 | 34.50 | **41.16** | 68.99 | 68.48 (70.54) | 37.37 | 33.80 | 56.68 | 58.56 | 58.57 | 80.90 | 14.17 |
| **MeJA v3.2 (Clean-12k @11k)** | 11k | 1,971p | 53.55 (53.66) | **52.57** | 27.50 | 39.92 | 69.39 | 69.78 (70.83) | **38.48** | 34.80 | 56.26 | **59.35** | 58.70 | **81.34** | 14.21 |
| **MeJA v3.3 (Clean-20k @20k)** | 20k | 2,009p | 53.29 (53.32) | 52.14 | 28.50 | 38.29 | **69.54** | **70.16** (70.50) | 37.71 | **35.00** | 56.11 | 58.17 | **59.42** | 80.00 | 14.31 |

![20,000-Step Scaling Trajectories](paper/figures/fig2_20k_scaling_trajectories.png)

---

## Repository Structure

```text
meja/
├── paper/                          # English arXiv LaTeX/PDF, English & Japanese Markdown/PDF, vector figures
├── docs/                           # Full 81-checkpoint V15 ledger & SHA-256 reproducibility audit
├── results/v15_evals/              # Primary EVAL_V15_*.json, RUN_CONTRACT.json & STREAM_AUDIT.json (13 series)
├── src/soma/                       # Core MeJA engine, closed-form pullbacks, curated whitelists & V15 evaluator
├── scripts/                        # Training/evaluation CLI runners, Colab launcher & figure generator
└── tests/                          # Standalone offline CPU verification suites (autograd poisoned)
```

*(Note: The internal package path `src/soma/` and module filenames are preserved unmodified so historical `RUN_CONTRACT.json` and `evaluation_contract` SHA-256 digests remain directly verifiable.)*

## Offline CPU Verification Suite (Zero GPU or External Data Required)

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_centipede_cpu.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_coev_v2_cpu.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_coev_v31_cpu.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_coev_v32_cpu.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_coev_v33_cpu.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 -B tests/verify_elite12k_and_colab_v292_cpu.py
python3 scripts/plot_meja_paper_figures.py
```

## GPU Execution

```bash
# Minimal 440p single-clutch MeJA v2.9.2 on clean near-single-pass 12k stream:
COEV_ARCH=v2 STREAM_PRESET=clean_v29_decisions_elite12k STEPS=12000 HORIZON_STEPS=12000 \
  EVAL_EVERY=1000 CKPT_EVERY=500 CANARY_STEP=256 bash scripts/run_colab_coev.sh

# Quadrature 3-clutch MeJA v3.2 (1,971p, 12k) or Self-Balancing v3.3 (2,009p, 20k stream):
COEV_ARCH=v33 STREAM_PRESET=clean_v29_decisions_elite20k STEPS=20000 HORIZON_STEPS=20000 \
  EVAL_EVERY=1000 CKPT_EVERY=500 CANARY_STEP=256 bash scripts/run_colab_coev.sh
```

## Citation

```bibtex
@misc{maeda2026meja,
  author       = {Maeda, Yusuke},
  title        = {Metameric Jacobian Co-Evolution: Non-Destructive Long-Horizon Forward-Only Post-Training of Large Language Models via Tiny Decentralized Ganglia},
  publisher    = {Zenodo},
  year         = {2026},
  doi          = {10.5281/zenodo.24991661},
  url          = {https://doi.org/10.5281/zenodo.24991661},
  note         = {alphaXiv: https://www.alphaxiv.org/abs/2612.metameric-jacobian-co-evolution-meja}
}
```

## License

Code is released under the **Apache License 2.0** ([`LICENSE`](LICENSE)); preprint manuscripts and figures in [`paper/`](paper/) are distributed under **CC BY 4.0**.
