# Reproducibility, Code SHA-256 Audit, and Decontamination Specification

## 1. Unified V15 Evaluation Contract (`data_sha256 = 873833dfd5bdfbb5...`)

Every single one of the **81** primary evaluation artifacts under [`results/v15_evals/`](../results/v15_evals/) (spanning all 13 experimental series on `openbmb/MiniCPM5-1B-Base`, pinned commit `777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987`) was scored under the identical, cryptographically locked **Unified V15 contract**:

- **Evaluation Dataset Payload Digest (`data_sha256`)**: `873833dfd5bdfbb50e56b79477cfc7370ee7d567b663e0f14d9784828b83438a`
- **Precision & Prompting**: BFloat16 (`bf16`), uniform raw completion (`0`-shot multiple choice; fixed `4`-shot exact-match `GSM8K`), `max_tokens = 4096`
- **Benchmark Item Counts**: `ARC-Easy` (`2,376`), `ARC-Challenge` (`1,172`), `OpenBookQA` (`500`), `HellaSwag` (`10,042`), `WinoGrande` (`1,267`), `BoolQ` (`3,270`), `MMLU` (`14,042` across all 57 subjects), `LAMBADA` (`5,153`), `BLiMP` (`670`), `GSM8K` (`200`), and `WikiText-103 Perplexity` (`1,024` window, `512` stride, `252,303` scored tokens)
- **Evaluator Source Digests**: All 4 files in [`src/soma/v15_eval/`](../src/soma/v15_eval/) are **100% byte-identical** to the SHA-256 digests recorded in every `EVAL_V15_*.json`.

---

## 2. Release Source Tree vs. Recorded `RUN_CONTRACT.json` Digests

Historical `RUN_CONTRACT.json` files are preserved unmodified as immutable experimental records. Below is the file-by-file SHA-256 audit comparing the released files against [`results/v15_evals/12_v33_elite20k_clean/RUN_CONTRACT.json`](../results/v15_evals/12_v33_elite20k_clean/RUN_CONTRACT.json):

| Repository Path | Recorded `RUN_CONTRACT` SHA-256 | Released File SHA-256 | Status / Notes |
| :--- | :--- | :--- | :--- |
| `scripts/run_centipede_soma_coev.py` | `d8eb36dbcf61dbb8...` | `562803c26b57cf52...` | PyTorch 2.2 portability: `str(path)` passed to `torch.load(..., mmap=True)` |
| `src/soma/coev_ganglion.py` | `ab41e0911f685db5...` | `2d3d59df0ed41fc9...` | 1-line release audit fix: explicit ES rollback on zero-movement idle chunks (`not bank.has_any_active`) |
| `src/soma/filter.py` | `1f23abdde7711cbf...` | `1f23abdde7711cbf...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/forage.py` | `a728d3739e3aeb42...` | `a728d3739e3aeb42...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/metabolism.py` | `7b7856ac4cc9dca1...` | `7b7856ac4cc9dca1...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/mukade_fusion.py` | `34799e0b62ed8c21...` | `34799e0b62ed8c21...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/rank_cuda.py` | `154e02afd01633ca...` | `154e02afd01633ca...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/runtime.py` | `a6467755f06152b0...` | `23cd09a6da6f5719...` | Removed 2-line unused non-MiniCPM5 model-type check |
| `src/soma/storage.py` | `5b073882665f5d9c...` | `5b073882665f5d9c...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/stream.py` | `62e7e55f99e4555c...` | `a2ec18ca2c15912e...` | Python 3.10 portability fallback when `hashlib.file_digest` is unavailable |
| `src/soma/wave.py` | `cc2d5e777cade49e...` | `cc2d5e777cade49e...` | **Byte-identical** to `RUN_CONTRACT.json` |
| `src/soma/v15_eval/__init__.py` | `9f6652a16046fcb3...` | `9f6652a16046fcb3...` | **Byte-identical** (`evaluation_contract` locked) |
| `src/soma/v15_eval/benchmark_data.py` | `27b640a04c5d5ee3...` | `27b640a04c5d5ee3...` | **Byte-identical** (`evaluation_contract` locked) |
| `src/soma/v15_eval/scoring.py` | `322c72826b681907...` | `322c72826b681907...` | **Byte-identical** (`evaluation_contract` locked) |
| `src/soma/v15_eval/blimp_fixed_670.jsonl` | `d9dd45624db1dccd...` | `d9dd45624db1dccd...` | **Byte-identical** (`evaluation_contract` locked) |

---

## 3. 29-Bank Stream Provenance and 13-Gram Decontamination

- **Decontamination Scope**: All 29 training banks follow the upstream provenance and NFKC/casefolded exact-match (`123,416` reference strings) plus `3,062,532` 13-word surface n-gram decontamination pipeline against all 33 evaluation splits documented in parent FJPT (`DOI: 10.5281/zenodo.24811498`, `https://github.com/AwakeningOS/fjpt`).
- **Curated Near-Single-Pass Whitelists**: All exact selected item indices and pinned holdout manifests used in this paper are bundled directly in [`src/soma/`](../src/soma/):
  - `clean_elite12k_whitelist.json.gz` + `clean_pin_holdout_whitelist.json.gz` (`OMNI_ELITE_12K`: `298,822` train + `348` pinned holdouts; mean `0.96` epochs at 12,000 steps, max `1.15` epochs on `arc`, exact `5,294 : 5,294` `BoolQ` balance; `pair1k_sha256 = cd11394a125d1db73e2360ecba51ec3f75e9c7f5fd0a5ced0cf84140a506edc6`).
  - `clean_elite20k_whitelist.json.gz` + `clean_elite20k_pin_holdout_whitelist.json.gz` (`OMNI_ELITE_20K`: strict superset with `477,187` train + `348` pinned holdouts; mean `1.01` epochs at 20,000 steps, `94.12%` unseen draws across Steps 12,001–20,000; `pair1k_sha256 = 580509cff615a621ba3e005bd3c1580a0d25099bd602502730f4245f9b1d52aa`).
