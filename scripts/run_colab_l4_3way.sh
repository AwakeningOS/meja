#!/usr/bin/env bash
# Colab L4 (24GB VRAM, <= 6 CU / ~2.5h) 3-way Centipede-SOMA showdown on MiniCPM5-1B-Base.
# Enforces exact 24,000-example schedule parity & canonical V15 11-benchmark integrity.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive/MyDrive}"
DRIVE_OUT="${DRIVE_OUT:-${DRIVE_MOUNT}/centipede_soma_3way}"
OMNI_EXTRACT="/content/omni_v3_1b"
OMNI_MARKER="${OMNI_EXTRACT}/.extracted_v3.ok"
HF_CACHE="/content/hf_cache"
STREAM_CACHE="/content/stream_cache_minicpm5_1b.json"
MAX_RUN_SECONDS="${MAX_RUN_SECONDS:-0}"         # 0 = run all 3 arms to completion (set >0 to enforce wall-clock cap)
MIN_ARM_SECONDS="${MIN_ARM_SECONDS:-2100}"      # Used only when MAX_RUN_SECONDS > 0
LAUNCH_EPOCH="$(date +%s)"

if [ ! -d "${DRIVE_MOUNT}" ]; then
  echo "ERROR: Google Drive is not mounted at ${DRIVE_MOUNT}" >&2
  exit 1
fi

mkdir -p "${DRIVE_OUT}" "${HF_CACHE}"

# Verify BF16-capable GPU (reject T4 sm_75 immediately so zero CU is wasted)
python3 - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("ERROR: No CUDA GPU detected.")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"[gpu] {name} | sm_{cap[0]}{cap[1]} | VRAM={vram_gb:.1f} GB", flush=True)
if cap[0] < 8:
    sys.exit(f"ERROR: {name} (sm_{cap[0]}{cap[1]}) lacks native BFloat16 Tensor Cores. Select L4 or A100.")
PY

if ! pgrep -f "run_centipede_soma_3way.py" >/dev/null 2>&1; then
  rm -f /tmp/soma-3090-device0.lock
fi

if ! command -v zstd >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y zstd
fi

python3 -c "import pyarrow, safetensors, accelerate, transformers" >/dev/null 2>&1 || \
  python3 -m pip install -q -U transformers accelerate safetensors pyarrow huggingface-hub

if [ ! -f "${OMNI_MARKER}" ] || [ ! -f "${OMNI_EXTRACT}/minicpm5_v8/tokenizer.json" ]; then
  OMNI_ARCHIVE="$(find "${DRIVE_MOUNT}" -name 'OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst' -print -quit)"
  if [ -z "${OMNI_ARCHIVE}" ]; then
    echo "ERROR: OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst not found in ${DRIVE_MOUNT}" >&2
    exit 1
  fi
  echo "[setup] Extracting ${OMNI_ARCHIVE} -> ${OMNI_EXTRACT} ..."
  rm -rf "${OMNI_EXTRACT}"
  mkdir -p "${OMNI_EXTRACT}"
  tar --zstd -xf "${OMNI_ARCHIVE}" -C "${OMNI_EXTRACT}"
  touch "${OMNI_MARKER}"
fi

OMNI_DIR="$(dirname "$(find "${OMNI_EXTRACT}" -name 'tokenizer.json' -print -quit)")"
echo "[setup] Canonical 29-bank OMNI dir: ${OMNI_DIR}"

export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

format_progress() {
  python3 -u -c '
import json, sys
for line in sys.stdin:
    try:
        r = json.loads(line)
    except Exception:
        sys.stdout.write(line)
        sys.stdout.flush()
        continue
    ev = r.get("event")
    if ev == "step":
        s = r["step"]
        if s <= 3 or s % 50 == 0:
            vname = r.get("variant", "")
            gb = r.get("peak_reserved_bytes", 0) / 1e9
            sec = r["seconds"]
            aln = r["vec_align"]
            co2 = r.get("inner_rank_co", 0.0)
            co3 = r["high_rank_co"]
            bmx = r["fb_blend_max"]
            in_m = r.get("inner_high_matrices", 0)
            an_m = r.get("high_rank_matrices", 0)
            dw = r.get("day_winner", 0)
            print(
                f"  [{vname}] step {s:4d}/1000 | {sec:.2f}s | VRAM={gb:.1f}GB"
                f" | align={aln:.4f} | c_in={co2:+.4f}({in_m}) | c_anc={co3:+.4f}({an_m})"
                f" | bmax={bmx:.3f} | win={dw}",
                flush=True,
            )
    else:
        sys.stdout.write(line)
        sys.stdout.flush()
'
}

run_variant() {
  local variant="$1"
  local tag="${variant}_1000"
  local save_dir="${DRIVE_OUT}/${tag}"
  local eval_json="${save_dir}/EVAL_V15_001000.json"

  # Full cryptographic & metric integrity check before skipping an already-completed arm
  if python3 -B "${ROOT}/scripts/summarize_3way.py" --results-dir "${DRIVE_OUT}" --verify-arm "${variant}" "${eval_json}" >/dev/null 2>&1; then
    echo "================================================================"
    echo "[skip] ${tag} already verified complete at ${eval_json}"
    echo "================================================================"
    return 0
  fi

  # Optional wall-clock guardrail (active only when MAX_RUN_SECONDS > 0)
  local now_epoch elapsed
  now_epoch="$(date +%s)"
  elapsed=$((now_epoch - LAUNCH_EPOCH))
  if [ "${MAX_RUN_SECONDS}" -gt 0 ]; then
    local remaining=$((MAX_RUN_SECONDS - elapsed))
    if [ ! -f "${save_dir}/checkpoint_latest.pt" ] && [ "${remaining}" -lt "${MIN_ARM_SECONDS}" ]; then
      echo "================================================================"
      echo "[guardrail] Remaining budget (${remaining}s) < ${MIN_ARM_SECONDS}s needed for ${tag}. Stopping cleanly."
      echo "================================================================"
      return 2
    fi
  fi

  echo "================================================================"
  echo "[$(date -Iseconds)] START ${tag} (elapsed=${elapsed}s) -> ${save_dir}"
  echo "================================================================"
  mkdir -p "${save_dir}"

  local vram_gb
  vram_gb="$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1_000_000_000))')"
  local mem_args=()
  if [ "${vram_gb}" -ge 20 ]; then
    echo "[config] ${vram_gb}GB GPU -> --in-memory-master --wave-batch 4 (fast mode)"
    mem_args=(--in-memory-master --wave-batch 4)
  else
    echo "[config] ${vram_gb}GB GPU -> --master-mmap-dir /content/mmap_${tag} --wave-batch 2"
    rm -rf "/content/mmap_${tag}"
    mem_args=(--master-mmap-dir "/content/mmap_${tag}" --wave-batch 2)
  fi

  python3 -B -u "${ROOT}/scripts/run_centipede_soma_3way.py" \
    --variant "${variant}" \
    --model "openbmb/MiniCPM5-1B-Base" \
    --revision "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987" \
    --omni-dir "${OMNI_DIR}" \
    --stream-cache "${STREAM_CACHE}" \
    --hf-cache-dir "${HF_CACHE}" \
    --save-dir "${save_dir}" \
    "${mem_args[@]}" \
    --steps 1000 \
    --horizon-steps 3000 \
    --eval-every 1000 \
    --ckpt-every 1000 \
    --skip-step0-eval \
    --allow-any-cuda \
    --allow-host-migration \
    --auto-resume | format_progress

  rm -rf "/content/mmap_${tag}"
}

for arm in "proto_a_hybrid_jac" "proto_b_mukade_gate" "proto_c_day_night"; do
  rc=0
  run_variant "${arm}" || rc=$?
  if [ "${rc}" -eq 2 ]; then
    break
  elif [ "${rc}" -ne 0 ]; then
    exit "${rc}"
  fi
done

python3 -B "${ROOT}/scripts/summarize_3way.py" --results-dir "${DRIVE_OUT}"
echo "[$(date -Iseconds)] CENTIPEDE-SOMA RUNNER FINISHED CLEANLY!"
