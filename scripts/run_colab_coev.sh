#!/usr/bin/env bash
# Unified Centipede-SOMA v2.9.2 / v3.1 / MeJA v3.2 / Self-Balancing MeJA v3.3 Colab and cloud GPU runner.
# Enforces 29-bank balanced OMNI_PHYSICS_CORPUS_V3 parity, live unbuffered chunk telemetry,
# pre-eval atomic checkpointing (`CKPT_EVERY=1000`), and canonical 11-benchmark V15 evaluation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive/MyDrive}"
DRIVE_OUT="${DRIVE_OUT:-${DRIVE_MOUNT}/centipede_soma_3way}"
OMNI_EXTRACT="/content/omni_v3_1b"
OMNI_MARKER="${OMNI_EXTRACT}/.extracted_v3.ok"
HF_CACHE="/content/hf_cache"
STREAM_PRESET="${STREAM_PRESET:-v29_decisions}"

STEPS="${STEPS:-1000}"
HORIZON_STEPS="${HORIZON_STEPS:-3000}"
if [ "${HORIZON_STEPS}" -lt "${STEPS}" ]; then
  HORIZON_STEPS="${STEPS}"
fi
EVAL_EVERY="${EVAL_EVERY:-1000}"
CKPT_EVERY="${CKPT_EVERY:-500}"
CHUNK_STEPS="${CHUNK_STEPS:-8}"
COEV_ARCH="${COEV_ARCH:-v2}"
JUDGE_SIZE="${JUDGE_SIZE:-29}"
KL_WEIGHT="${KL_WEIGHT:-0.35}"
KL_TARGET="${KL_TARGET:-0.020}"
KL_MAX="${KL_MAX:-0.030}"
OUTER_KL_MAX="${OUTER_KL_MAX:-0.040}"
CANARY_STEP="${CANARY_STEP:-256}"

if [ ! -d "${DRIVE_MOUNT}" ]; then
  echo "ERROR: Google Drive is not mounted at ${DRIVE_MOUNT}" >&2
  exit 1
fi

mkdir -p "${DRIVE_OUT}" "${HF_CACHE}"

python3 -u - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("ERROR: No CUDA GPU detected.")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"[gpu] {name} | sm_{cap[0]}{cap[1]} | VRAM={vram_gb:.1f} GB", flush=True)
if cap[0] < 8:
    sys.exit(f"ERROR: {name} (sm_{cap[0]}{cap[1]}) lacks native BFloat16 Tensor Cores. Select L4, G4, or A100.")
PY

pkill -f "[p]ython3.*run_centipede_soma_coev" >/dev/null 2>&1 || true
sleep 1
rm -f /tmp/soma-3090-device0.lock

if ! command -v zstd >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y zstd
fi

python3 -c "import pyarrow, safetensors, accelerate, transformers" >/dev/null 2>&1 || \
  python3 -m pip install -q -U transformers accelerate safetensors pyarrow huggingface-hub

if [ "${STREAM_PRESET}" = "clean_v29_decisions_elite12k" ]; then
  OMNI_EXTRACT="/content/omni_elite_12k_root"
  OMNI_ARCHIVE_NAME="${OMNI_ARCHIVE_NAME:-OMNI_ELITE_12K_20261206.tar.zst}"
  OMNI_EXPECTED_SHA256="${OMNI_EXPECTED_SHA256:-6592b9bc285386d4a5306c28fcc6c8270cc61c76204ea4c3a5842136f47897ba}"
  OMNI_MARKER="${OMNI_EXTRACT}/.extracted_elite12k_${OMNI_EXPECTED_SHA256:0:12}.ok"
  STREAM_CACHE="${STREAM_CACHE:-/content/stream_cache_clean_elite12k_${OMNI_EXPECTED_SHA256:0:12}.json}"
elif [ "${STREAM_PRESET}" = "clean_v29_decisions_elite20k" ]; then
  OMNI_EXTRACT="/content/omni_elite_20k_root"
  OMNI_ARCHIVE_NAME="${OMNI_ARCHIVE_NAME:-OMNI_ELITE_20K_20261206.tar.zst}"
  OMNI_EXPECTED_SHA256="${OMNI_EXPECTED_SHA256:-6c455f9e3dcc174dbc4f98fc3f6119454090bb9426ac8a72d313f896757e501d}"
  OMNI_MARKER="${OMNI_EXTRACT}/.extracted_elite20k_${OMNI_EXPECTED_SHA256:0:12}.ok"
  STREAM_CACHE="${STREAM_CACHE:-/content/stream_cache_clean_elite20k_${OMNI_EXPECTED_SHA256:0:12}.json}"
else
  OMNI_ARCHIVE_NAME="${OMNI_ARCHIVE_NAME:-OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst}"
  OMNI_EXPECTED_SHA256="${OMNI_EXPECTED_SHA256:-}"
  STREAM_CACHE="${STREAM_CACHE:-/content/stream_cache_${STREAM_PRESET}_minicpm5_1b.json}"
fi

if [ ! -f "${OMNI_MARKER}" ] || [ -z "$(find "${OMNI_EXTRACT}" -name 'tokenizer.json' -print -quit 2>/dev/null)" ]; then
  if [ -f "${DRIVE_MOUNT}/${OMNI_ARCHIVE_NAME}" ]; then
    OMNI_ARCHIVE="${DRIVE_MOUNT}/${OMNI_ARCHIVE_NAME}"
  else
    OMNI_ARCHIVE="$(find "${DRIVE_MOUNT}" -name "${OMNI_ARCHIVE_NAME}" -print -quit)"
  fi
  if [ -z "${OMNI_ARCHIVE}" ]; then
    echo "ERROR: ${OMNI_ARCHIVE_NAME} not found in ${DRIVE_MOUNT}" >&2
    exit 1
  fi
  if [ -n "${OMNI_EXPECTED_SHA256}" ]; then
    ACTUAL_SHA="$(sha256sum "${OMNI_ARCHIVE}" | awk '{print $1}')"
    if [ "${ACTUAL_SHA}" != "${OMNI_EXPECTED_SHA256}" ]; then
      echo "ERROR: SHA256 mismatch on ${OMNI_ARCHIVE}: got ${ACTUAL_SHA}, expected ${OMNI_EXPECTED_SHA256}" >&2
      exit 1
    fi
    echo "[setup] Verified SHA256 (${ACTUAL_SHA:0:16}...) of ${OMNI_ARCHIVE}"
  fi
  echo "[setup] Extracting ${OMNI_ARCHIVE} -> ${OMNI_EXTRACT} ..."
  rm -rf "${OMNI_EXTRACT}"
  mkdir -p "${OMNI_EXTRACT}"
  tar --zstd -xf "${OMNI_ARCHIVE}" -C "${OMNI_EXTRACT}"
  touch "${OMNI_MARKER}"
fi

OMNI_TOK_FOUND="$(find "${OMNI_EXTRACT}" -name 'tokenizer.json' -print -quit)"
if [ -z "${OMNI_TOK_FOUND}" ]; then
  echo "ERROR: tokenizer.json missing inside extracted ${OMNI_EXTRACT}" >&2
  exit 1
fi
OMNI_DIR="$(dirname "${OMNI_TOK_FOUND}")"
echo "[setup] Canonical 29-bank OMNI dir: ${OMNI_DIR}"

if [ "${DETERMINISTIC:-0}" = "1" ]; then
  export CUBLAS_WORKSPACE_CONFIG=":4096:8"
fi
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

VARIANT="proto_d_coev_unified"
RUN_ARM="${VARIANT}"
if [ "${COEV_ARCH}" != "v2" ]; then
  RUN_ARM="${VARIANT}_${COEV_ARCH}"
fi
TAG="${RUN_TAG:-${RUN_ARM}_${STEPS}}"
SAVE_DIR="${DRIVE_OUT}/${TAG}"
FINAL_EVAL="${SAVE_DIR}/EVAL_V15_$(printf '%06d' "${STEPS}").json"

if python3 -B "${ROOT}/scripts/summarize_3way.py" --results-dir "${DRIVE_OUT}" --verify-arm "${VARIANT}" "${FINAL_EVAL}" --expected-step "${STEPS}" >/dev/null 2>&1; then
  echo "================================================================"
  echo "[skip] ${TAG} already verified complete at ${FINAL_EVAL}"
  echo "================================================================"
else
  mkdir -p "${SAVE_DIR}"
  VRAM_GB="$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1_000_000_000))')"
  if [ -z "${POP_PAIRS:-}" ]; then
    if [ -f "${SAVE_DIR}/RUN_CONTRACT.json" ]; then
      POP_PAIRS="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("coev_settings",{}).get("pop_pairs", 4))' "${SAVE_DIR}/RUN_CONTRACT.json")"
    elif [[ "${COEV_ARCH}" == v31 || "${COEV_ARCH}" == v32 || "${COEV_ARCH}" == v33 ]] && [ "${VRAM_GB}" -ge 35 ]; then
      POP_PAIRS=12
    elif [ "${VRAM_GB}" -ge 35 ]; then
      POP_PAIRS=8
    else
      POP_PAIRS=4
    fi
  fi
  MEM_ARGS=()
  if [ "${VRAM_GB}" -ge 20 ]; then
    echo "[config] ${VRAM_GB}GB GPU -> --in-memory-master --wave-batch 4 --pop-pairs ${POP_PAIRS}"
    MEM_ARGS=(--in-memory-master --wave-batch 4)
  else
    echo "[config] ${VRAM_GB}GB GPU -> --master-mmap-dir /content/mmap_${TAG} --wave-batch 2 --pop-pairs ${POP_PAIRS}"
    rm -rf "/content/mmap_${TAG}"
    MEM_ARGS=(--master-mmap-dir "/content/mmap_${TAG}" --wave-batch 2)
  fi

  format_coev_progress() {
    python3 -u -c '
from datetime import datetime, timedelta, timezone
import json, sys, time
target = int(sys.argv[1])
eval_ev = int(sys.argv[2])
vram_gb_hint = int(sys.argv[3])
jst = timezone(timedelta(hours=9))
ema_sps = None
eval_sec = 190.0 if vram_gb_hint >= 35 else 430.0
def gear_line(label, means):
    values = ",".join(format(means[k], ".2f") for k in ("anchor", "attn_in", "mlp_in"))
    return f"{label}({values})"

for line in sys.stdin:
    try:
        r = json.loads(line)
    except Exception:
        sys.stdout.write(line)
        sys.stdout.flush()
        continue
    ev = r.get("event")
    if ev in ("start", "resume"):
        st0 = int(r.get("step", 0))
        gp = r.get("ganglion_parameters", 440)
        print(f"  [{ev}] step={st0}/{target} | ganglion={gp}p | Running...", flush=True)
        continue
    if ev == "step":
        continue
    if ev == "chunk":
        c = r["chunk"]
        s = r["step"]
        sps = float(r["seconds_per_step"])
        ema_sps = sps if ema_sps is None else (0.85 * ema_sps + 0.15 * sps)
        gb = r.get("peak_reserved_bytes", 0) / 1e9
        jg = r["judge_gain_committed"]
        bkl = r["post_commit_kl"]
        cs0 = r.get("cont_step0_kl", r.get("cont_kl", 0.0))
        ds0 = r.get("dec_step0_kl", r.get("decision_kl", 0.0))
        psc = r.get("proj_scale", 1.0)
        acc = int(r["accepted_new"])
        if "mean_gear_snap" in r:
            gears = " ".join(gear_line(f"g_{c}", r[f"mean_gear_{c}"]) for c in ("exp", "cot", "snap"))
        elif "mean_gear_desc" in r:
            gears = gear_line("g_exp", r["mean_gear_exp"]) + " " + gear_line("g_desc", r["mean_gear_desc"])
        else:
            gears = gear_line("gear", r["mean_gear"])
        if r.get("transient_damped"):
            gears += " damp=1"
        if "w_quiz" in r:
            gears += " w_q=" + format(r["w_quiz"], ".2f")
        offd = float(r.get("wave_offdiag_mean", 0.0))
        offd_s = f" | offd={offd:.2f}" if offd > 0.0 else ""
        rem_evals = max(0, (target // eval_ev) - (s // eval_ev))
        rem_sec = max(0.0, (target - s) * ema_sps + rem_evals * eval_sec)
        eta_str = (datetime.now(jst) + timedelta(seconds=rem_sec)).strftime("%H:%M")
        pct = 100.0 * s / max(1, target)
        print(
            f"  [chunk {c:4d} | {s:5d}/{target} ({pct:5.1f}%) | ETA {eta_str} JST ({rem_sec/60:.0f}m rem)]"
            f" {sps:.1f}s/st | VRAM={gb:.1f}G | j_gain={jg:+.5f} | KL={bkl:.4f}(c0={cs0:.4f},d0={ds0:.4f},proj={psc:.2f})"
            f"{offd_s} | acc={acc} | {gears}",
            flush=True,
        )
    elif ev == "full_eval":
        st_e = r.get("step")
        e7 = float(r.get("external7_avg", 0.0)) * 100.0
        mm = float(r.get("mmlu", 0.0)) * 100.0
        gs = float(r.get("gsm8k", 0.0)) * 100.0
        wp = float(r.get("wt103_ppl", 0.0))
        es = float(r.get("eval_seconds", eval_sec))
        eval_sec = es
        print(
            f"  [V15 EVAL @ step {st_e}] Ext7={e7:.2f}% | MMLU={mm:.2f}% | GSM8K={gs:.2f}% | WT103_PPL={wp:.2f} ({es/60:.1f}m)",
            flush=True,
        )
        if "arc_easy" in r:
            ae = float(r["arc_easy"]) * 100.0
            ac = float(r["arc_challenge"]) * 100.0
            ob = float(r["openbookqa"]) * 100.0
            hs = float(r["hellaswag"]) * 100.0
            wg = float(r["winogrande"]) * 100.0
            bq = float(r["boolq"]) * 100.0
            by = float(r.get("boolq_yes", 0.0))
            lm = float(r["lambada"]) * 100.0
            bl = float(r["blimp"]) * 100.0
            a10 = (e7 * 7.0 + lm + bl + gs) / 10.0
            print(
                f"    └ Avg10={a10:.2f}% | ARC-E={ae:.2f} ARC-C={ac:.2f} OBQA={ob:.2f} Hella={hs:.2f} "
                f"Wino={wg:.2f} BoolQ={bq:.2f}(yes={by:.3f}) LAMB={lm:.2f} BLiMP={bl:.2f}",
                flush=True,
            )
    elif ev == "anchor_ratchet":
        st_r = r.get("step")
        cs_r = float(r.get("cont_step0_kl", 0.0))
        ds_r = float(r.get("dec_step0_kl", 0.0))
        kw_r = float(r.get("kl_weight_after", 0.0))
        print(
            f"  [ratchet @ step {st_r}] decision anchor advanced | cont_s0_kl={cs_r:.4f} | dec_s0_kl={ds_r:.4f} | kl_w->{kw_r:.2f}",
            flush=True,
        )
    elif ev == "canary":
        st = r["step"]
        ok = "PASS" if r["passed"] else "ABORT"
        yr = r["boolq_pred_yes_rate"]
        yd = r.get("boolq_yes_rate_delta")
        wp = r["wt_ppl"]
        bkl = r["base_kl"]
        rsn = r.get("reasons", [])
        yd_s = f"{yd:+.3f}" if yd is not None else "n/a"
        print(
            f"  [CANARY @ step {st}] {ok} | boolq_yes={yr:.3f}(delta={yd_s}) | wt_ppl={wp:.2f} | KL={bkl:.4f} | reasons={rsn}",
            flush=True,
        )
    elif ev == "checkpoint":
        st_c = r.get("step")
        cs_c = r.get("canary_status", "ok")
        print(f"  [ckpt] saved step={st_c} ({cs_c})", flush=True)
    else:
        sys.stdout.write(line)
        sys.stdout.flush()
' "${STEPS}" "${EVAL_EVERY}" "${VRAM_GB}"
  }

  echo "================================================================"
  echo "[$(date -Iseconds)] START ${TAG} -> ${SAVE_DIR}"
  echo "================================================================"

  EXTRA_COEV_ARGS=()
  if [ "${COEV_ARCH}" != "v2" ]; then
    EXTRA_COEV_ARGS+=(--coev-arch "${COEV_ARCH}")
  fi
  if [ -n "${COT_GUARD_WEIGHT:-}" ]; then
    EXTRA_COEV_ARGS+=(--cot-guard-weight "${COT_GUARD_WEIGHT}")
  fi
  if [ "${DETERMINISTIC:-0}" = "1" ]; then
    EXTRA_COEV_ARGS+=(--deterministic)
  fi
  if [ "${STRICT_REROLLOUT:-0}" = "1" ]; then
    EXTRA_COEV_ARGS+=(--strict-rerollout)
  fi
  if [ "${ALLOW_STREAM_UPGRADE:-0}" = "1" ]; then
    EXTRA_COEV_ARGS+=(--allow-stream-upgrade)
  fi

  set +e
  python3 -B -u "${ROOT}/scripts/run_centipede_soma_coev.py" \
    --variant "${VARIANT}" \
    --model "openbmb/MiniCPM5-1B-Base" \
    --revision "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987" \
    --omni-dir "${OMNI_DIR}" \
    --stream-preset "${STREAM_PRESET}" \
    --stream-cache "${STREAM_CACHE}" \
    --hf-cache-dir "${HF_CACHE}" \
    --save-dir "${SAVE_DIR}" \
    "${MEM_ARGS[@]}" \
    "${EXTRA_COEV_ARGS[@]}" \
    --steps "${STEPS}" \
    --horizon-steps "${HORIZON_STEPS}" \
    --chunk-steps "${CHUNK_STEPS}" \
    --pop-pairs "${POP_PAIRS}" \
    --judge-size "${JUDGE_SIZE}" \
    --kl-weight "${KL_WEIGHT}" \
    --kl-target "${KL_TARGET}" \
    --kl-max "${KL_MAX}" \
    --outer-kl-max "${OUTER_KL_MAX}" \
    --canary-step "${CANARY_STEP}" \
    --eval-every "${EVAL_EVERY}" \
    --ckpt-every "${CKPT_EVERY}" \
    --no-cooldown \
    --skip-step0-eval \
    --allow-any-cuda \
    --allow-host-migration \
    --auto-resume 2>&1 | tee -a "${DRIVE_OUT}/coev_run.log" | format_coev_progress
  RUN_EXIT=${PIPESTATUS[0]}
  set -e

  rm -rf "/content/mmap_${TAG}"
  if [ "${RUN_EXIT}" -eq 42 ]; then
    echo "================================================================"
    echo "[CANARY ABORT] Stopped early at step ${CANARY_STEP} to protect GPU compute units!"
    echo "See ${SAVE_DIR}/CANARY_$(printf '%06d' "${CANARY_STEP}").json for exact diagnostics."
    echo "================================================================"
    exit 42
  elif [ "${RUN_EXIT}" -ne 0 ]; then
    exit "${RUN_EXIT}"
  fi
fi

python3 -B "${ROOT}/scripts/summarize_3way.py" --results-dir "${DRIVE_OUT}"
echo "[$(date -Iseconds)] UNIFIED CENTIPEDE-SOMA COEV FINISHED CLEANLY!"
