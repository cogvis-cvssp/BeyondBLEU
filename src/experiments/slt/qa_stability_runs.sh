#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# qa_stability_runs.sh: REPEATED end-to-end QA runs, the input of Tab. stability
# (qa_stability_report.py) and Tab. cost (qa_cost_report.py).
#
# A repeat differs for TWO reasons:
#   1. DELIBERATE SAMPLING (dominant). The second per-unit question-generation pass
#      is sampled at temperature 0.9 (unit_pipeline.py) as a recall device, and no seed
#      is sent to vLLM, so that pass almost never returns identical text across runs.
#   2. BATCHING (secondary). Everything else decodes greedily, but vLLM's continuous
#      batching varies batch composition -> floating-point reduction order -> an
#      occasional flipped token.
# Together they mean only about three quarters of admitted questions recur between two
# runs. This
# driver quantifies what that does to the reported score by re-running the WHOLE
# pipeline (fresh bank + fresh answers, fresh cache) N times and letting
# qa_stability_report.py take the SD across runs.
#
# Scope per repeat: the BASELINE condition only (that is what the table reports),
# all 6 models with predictions, both datasets, no mismatch-floor pass. Everything
# else (LLM, prompts, seed, concurrency, n-questions) is held at the values
# used for the published run, since concurrency itself is part of the batching
# story and must not vary.
#
# BLEU-4 is recomputed each run from the same predictions, scored on the
# question-bearing samples, so it moves only when coverage shifts: repeats admitting
# the same reference set give bit-identical BLEU, which confirms the repeats really are
# the same experiment.
#
# USAGE (~13 h; starts and stops its own vLLM server unless one is up):
#   nohup bash src/experiments/slt/qa_stability_runs.sh > results/main/qa_stability/driver.log 2>&1 &
#
# It is RESUMABLE: a repeat that already finished is skipped (a `.done` marker per
# run dir), so re-running the same command after a crash/kill continues the sweep.
#
# ENV OVERRIDES:
#   REPEATS=10        number of repeats
#   DATASETS="phoenix csl"
#   MODELS=""         model subset (default: all with baseline predictions)
#   MAX_HOURS=11      stop STARTING new repeats after this much wall-clock
#   CONCURRENCY=48    must match the published run
#   EFFORT=low        LLM reasoning-effort flag (as recorded in the published meta)
#   OUT_ROOT=results/main/qa_stability
#   SERVE=auto        auto = start vLLM if BEYONDBLEU_VLLM_URL is dead, and stop it at the end
#                     never = fail fast if no server is up
#   PRUNE_CACHE=0     1 = delete each run's cache.jsonl after it finishes (saves disk)
#   LIMIT=0           cap the bank to N references, for a smoke test, NOT for the report:
#                     LIMIT=40 REPEATS=2 DATASETS=phoenix bash ...qa_stability_runs.sh
#   GPU_WAIT=3600     seconds to wait for the GPU to free up before starting vLLM (the
#                     32B AWQ LLM needs ~29 GiB, so any other job on the card blocks
#                     it). 0 = fail fast instead of queueing.
# -----------------------------------------------------------------------------
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
. "$REPO/scripts/site_env.sh"
PY="${PY:-python}"
EXP="$REPO/src/experiments/slt/ablation_qa_vs_bleu.py"

REPEATS="${REPEATS:-10}"
DATASETS="${DATASETS:-phoenix csl}"
MODELS="${MODELS:-}"
MAX_HOURS="${MAX_HOURS:-11}"
CONCURRENCY="${CONCURRENCY:-48}"
EFFORT="${EFFORT:-low}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/main/qa_stability}"
SERVE="${SERVE:-auto}"
PRUNE_CACHE="${PRUNE_CACHE:-0}"
LIMIT="${LIMIT:-0}"
URL="${BEYONDBLEU_VLLM_URL:-http://localhost:8000}"
SERVER_WAIT="${SERVER_WAIT:-1200}"          # seconds to wait for vLLM to load the weights
GPU_WAIT="${GPU_WAIT:-3600}"                # seconds to wait for a free GPU before giving up
SERVE_SCRIPT="${SERVE_SCRIPT:-$REPO/src/server/serve_qwen.sh}"

LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

server_up() { curl -s -m 5 "$URL/v1/models" 2>/dev/null | grep -q '"id"'; }

# vLLM refuses to start when another job holds the card (it wants
# --gpu-memory-utilization x total FREE at startup), so check before launching and,
# by default, queue behind whatever is running rather than failing.
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1; }

wait_for_gpu() {
  local util need free waited=0
  util="$(grep -oP -- '--gpu-memory-utilization\s+\K[0-9.]+' "$SERVE_SCRIPT" | head -1)"
  util="${util:-0.92}"
  need="$(awk -v t="$(gpu_total_mib)" -v u="$util" 'BEGIN{printf "%d", t*u}')"
  while :; do
    free="$(gpu_free_mib)"
    [ -z "$free" ] && { log "nvidia-smi unavailable, skipping the free-VRAM preflight"; return 0; }
    [ "$free" -ge "$need" ] && { log "GPU preflight ok: ${free} MiB free >= ${need} MiB needed"; return 0; }
    if [ "$waited" -ge "$GPU_WAIT" ]; then
      log "FATAL: only ${free} MiB free on the GPU, vLLM needs ${need} MiB (util $util). Holders:"
      nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv 2>&1 | while read -r l; do log "  $l"; done
      log "       free the card, lower --gpu-memory-utilization, or raise GPU_WAIT."
      return 1
    fi
    [ "$waited" = 0 ] && log "waiting for the GPU: ${free} MiB free, need ${need} MiB (up to ${GPU_WAIT}s)"
    sleep 30
    waited=$((waited + 30))
  done
}

SERVER_PGID=""
stop_server() {
  if [ -n "$SERVER_PGID" ]; then
    log "stopping vLLM (pgid $SERVER_PGID)"
    kill -TERM -- "-$SERVER_PGID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 -- "-$SERVER_PGID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SERVER_PGID" 2>/dev/null
    SERVER_PGID=""
  fi
}
trap 'stop_server' EXIT INT TERM

# ---- LLM server -------------------------------------------------------------
if server_up; then
  log "vLLM already serving at $URL: $(curl -s -m 5 "$URL/v1/models" | head -c 200)"
elif [ "$SERVE" = "auto" ]; then
  wait_for_gpu || exit 1
  log "no server at $URL, starting $SERVE_SCRIPT"
  setsid bash "$SERVE_SCRIPT" > "$LOG_DIR/vllm_server.log" 2>&1 &
  SERVER_PGID=$!
  for _ in $(seq 1 $((SERVER_WAIT / 5))); do
    server_up && break
    # a dead launcher means the engine failed (OOM, bad env): don't sit out the full wait
    if ! kill -0 -- "-$SERVER_PGID" 2>/dev/null; then
      log "FATAL: the vLLM process exited during startup; tail of $LOG_DIR/vllm_server.log:"
      grep -E "Error|error|Exception|FATAL" "$LOG_DIR/vllm_server.log" | tail -5 | while read -r l; do log "  $l"; done
      SERVER_PGID=""
      exit 1
    fi
    sleep 5
  done
  if ! server_up; then
    log "FATAL: vLLM did not come up within ${SERVER_WAIT}s; see $LOG_DIR/vllm_server.log"
    exit 1
  fi
  log "vLLM ready"
else
  log "FATAL: no served model at $URL and SERVE=never"
  exit 1
fi

# ---- repeat loop ------------------------------------------------------------
START=$SECONDS
log "sweep: REPEATS=$REPEATS DATASETS='$DATASETS' MODELS='${MODELS:-all}' concurrency=$CONCURRENCY effort='$EFFORT' limit=$LIMIT"
log "out root: $OUT_ROOT"

for r in $(seq 1 "$REPEATS"); do
  rr=$(printf "run%02d" "$r")
  elapsed_h=$(( (SECONDS - START) / 3600 ))
  if [ "$elapsed_h" -ge "$MAX_HOURS" ]; then
    log "time budget reached (${elapsed_h}h >= ${MAX_HOURS}h), stopping before $rr"
    break
  fi
  for ds in $DATASETS; do
    rd="$OUT_ROOT/$rr/$ds"
    if [ -f "$rd/.done" ]; then
      log "$rr/$ds: already done, skipped"
      continue
    fi
    mkdir -p "$rd"
    t0=$SECONDS
    log "$rr/$ds: starting"
    # shellcheck disable=SC2086  # MODELS is an intentional word-split list
    "$PY" "$EXP" \
      --dataset "$ds" \
      --conditions baseline \
      --no-floor \
      --effort "$EFFORT" \
      --concurrency "$CONCURRENCY" \
      --backend-url "$URL" \
      --limit "$LIMIT" \
      --out-dir "$rd" \
      --fresh \
      ${MODELS:+--models $MODELS} \
      > "$LOG_DIR/${rr}_${ds}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      touch "$rd/.done"
      [ "$PRUNE_CACHE" = "1" ] && rm -f "$rd"/*/cache.jsonl
      log "$rr/$ds: done in $((SECONDS - t0))s"
    else
      log "$rr/$ds: FAILED (rc=$rc) after $((SECONDS - t0))s; see $LOG_DIR/${rr}_${ds}.log"
      # a dead server poisons every later repeat; bail out rather than fail them all
      if ! server_up; then
        log "FATAL: LLM server is gone, aborting sweep"
        exit 1
      fi
    fi
  done
done

# ---- aggregate --------------------------------------------------------------
log "aggregating"
"$PY" "$REPO/src/experiments/slt/qa_stability_report.py" --root "$OUT_ROOT" \
  > "$LOG_DIR/report.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  cat "$OUT_ROOT/stability_table.txt"
else
  log "aggregation failed (rc=$rc); see $LOG_DIR/report.log"
fi
log "total wall-clock: $(( (SECONDS - START) / 60 )) min"
