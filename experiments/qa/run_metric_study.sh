#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# run_metric_study.sh: the WMT metric study behind Fig. wmt, in one command.
#
# Runs its stages in sequence. They must be sequential, not parallel: stages 1 and 2
# share one append-only cache.jsonl, and two processes appending to it concurrently
# risk interleaved writes.
#
#   F  fetch (FETCH=1)    download missing 2011-2019 system outputs   (~830 MB)
#   1  agreement history  BLEU-4 vs QA agreement, 2011-2024            (the long one)
#   2  decomposition      per-segment QA on the MQM-rated 2020-2024 sets (mostly cache hits)
#   3  final tables       regenerate both reports from stored rows (no LLM)
#
# Every stage resumes: rerunning after an interruption picks up where it stopped,
# completed test sets are skipped and every cached LLM call is reused.
#
# SEGMENTS and MAX_SYSTEMS are shared by stages 1 and 2 on purpose: both experiments
# score identical references and system sets on the MQM-era data, so stage 2 reuses
# stage 1's question banks from the cache. Changing one without the other doubles the
# cost. Set FRESH=1 whenever SEGMENTS or MAX_SYSTEMS changes.
#
# USAGE
#   FRESH=1 SEGMENTS=250 MAX_SYSTEMS=0 bash experiments/qa/run_metric_study.sh   # the paper's setting, ~10 h on one GPU
#   FETCH=1 SEGMENTS=250 MAX_SYSTEMS=0 bash experiments/qa/run_metric_study.sh   # also fetch missing system outputs
#
# Adding a language pair needs FETCH=1 but not FRESH=1: resume skips finished test
# sets by name, so only the new pairs are scored.
#
# For a long run use tmux:
#   tmux new -s metric 'bash experiments/qa/run_metric_study.sh 2>&1 | tee study.log'
# -----------------------------------------------------------------------------
set -uo pipefail

SEGMENTS="${SEGMENTS:-50}"
MAX_SYSTEMS="${MAX_SYSTEMS:-12}"
CONCURRENCY="${CONCURRENCY:-48}"
# Set FRESH=1 when changing SEGMENTS / MAX_SYSTEMS: resume matches on test-set
# name, so without it the already-finalized sets would be skipped and the OLD
# numbers reported. The LLM cache is always kept either way.
FRESH_FLAG=""
if [ "${FRESH:-0}" = "1" ]; then FRESH_FLAG="--fresh"; fi
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/site_env.sh"
VLLM_URL="${VLLM_URL:-${BEYONDBLEU_VLLM_URL:-http://localhost:8000}}"
# FETCH=1 downloads any missing archive-era system outputs first (idempotent; it
# skips (testset,pair) groups already on disk). Needed the first time a new language
# pair is added, since only requested pairs were harvested from the tarballs.
DO_FETCH="${FETCH:-0}"

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1     # the repository root
PY="${PYTHON:-python3}"
E=src/experiments/qa

hr() { printf '=%.0s' {1..78}; echo; }
say() { hr; echo "  $*"; hr; }

# --- preflight: the LLM server must be up --------------------------------------
MODEL=$("$PY" - <<PY
import json, urllib.request, sys
try:
    with urllib.request.urlopen("${VLLM_URL}/v1/models", timeout=5) as r:
        print(json.load(r)["data"][0]["id"])
except Exception:
    sys.exit(1)
PY
)
if [ -z "${MODEL:-}" ]; then
    echo "ERROR: no vLLM server answering at ${VLLM_URL}."
    echo "Start it first (src/server/serve_qwen.sh), then re-run."
    exit 1
fi
HIST_DIR="results/main/metric_agreement_history/${MODEL}"
say "LLM: ${MODEL}   segments/set: ${SEGMENTS}   max systems: ${MAX_SYSTEMS}"

# --- do not race an already-running history run over the shared cache --------
if pgrep -f "metric_agreement_history.py" >/dev/null 2>&1; then
    echo "A metric_agreement_history process is already running. Waiting for it to finish before"
    echo "continuing, so the two do not append to the same cache concurrently."
    echo "(Ctrl-C here is safe; nothing is lost.)"
    while pgrep -f "metric_agreement_history.py" >/dev/null 2>&1; do sleep 30; done
    echo "Previous run finished."
fi

if [ "$DO_FETCH" = "1" ]; then
    say "STAGE F: fetch archive-era system outputs (2011-2019)"
    "$PY" src/data/fetch/fetch_wmt_system_outputs.py \
        || { echo "FETCH FAILED"; exit 1; }
fi

say "STAGE 1/3: agreement history, BLEU-4 vs QA, 2011-2024 (resumes; the long stage)"
"$PY" "$E/metric_agreement_history.py" \
    --segments-per-set "$SEGMENTS" \
    --max-systems "$MAX_SYSTEMS" \
    --concurrency "$CONCURRENCY" $FRESH_FLAG || { echo "STAGE 1 FAILED (re-run to resume)"; exit 1; }

say "STAGE 2/3: error decomposition, 2020-2024 (shares stage 1's cache)"
"$PY" "$E/mqm_error_decomposition.py" \
    --segments-per-set "$SEGMENTS" \
    --max-systems "$MAX_SYSTEMS" \
    --concurrency "$CONCURRENCY" \
    --share-cache "$HIST_DIR" $FRESH_FLAG || { echo "STAGE 2 FAILED (re-run to resume)"; exit 1; }

say "STAGE 3/3: regenerate final tables (no LLM)"
"$PY" "$E/metric_agreement_history.py" --report-only \
    --segments-per-set "$SEGMENTS" --max-systems "$MAX_SYSTEMS" >/dev/null
"$PY" "$E/mqm_error_decomposition.py" --report-only >/dev/null

say "DONE"
cat <<EOF
  ${HIST_DIR}/tables.txt                                  BLEU-vs-QA agreement, 2011-2024
  results/main/mqm_error_decomposition/${MODEL}/tables.txt       per-segment QA, 2020-2024
  Fig. wmt: python src/experiments/qa/human_concordance.py --model ${MODEL}
EOF
