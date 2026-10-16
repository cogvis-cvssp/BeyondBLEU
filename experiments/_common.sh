# _common.sh: argument handling shared by the main and appendix drivers.
#
# MODE=retrieve (default)  rebuild every figure and table from the tracked results.
#                          No GPU, no LLM server, no external data. Seconds to minutes.
# MODE=rerun               recompute from source as well. Needs whatever the stage
#                          declares: [spaCy] POS pipelines, [LLM] the LLM server,
#                          [GPU] the SLT env (PY_SLT) + checkpoints + frames.
#
# Sourced, never executed. Sets MODE, REPO, PY, PY_SLT; defines step/need/skip.
# `set -e` is deliberate: a driver that prints its steps and exits 0 while every
# command inside it fails is worse than no driver at all.
set -euo pipefail

_SELF="${BASH_SOURCE[0]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"   # experiments/{main,appendix}
REPO="$(cd "$HERE/../.." && pwd)"                      # driver dir -> experiments -> repo
cd "$REPO"

MODE=retrieve
for a in "$@"; do
  case "$a" in
    --retrieve) MODE=retrieve ;;
    --rerun)    MODE=rerun ;;
    -h|--help)  sed -n '2,8p' "$_SELF"
                echo; echo "usage: $(basename "${BASH_SOURCE[1]}") [--retrieve | --rerun]"; exit 0 ;;
    *) echo "unknown option: $a (try --help)" >&2; exit 2 ;;
  esac
done
. "$REPO/scripts/site_env.sh"
export PY="${PY:-python}"
export PY_SLT="${PY_SLT:-$PY}"
printf '\n=== %s  [mode: %s] ===\n' "$(basename "$HERE")" "$MODE"

step() { printf '\n--- %s\n' "$*"; }
# need <requirement>: true when this stage should run in the current mode. The
# argument documents what the stage needs; retrieve runs only the stages that read
# tracked results, rerun runs every stage.
need() { [ "$MODE" = rerun ]; }
skip() { printf '    skipped in retrieve mode (%s). Use --rerun.\n' "$*"; }
