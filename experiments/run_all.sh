#!/usr/bin/env bash
# The main paper, then the supplementary material. Passes its arguments straight through:
#   bash experiments/run_all.sh              rebuild everything from tracked results
#   bash experiments/run_all.sh --rerun      recompute from source (GPU + LLM server + spaCy)
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/main/run.sh" "$@"
bash "$HERE/appendix/run.sh" "$@"
printf '\n=== main paper and appendix done ===\n'
