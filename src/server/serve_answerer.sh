#!/usr/bin/env bash
# Serve one of the alternative answerers of Appendix "Answerer Independence" on vLLM,
# under the name the results directories use:
#   bash src/server/serve_answerer.sh gpt-oss-20b    # openai/gpt-oss-20b (answered at reasoning effort low)
#   bash src/server/serve_answerer.sh gemma-4-26b    # cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit (4-bit AWQ)
# Same server settings as serve_qwen.sh. The answering run itself is in
# experiments/appendix/run.sh.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/site_env.sh"
case "${1:-}" in
  gpt-oss-20b)  HF=openai/gpt-oss-20b ;;
  gemma-4-26b)  HF=cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit ;;
  *) echo "usage: $(basename "$0") gpt-oss-20b | gemma-4-26b" >&2; exit 2 ;;
esac
# The port comes from BEYONDBLEU_VLLM_URL so clients and server agree.
URL="${BEYONDBLEU_VLLM_URL:-http://localhost:8000}"
PORT="${URL##*:}"; PORT="${PORT%%/*}"
eval "$(conda shell.bash hook)"
conda activate "${BEYONDBLEU_VLLM_ENV:-vllm}"
# CUDA 13 wheels inside the env (needed on Blackwell GPUs); skipped if absent.
_cu="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null)/nvidia/cu13"
if [ -d "$_cu" ]; then export CUDA_HOME="$_cu"; export PATH="$CUDA_HOME/bin:$PATH"; fi
export VLLM_USE_FLASHINFER_SAMPLER=0
exec vllm serve "$HF" \
  --served-model-name "$1" \
  --port "$PORT" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384
