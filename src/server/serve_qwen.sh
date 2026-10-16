#!/usr/bin/env bash
# Serve the QA metric's LLM on vLLM: Qwen2.5-32B-Instruct-AWQ, served as "qwen2.5-32b",
# with --gpu-memory-utilization 0.92 and --max-model-len 16384. These are the settings
# used for every result in the paper.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/site_env.sh"
# The port comes from BEYONDBLEU_VLLM_URL so clients and server agree.
URL="${BEYONDBLEU_VLLM_URL:-http://localhost:8000}"
PORT="${URL##*:}"; PORT="${PORT%%/*}"
eval "$(conda shell.bash hook)"
conda activate "${BEYONDBLEU_VLLM_ENV:-vllm}"
# CUDA 13 wheels inside the env (needed on Blackwell GPUs); skipped if absent.
_cu="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null)/nvidia/cu13"
if [ -d "$_cu" ]; then export CUDA_HOME="$_cu"; export PATH="$CUDA_HOME/bin:$PATH"; fi
export VLLM_USE_FLASHINFER_SAMPLER=0
# Cap on concurrently running requests (site.env); extra client requests queue.
_seqs=()
[ -n "${BEYONDBLEU_VLLM_MAX_NUM_SEQS:-}" ] && _seqs=(--max-num-seqs "$BEYONDBLEU_VLLM_MAX_NUM_SEQS")
exec vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
  --served-model-name qwen2.5-32b \
  --port "$PORT" \
  --gpu-memory-utilization 0.92 \
  --max-model-len 16384 \
  "${_seqs[@]}"
