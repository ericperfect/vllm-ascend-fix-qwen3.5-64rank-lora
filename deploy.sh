#!/usr/bin/env bash
set -euo pipefail

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-5}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_ASCEND_LORA_MATMUL_FASTPATH="${VLLM_ASCEND_LORA_MATMUL_FASTPATH:-1}"

LORA_MODULES="${LORA_MODULES:-sszt=/output/sszt}"
# shellcheck disable=SC2206
LORA_ARGS=(--lora-modules ${LORA_MODULES})

exec vllm serve /model/Qwen3.5-4B \
  --enable-prefix-caching \
  --served-model-name qwen3.5 \
  --gpu-memory-utilization 0.5 \
  --max-model-len 65536 \
  --max-num-seqs 20 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8117 \
  --enable-lora \
  --max-lora-rank 64 \
  --max-loras 2 \
  "${LORA_ARGS[@]}" \
  --log-config-file /log_config.json
