#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-llm_server_qwen3_5_4b_wyz_multilora_matmul}"
MODEL="${MODEL:-sszt}"
RESULT_ROOT="${RESULT_ROOT:-/logs/bench_20k512_c5n20_grouped_metadata}"
RESULT_SUBDIR="${RESULT_SUBDIR:-test}"
NUM_PROMPTS="${NUM_PROMPTS:-20}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-5}"
INPUT_LEN="${INPUT_LEN:-20000}"
OUTPUT_LEN="${OUTPUT_LEN:-512}"

docker exec \
  -e BENCH_MODEL="${MODEL}" \
  -e RESULT_ROOT="${RESULT_ROOT}" \
  -e RESULT_SUBDIR="${RESULT_SUBDIR}" \
  -e NUM_PROMPTS="${NUM_PROMPTS}" \
  -e MAX_CONCURRENCY="${MAX_CONCURRENCY}" \
  -e INPUT_LEN="${INPUT_LEN}" \
  -e OUTPUT_LEN="${OUTPUT_LEN}" \
  "${CONTAINER_NAME}" bash -lc '
mkdir -p "${RESULT_ROOT}/${RESULT_SUBDIR}"

vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8117 \
  --endpoint /v1/chat/completions \
  --model "${BENCH_MODEL}" \
  --tokenizer /model/Qwen3.5-4B \
  --dataset-name random \
  --random-input-len "${INPUT_LEN}" \
  --random-output-len "${OUTPUT_LEN}" \
  --random-range-ratio 0.0 \
  --num-prompts "${NUM_PROMPTS}" \
  --max-concurrency "${MAX_CONCURRENCY}" \
  --request-rate inf \
  --ignore-eos \
  --no-stream \
  --save-result \
  --save-detailed \
  --result-dir "${RESULT_ROOT}" \
  --result-filename "${RESULT_SUBDIR}/chat_c${MAX_CONCURRENCY}_n${NUM_PROMPTS}_model${BENCH_MODEL}_input${INPUT_LEN}_output${OUTPUT_LEN}_nostream.json"
'
