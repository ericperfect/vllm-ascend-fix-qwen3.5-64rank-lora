#!/usr/bin/env bash
set -euo pipefail

ORIGIN_IMAGE="${ORIGIN_IMAGE:-quay.io/ascend/vllm-ascend:v0.21.0rc1-openeuler}"
BASE_IMAGE="${BASE_IMAGE:-vllm-ascend:qwen35-rank64-lora-kernel-gdn-fullgraph-v2}"
FINAL_IMAGE="${FINAL_IMAGE:-vllm-ascend:qwen35-rank64-lora-grouped-metadata}"

docker build \
  --build-arg ORIGIN_IMAGE="${ORIGIN_IMAGE}" \
  -f base_image/Dockerfile.rank64_qwen35_base \
  -t "${BASE_IMAGE}" \
  base_image

docker build \
  --build-arg BASE_IMAGE="${BASE_IMAGE}" \
  -f multilora_image/Dockerfile.grouped_metadata \
  -t "${FINAL_IMAGE}" \
  multilora_image
