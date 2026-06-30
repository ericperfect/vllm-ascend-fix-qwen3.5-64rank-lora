#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-llm_server_qwen3_5_4b_wyz_multilora}"
IMAGE="${IMAGE:-vllm-ascend:qwen35-rank64-lora-grouped-metadata}"
NPU_ID="${NPU_ID:-5}"
HOST_PORT="${HOST_PORT:-8380}"
LORA_MODULES="${LORA_MODULES:-sszt=/output/sszt}"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d --name "${CONTAINER_NAME}" \
  --shm-size=32g \
  --privileged \
  --device "/dev/davinci${NPU_ID}" \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  -v /home/xuheng/llm_server/model/Qwen3.5-4B:/model/Qwen3.5-4B \
  -v /home/xuheng/llm_server/output:/output \
  -v /home/xuheng/wuyunzhao/deploy.sh:/deploy.sh \
  -v /home/xuheng/llm_server/logs/logs_4b:/logs \
  -v /home/xuheng/llm_server/logs/log_config_35b.json:/log_config.json \
  -e ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}" \
  -e VLLM_ASCEND_LORA_MATMUL_FASTPATH=1 \
  -e LORA_MODULES="${LORA_MODULES}" \
  -p "${HOST_PORT}:8117" \
  --entrypoint bash \
  "${IMAGE}" \
  -lc 'bash /deploy.sh'
