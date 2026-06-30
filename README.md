# Qwen3.5-4B Ascend Runtime LoRA 优化记录

目标：在 vLLM Ascend 0.21 系列镜像上，用运行时 LoRA 方式启动 Qwen3.5-4B，保留多 LoRA runtime 路径，不静态合并 adapter，并让 20k 输入、512 输出、并发 5、总请求 20 的非流式压测热态超过 60 output tok/s。

当前最终镜像：

```bash
vllm-ascend:qwen35-rank64-lora-grouped-metadata
```

本次验证用的构建 tag：

```bash
vllm-ascend:qwen35-rank64-lora-grouped-metadata-fix6
```

验证通过后可直接把该镜像 retag 为最终镜像名：

```bash
docker tag \
  vllm-ascend:qwen35-rank64-lora-grouped-metadata-fix6 \
  vllm-ascend:qwen35-rank64-lora-grouped-metadata
```

整理代码后已重新构建最终镜像，并用默认最终 tag 做过启动和 `测试.sh` 冒烟：

```text
final image id: 8abb9a743f63
container: llm_server_qwen3_5_4b_wyz_multilora_final
port: 8388
models: qwen3.5 / sszt / sfz
测试.sh: HTTP 200, finish_reason=stop, bang_count=0
```

当前最终镜像基于历史修复层：

```bash
vllm-ascend:qwen35-rank64-lora-kernel-gdn-fullgraph-v2
```

容器内 vLLM 版本为 0.21.0，原始问题和修复都围绕这个版本展开。

## 修改流程

### 1. 原始 0.21 vLLM Ascend 镜像

原始 0.21 镜像直接启动 Qwen3.5-4B + rank64 LoRA 时，主要有三类问题：

- Qwen3.5 linear-attention 模块的 LoRA 形态和普通 QKV linear 不一样，`in_proj_a / in_proj_b / in_proj_qkv / in_proj_z / out_proj` 会出现 packed group、共享 A、多个 B slice 的组合。
- Ascend LoRA `sgmv_expand/bgmv_expand` 对形状有硬限制，默认要求 LoRA rank 小于输出 slice；rank64 在部分小 slice 上会触发 shape check。
- 图编译打开时，原 runtime LoRA prefill 路径会走到 torch fallback 里的 `repeat_interleave(lora_indices_tensor, seq_len_tensor)`，容易触发 `ValuePack >= int` 这类编译错误。

### 2. rank64 + Qwen3.5 linear-attention 启动修复

这一阶段形成历史基线镜像：

```bash
vllm-ascend:qwen35-rank64-lora-kernel-gdn-fullgraph-v2
```

修复目标是先让 64k 上下文、rank64 LoRA、Qwen3.5 linear-attention、`FULL_DECODE_ONLY` 图模式可以启动。

关键修复点：

- 放宽 Ascend LoRA expand 的 shape check：允许 `rank == 64` 且 `(rank * slice_size) % 64 == 0` 的 aligned slice 通过。
- 对 rank64 小 slice 场景走 matmul 路径，避免原 kernel 假设 `rank < slice_size`。
- 避开原始 prefill LoRA torch fallback 的图编译不稳定路径。
- 保留 GDN / linear-attention 相关 patch，使 Qwen3.5 的 linear-attention 模块能参与启动和图编译。

相关最终文件：

- `multilora_image/torch_binding.cpp`
- `multilora_image/runtime_lora_multilora_vllm.patch`

### 3. runtime LoRA prefill 快路径

启动问题解决后，主要瓶颈变成 runtime LoRA 的 prefill。decode 峰值本身可以到 130 tok/s 以上，平均速度低主要被 20k 长输入 prefill 拖住。

当前最终层做了这些优化：

- `ColumnParallelLinearWithLoRA` 在 TP=1 时直接走 `punica_wrapper.add_lora_linear`，把 shrink + expand 合并为一个 runtime LoRA linear 调用。
- 为 Qwen3.5 packed LoRA 增加 `_lora_shrink_indices`，同一个 A 覆盖多个 B slice 时只 shrink 一次。
- 为 grouped B slice 增加 `_lora_runtime_b_stacked`，在 Python 侧把同组 B 预打包，C++ 侧按组读取，避免重复小 matmul 和错误切片。
- `PunicaWrapperNPU.update_metadata` 生成 runtime 分组 metadata：
  - 全 batch 单 LoRA：走单 LoRA 快路径。
  - batch 内混合多个 LoRA：按 LoRA slot 排序 token index，分组执行 matmul 后 `index_add_` 回写。
  - 无 LoRA token：直接返回。
- C++ 自定义 op `_C_ascend.lora_linear_matmul` 实现 grouped matmul 快路径。

相关最终文件：

- `multilora_image/runtime_lora_multilora_vllm.patch`
- `multilora_image/punica_npu.py`
- `multilora_image/torch_binding.cpp`

### 4. grouped-metadata correctness 修复

中间有一版 `grouped-metadata` 速度能跑起来，但 `sszt` 在 `测试.sh` 的抽取 prompt 上输出一串 `!`。原因是那版只合入了 mixed LoRA metadata 和 C++ grouped matmul，没有把正确版本里的 `_lora_runtime_b_stacked` 预打包逻辑合回来。

当前最终版已修复：

- `runtime_lora_multilora_vllm.patch` 中恢复 `_rebuild_runtime_lora_b_stacked()`。
- `set_lora()` 和 shared-A 的 variable slice 场景都会重建 runtime B。
- `reset_lora()` 会同步清理 runtime B buffer。
- decode 阶段不再使用 CPU grouped metadata；`FULL_DECODE_ONLY` 图回放下只走单 LoRA sentinel 或 per-token fallback，避免不同 LoRA 并发时复用过期 host metadata 触发 ACL stream 错误。
- metadata 使用 `token_lora_indices` 中的 LoRA slot，而不是 adapter id，避免多 LoRA 请求下 slot/id 混淆。

已验证同一 `测试.sh` prompt，`sszt` 短输出为正常 JSON，`bang_count=0`。

## 当前文件

```text
run_docker.sh
deploy.sh
bench_20k512_c5n20.sh
build_all.sh
base_image/Dockerfile.rank64_qwen35_base
base_image/attention_v1_qwen35_graph.patch
base_image/torch_binding_rank64_expand.patch
multilora_image/Dockerfile.grouped_metadata
multilora_image/runtime_lora_multilora_vllm.patch
multilora_image/punica_npu.py
multilora_image/torch_binding.cpp
```

`multilora_image/Dockerfile.grouped_metadata` 做三件事：

- 从 `qwen35-rank64-lora-kernel-gdn-fullgraph-v2` 开始。
- patch vLLM 的 `lora/layers/column_parallel_linear.py`。
- 覆盖 vLLM Ascend 的 `punica_npu.py` 和 `torch_binding.cpp`，重新编译 `vllm_ascend_C`。

## 构建

从原始 vLLM Ascend 0.21 镜像到最终镜像可以直接通过仓库重建：

```bash
./build_all.sh
```

默认等价于：

```bash
ORIGIN_IMAGE=quay.io/ascend/vllm-ascend:v0.21.0rc1-openeuler
BASE_IMAGE=vllm-ascend:qwen35-rank64-lora-kernel-gdn-fullgraph-v2
FINAL_IMAGE=vllm-ascend:qwen35-rank64-lora-grouped-metadata
```

只重建最终层：

```bash
docker build \
  --build-arg BASE_IMAGE=vllm-ascend:qwen35-rank64-lora-kernel-gdn-fullgraph-v2 \
  -f multilora_image/Dockerfile.grouped_metadata \
  -t vllm-ascend:qwen35-rank64-lora-grouped-metadata \
  multilora_image
```

构建完成后确认：

```bash
docker image ls vllm-ascend:qwen35-rank64-lora-grouped-metadata
```

## 启动

默认使用 NPU 5、宿主端口 8380：

```bash
./run_docker.sh
```

默认容器名：

```bash
llm_server_qwen3_5_4b_wyz_multilora
```

可覆盖：

```bash
NPU_ID=4 HOST_PORT=8378 ./run_docker.sh
```

`deploy.sh` 保留要求的启动参数：

```bash
--enable-prefix-caching
--served-model-name qwen3.5
--gpu-memory-utilization 0.5
--max-model-len 65536
--tensor-parallel-size 1
--enable-auto-tool-choice
--tool-call-parser qwen3_coder
--reasoning-parser qwen3
--trust-remote-code
--host 0.0.0.0
--port 8117
--enable-lora
--max-lora-rank 64
--max-loras 2
--log-config-file /log_config.json
```

当前脚本还包含：

```bash
--max-num-seqs 20
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
--additional-config '{"enable_cpu_binding":true}'
```

默认 LoRA：

```bash
LORA_MODULES="sszt=/output/sszt"
```

多个 LoRA：

```bash
LORA_MODULES="sszt=/output/sszt other=/output/other" ./run_docker.sh
```

## 正确性验证

服务 ready 后：

```bash
curl -s http://127.0.0.1:8380/v1/models
```

`测试.sh` 使用的是 `sszt` 模型和法律抽取 prompt。为了避免无限长输出，调试时建议临时加 `max_tokens` 做短输出正确性检查。

当前最终镜像已验证：

```text
model: sszt
prompt_tokens: 2416
completion_tokens: 123
finish_reason: stop
bang_count: 0
输出内容: 正常 JSON 抽取结果
```

多 LoRA 并发验证：

```text
容器: llm_server_qwen3_5_4b_wyz_multilora_fix6
镜像: vllm-ascend:qwen35-rank64-lora-grouped-metadata-fix6
LoRA: sszt=/output/sszt sfz=/output/sfz
短请求混合并发: sszt/sfz 交替 10 个请求，max_workers=5
结果: 10/10 HTTP 200，无 EngineCore 500，无 ACL stream 错误
```

## 压测

LoRA 模型：

```bash
MODEL=sszt RESULT_SUBDIR=hot_fixed ./bench_20k512_c5n20.sh
```

基模型：

```bash
MODEL=qwen3.5 RESULT_SUBDIR=base ./bench_20k512_c5n20.sh
```

压测参数：

```text
backend: openai-chat
endpoint: /v1/chat/completions
dataset: random
input_len: 20000
output_len: 512
num_prompts: 20
max_concurrency: 5
request_rate: inf
stream: false
ignore_eos: true
```

最新验证记录，NPU2，`fix6`，同参数：

| 模型 | 轮次 | 成功请求 | Output tok/s | Peak output tok/s | Mean TTFT |
| --- | --- | ---: | ---: | ---: | ---: |
| sszt LoRA | `测试.sh` 业务 prompt | 1/1 | - | - | - |
| sszt LoRA | r1 warmup | 20/20 | 49.55 | 115.00 | 12597 ms |
| sszt LoRA | r2 hot | 20/20 | 60.25 | 115.00 | 7532 ms |
| sszt LoRA | r3 hot | 20/20 | 61.10 | 115.00 | 7201 ms |

历史热态记录，NPU5，同参数：

| 模型 | 成功请求 | Output tok/s | Peak output tok/s | Mean TTFT |
| --- | ---: | ---: | ---: | ---: |
| sszt LoRA，第二轮热态 | 20/20 | 62.42 | 135.00 | 8598 ms |
| qwen3.5 基模型 | 20/20 | 67.41 | 150.00 | 7221 ms |

## 注意事项

- 当前优化不静态合并 `sszt`，也不把某个 adapter 写死进 base 权重。
- 多 LoRA batch 内混合请求会走 grouped metadata 路径；没有第二个 adapter 时只能验证单 LoRA 和代码路径，不能证明业务上所有 adapter 的语义效果。
- `VLLM_ASCEND_LORA_MATMUL_FASTPATH=1` 用于开启当前 runtime matmul 快路径。
- `FULL_DECODE_ONLY` 只捕获 decode，prefill 仍依赖编译后的普通图和 runtime LoRA matmul 快路径。
- 20k 输入压测平均值受 prefill 影响明显，服务日志里 decode 峰值通常高于最终平均 output tok/s。
