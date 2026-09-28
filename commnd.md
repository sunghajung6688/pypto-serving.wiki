task-submit --device auto --run --max-time 0 --timeout 0  "PTO2_OP_EXECUTE_TIMEOUT_US=50000000 PTO2_STREAM_SYNC_TIMEOUT_MS=55000 PTO2_RING_HEAP=2147483648 PTO2_RING_TASK_WINDOW=262144 PTO2_RING_DEP_POOL=262144 \
  pypto-serving \
    --model /data/models/Qwen3-14B \
    --backend npu \
    --platform a2a3 \
    --devices {} --port 8900 --max-num-batched-tokens 4096 --max-model-len 4096 --max-num-seqs 16 --long-prefill-token-threshold 2048 --npu-memory-utilization 0.9 --tq"

cd /data/huangzhuo/pypto/runtime
  pip install --no-build-isolation \
    --config-settings=cmake.define.SIMPLER_PTO_ISA_COMMIT="f5d1883ad855df5838be9e89ca9fe4b225ef8bc2" \
    -e .
PTO2_OP_EXECUTE_TIMEOUT_US=50000000 PTO2_STREAM_SYNC_TIMEOUT_MS=55000 PTO2_RING_HEAP=2147483648 PTO2_RING_TASK_WINDOW=262144 PTO2_RING_DEP_POOL=262144 python -m python.cli.main --model /data/linyifan/models/Qwen3-14B --backend npu --platform a2a3 --device 6,7,14,15 --port 8900 --max-num-batched-tokens 4096 --max-model-len 4096 --max-num-seqs 16 --long-prefill-token-threshold 2048 --npu-memory-utilization 0.9 --data-parallel-size 4


VLLM_LOGGING_LEVEL=DEBUG vllm bench serve   --backend vllm   --base-url http://localhost:8004   --endpoint /v1/completions   --dataset-name random   --model glm47   --tokenizer /workspace/models/GLM-4.7/   --seed 12345   --random-input-len 2048   --random-output-len 2048   --num-prompts 16
RT_VISIBLE_DEVICES=7 vllm serve /home/h00887392/Qwen3-14B/ --served-model-name qwen3 --trust-remote-code --tensor-parallel-size 1 --max-model-len 4096 --max-num-batched-tokens 4096 --port 8113 --block-size 128 --gpu-memory-utilization 0.9 --no-enable-prefix-caching --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/h00887392/vllm_profile", "torch_profiler_with_stack": false}'

GPTQ算法开发:
负责GPTQ算法开发和转测，对齐torch精度，为客户提供4bit权重量化能力，为后续多模态量化和混合比特量化打下基础；

razor-attention算法：
1、调研duo-attention和razor-attention压缩算法，复现论文结果。

DeepSeek 推理一体机：
1、参与打通DeepSeek -671B-A8W8推理流程，负责金箍棒MoE 架构的模型并行策略适配（TP/EP 混合并行），完成模型精度对齐与端到端验证。
2、开发GPTQ针对Moe结构模型量化的代码，构建金箍棒moe结构的int4量化(A16W4,A8W4)，打通deepseek-671b单机910B1的量化和部署能力。

310P Intelligence-Boom 推理一体机：
1、参与打通300iduo DeepSeek一体机，包括A8W8(三机TP4PP6)，A8W4(双机TP8PP2)，负责权重转换，精度分析和性能验证。
2、交付客户 GLM-4.1V-9B-Thinking 推理方案；适配GLM4.1V-A8W8和GLM4.1V稀疏量化推理流程，基于 ModelSlim 框架开发GLM4.1V量化代码，完成精度调优与客户数据集验证。
3、支撑客户 Qwen3-VL-235B 多模态推理部署；开发Native模型PP并行代码，双机TP8PP2打通Qwen3-VL-235B模型推理流程，进行命令参数调优，保证服务稳定性，在客户提供的环境上成功部署。
5、负责 Intelligence-Boom-300iDuo 蓝区镜像构建、功能验证及部署文档编写。

vLLM + MindSpore 推理一体机：
1、310p打通QWQ-32B浮点，A8W8，稀疏量化推理的流程，助力客户从 MindIE 快速迁移至 vLLM-MindSpore 统一推理框架。
2、负责 MultiLoRA 核心特性开发与优化；在 310P 上实现 MultiLoRA 功能，单 LoRA 推理性能达基模型的 85%–95%，与 MindIE 持平；在短句翻译场景下性能领先 MindIE 30%。支持多 LoRA 与基模型混合并发运行，高效满足智能协作业务对灵活微调与高吞吐推理的双重需求。


boom-agents一体机：
1、调研witty-skill-insight工具，探索boom-agents自动化推理流程的评测方案，输出调研文档。
2、打通boom_agents一体机自动部署推理流程，实现Qwen系，GLM系和MiniMax系等模型的自动部署，包含单机和多机场景。
3、打通boom_agents一体机自动评测流程，包括使用vllm bench进行随机输入输出测试、使用ais_bench针对数据集进行性能评测和精度评测，涵盖了对纯语言模型和多模态模型的评测。
pypto:
1、基于 Pypto 打通 TurboQuant(kv_cache Int4)方案，kv_cache可压缩到原来的1/4，初步验证精度通过，成功验证 TurboQuant 在 Pypto /昇腾上迁移的可行性。
2、修复 Pypto-Serving kv_cache静态分配的错误方案，实现根据实际显存来进行分配kv_cache，避免显存oom和浪费问题，并且基于目前方案打通性能测试和精度评测流程，输出测试结果。
