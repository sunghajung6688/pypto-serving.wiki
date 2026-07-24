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

128 512 16 vllm-ascend
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  15.12
Total input tokens:                      2048
Total generated tokens:                  8192
Request throughput (req/s):              1.06
Output token throughput (tok/s):         541.80
Peak output token throughput (tok/s):    560.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          677.25
---------------Time to First Token----------------
Mean TTFT (ms):                          246.65
Median TTFT (ms):                        246.32
P99 TTFT (ms):                           306.88
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          29.06
Median TPOT (ms):                        29.06
P99 TPOT (ms):                           29.30
---------------Inter-token Latency----------------
Mean ITL (ms):                           29.06
Median ITL (ms):                         28.90
P99 ITL (ms):                            29.97
==================================================

pypto
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  15.86
Total input tokens:                      2048
Total generated tokens:                  7910
Request throughput (req/s):              1.01
Output token throughput (tok/s):         498.66
Peak output token throughput (tok/s):    544.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          627.77
---------------Time to First Token----------------
Mean TTFT (ms):                          576.77
Median TTFT (ms):                        576.80
P99 TTFT (ms):                           579.06
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          29.88
Median TPOT (ms):                        29.91
P99 TPOT (ms):                           29.91
---------------Inter-token Latency----------------
Mean ITL (ms):                           29.89
Median ITL (ms):                         29.80
P99 ITL (ms):                            30.79
==================================================

============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  30.73
Total input tokens:                      2048
Total generated tokens:                  16384
Request throughput (req/s):              0.52
Output token throughput (tok/s):         533.10
Peak output token throughput (tok/s):    560.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          599.73
---------------Time to First Token----------------
Mean TTFT (ms):                          246.92
Median TTFT (ms):                        250.76
P99 TTFT (ms):                           307.75
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          29.78
Median TPOT (ms):                        29.78
P99 TPOT (ms):                           29.90
---------------Inter-token Latency----------------
Mean ITL (ms):                           29.78
Median ITL (ms):                         29.71
P99 ITL (ms):                            31.41
==================================================
