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

3338 128 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  10.72
Total input tokens:                      53408
Total generated tokens:                  2048
Request throughput (req/s):              1.49
Output token throughput (tok/s):         191.11
Peak output token throughput (tok/s):    432.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          5174.86
---------------Time to First Token----------------
Mean TTFT (ms):                          3403.95
Median TTFT (ms):                        3386.63
P99 TTFT (ms):                           6013.43
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          55.98
Median TPOT (ms):                        56.17
P99 TPOT (ms):                           76.69
---------------Inter-token Latency----------------
Mean ITL (ms):                           55.98
Median ITL (ms):                         37.34
P99 ITL (ms):                            457.99
==================================================

128 128 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  3.93
Total input tokens:                      2048
Total generated tokens:                  2048
Request throughput (req/s):              4.07
Output token throughput (tok/s):         521.58
Peak output token throughput (tok/s):    560.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          1043.17
---------------Time to First Token----------------
Mean TTFT (ms):                          268.78
Median TTFT (ms):                        280.34
P99 TTFT (ms):                           283.53
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          28.76
Median TPOT (ms):                        28.68
P99 TPOT (ms):                           29.79
---------------Inter-token Latency----------------
Mean ITL (ms):                           28.76
Median ITL (ms):                         28.72
P99 ITL (ms):                            29.30
==================================================
