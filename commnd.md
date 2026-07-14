task-submit --device auto --run --max-time 0 --timeout 0  "PTO2_OP_EXECUTE_TIMEOUT_US=50000000 PTO2_STREAM_SYNC_TIMEOUT_MS=55000 PTO2_RING_HEAP=2147483648 PTO2_RING_TASK_WINDOW=262144 PTO2_RING_DEP_POOL=262144 \
  python -m python.cli.main \
    --model /data/linyifan/models/Qwen3-14B \
    --backend npu \
    --platform a2a3 \
    --device {} --port 8900 --max-num-batched-tokens 1024 --max-model-len 4096 --max-num-seqs 16 --long-prefill-token-threshold 1024 --npu-memory-utilization 0.9"

cd /data/huangzhuo/pypto/runtime
  pip install --no-build-isolation \
    --config-settings=cmake.define.SIMPLER_PTO_ISA_COMMIT="f5d1883ad855df5838be9e89ca9fe4b225ef8bc2" \
    -e .
PTO2_OP_EXECUTE_TIMEOUT_US=50000000 PTO2_STREAM_SYNC_TIMEOUT_MS=55000 PTO2_RING_HEAP=2147483648 PTO2_RING_TASK_WINDOW=262144 PTO2_RING_DEP_POOL=262144 python -m python.cli.main --model /data/linyifan/models/Qwen3-14B --backend npu --platform a2a3 --device 6,7,14,15 --port 8900 --max-num-batched-tokens 4096 --max-model-len 4096 --max-num-seqs 16 --long-prefill-token-threshold 2048 --npu-memory-utilization 0.9 --data-parallel-size 4


VLLM_LOGGING_LEVEL=DEBUG vllm bench serve   --backend vllm   --base-url http://localhost:8004   --endpoint /v1/completions   --dataset-name random   --model glm47   --tokenizer /workspace/models/GLM-4.7/   --seed 12345   --random-input-len 2048   --random-output-len 2048   --num-prompts 16

256 256 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  9.20
Total input tokens:                      256
Total generated tokens:                  256
Request throughput (req/s):              0.11
Output token throughput (tok/s):         27.84
Peak output token throughput (tok/s):    29.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          55.68
---------------Time to First Token----------------
Mean TTFT (ms):                          234.74
Median TTFT (ms):                        234.74
P99 TTFT (ms):                           234.74
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          35.14
Median TPOT (ms):                        35.14
P99 TPOT (ms):                           35.14
---------------Inter-token Latency----------------
Mean ITL (ms):                           35.14
Median ITL (ms):                         35.25
P99 ITL (ms):                            36.17
==================================================

256 256 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  9.74
Total input tokens:                      1024
Total generated tokens:                  1024
Request throughput (req/s):              0.41
Output token throughput (tok/s):         105.13
Peak output token throughput (tok/s):    116.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          210.25
---------------Time to First Token----------------
Mean TTFT (ms):                          516.75
Median TTFT (ms):                        516.50
P99 TTFT (ms):                           694.31
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          36.10
Median TPOT (ms):                        36.10
P99 TPOT (ms):                           36.72
---------------Inter-token Latency----------------
Mean ITL (ms):                           36.10
Median ITL (ms):                         35.49
P99 ITL (ms):                            38.15
==================================================

256 256 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  15.43
Total input tokens:                      4096
Total generated tokens:                  3455
Request throughput (req/s):              1.04
Output token throughput (tok/s):         223.93
Peak output token throughput (tok/s):    320.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          489.40
---------------Time to First Token----------------
Mean TTFT (ms):                          2001.87
Median TTFT (ms):                        1838.18
P99 TTFT (ms):                           2494.20
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          62.24
Median TPOT (ms):                        53.15
P99 TPOT (ms):                           105.98
---------------Inter-token Latency----------------
Mean ITL (ms):                           52.63
Median ITL (ms):                         50.58
P99 ITL (ms):                            55.92
==================================================

256 256 32

============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  31.30
Total input tokens:                      8192
Total generated tokens:                  7417
Request throughput (req/s):              1.02
Output token throughput (tok/s):         236.97
Peak output token throughput (tok/s):    320.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          498.70
---------------Time to First Token----------------
Mean TTFT (ms):                          10199.96
Median TTFT (ms):                        8189.98
P99 TTFT (ms):                           18125.01
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          61.08
Median TPOT (ms):                        52.00
P99 TPOT (ms):                           104.40
---------------Inter-token Latency----------------
Mean ITL (ms):                           52.08
Median ITL (ms):                         51.50
P99 ITL (ms):                            55.10
==================================================

1024 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  20.64
Total input tokens:                      1024
Total generated tokens:                  512
Request throughput (req/s):              0.05
Output token throughput (tok/s):         24.81
Peak output token throughput (tok/s):    27.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          74.43
---------------Time to First Token----------------
Mean TTFT (ms):                          791.92
Median TTFT (ms):                        791.92
P99 TTFT (ms):                           791.92
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          38.83
Median TPOT (ms):                        38.83
P99 TPOT (ms):                           38.83
---------------Inter-token Latency----------------
Mean ITL (ms):                           38.83
Median ITL (ms):                         38.82
P99 ITL (ms):                            41.69
==================================================


1024 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  23.44
Total input tokens:                      4096
Total generated tokens:                  2048
Request throughput (req/s):              0.17
Output token throughput (tok/s):         87.35
Peak output token throughput (tok/s):    104.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          262.06
---------------Time to First Token----------------
Mean TTFT (ms):                          3234.53
Median TTFT (ms):                        3234.70
P99 TTFT (ms):                           3235.04
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          39.55
Median TPOT (ms):                        39.55
P99 TPOT (ms):                           39.55
---------------Inter-token Latency----------------
Mean ITL (ms):                           39.55
Median ITL (ms):                         39.66
P99 ITL (ms):                            41.95
==================================================

1024 512 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  41.96
Total input tokens:                      16384
Total generated tokens:                  4167
Request throughput (req/s):              0.38
Output token throughput (tok/s):         99.32
Peak output token throughput (tok/s):    304.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          489.81
---------------Time to First Token----------------
Mean TTFT (ms):                          8610.40
Median TTFT (ms):                        9855.93
P99 TTFT (ms):                           13232.57
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          314.82
Median TPOT (ms):                        310.57
P99 TPOT (ms):                           592.82
---------------Inter-token Latency----------------
Mean ITL (ms):                           65.19
Median ITL (ms):                         55.61
P99 ITL (ms):                            85.51
==================================================

1024 512 32
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  82.79
Total input tokens:                      32768
Total generated tokens:                  13631
Request throughput (req/s):              0.39
Output token throughput (tok/s):         164.64
Peak output token throughput (tok/s):    304.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          560.43
---------------Time to First Token----------------
Mean TTFT (ms):                          28068.70
Median TTFT (ms):                        22826.26
P99 TTFT (ms):                           54155.92
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          100.23
Median TPOT (ms):                        75.94
P99 TPOT (ms):                           429.70
---------------Inter-token Latency----------------
Mean ITL (ms):                           70.82
Median ITL (ms):                         55.65
P99 ITL (ms):                            61.84
==================================================

2048 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  23.94
Total input tokens:                      2048
Total generated tokens:                  512
Request throughput (req/s):              0.04
Output token throughput (tok/s):         21.39
Peak output token throughput (tok/s):    24.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          106.96
---------------Time to First Token----------------
Mean TTFT (ms):                          2070.35
Median TTFT (ms):                        2070.35
P99 TTFT (ms):                           2070.35
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          42.79
Median TPOT (ms):                        42.79
P99 TPOT (ms):                           42.79
---------------Inter-token Latency----------------
Mean ITL (ms):                           42.79
Median ITL (ms):                         42.98
P99 ITL (ms):                            44.03
==================================================

2048 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  30.67
Total input tokens:                      8192
Total generated tokens:                  258
Request throughput (req/s):              0.13
Output token throughput (tok/s):         8.41
Peak output token throughput (tok/s):    96.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          275.55
---------------Time to First Token----------------
Mean TTFT (ms):                          6301.63
Median TTFT (ms):                        7346.71
P99 TTFT (ms):                           8426.32
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          383.21
Median TPOT (ms):                        363.82
P99 TPOT (ms):                           449.87
---------------Inter-token Latency----------------
Mean ITL (ms):                           47.61
Median ITL (ms):                         43.62
P99 ITL (ms):                            45.47
==================================================

2048 512 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  64.62
Total input tokens:                      32768
Total generated tokens:                  5700
Request throughput (req/s):              0.25
Output token throughput (tok/s):         88.21
Peak output token throughput (tok/s):    270.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          595.28
---------------Time to First Token----------------
Mean TTFT (ms):                          20680.71
Median TTFT (ms):                        21194.06
P99 TTFT (ms):                           34073.83
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          234.95
Median TPOT (ms):                        97.20
P99 TPOT (ms):                           950.37
---------------Inter-token Latency----------------
Mean ITL (ms):                           87.81
Median ITL (ms):                         59.84
P99 ITL (ms):                            64.77
==================================================

2048 512 32
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  129.73
Total input tokens:                      65536
Total generated tokens:                  10319
Request throughput (req/s):              0.25
Output token throughput (tok/s):         79.54
Peak output token throughput (tok/s):    272.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          584.70
---------------Time to First Token----------------
Mean TTFT (ms):                          51864.21
Median TTFT (ms):                        35299.98
P99 TTFT (ms):                           98719.90
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          328.47
Median TPOT (ms):                        122.00
P99 TPOT (ms):                           952.00
---------------Inter-token Latency----------------
Mean ITL (ms):                           102.49
Median ITL (ms):                         60.52
P99 ITL (ms):                            2166.32
==================================================
