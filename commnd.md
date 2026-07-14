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
Benchmark duration (s):                  6.60
Total input tokens:                      256
Total generated tokens:                  256
Request throughput (req/s):              0.15
Output token throughput (tok/s):         38.81
Peak output token throughput (tok/s):    39.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          77.62
---------------Time to First Token----------------
Mean TTFT (ms):                          75.30
Median TTFT (ms):                        75.30
P99 TTFT (ms):                           75.30
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          25.57
Median TPOT (ms):                        25.57
P99 TPOT (ms):                           25.57
---------------Inter-token Latency----------------
Mean ITL (ms):                           25.57
Median ITL (ms):                         25.58
P99 ITL (ms):                            26.23
==================================================

256 256 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  6.88
Total input tokens:                      1024
Total generated tokens:                  1024
Request throughput (req/s):              0.58
Output token throughput (tok/s):         148.84
Peak output token throughput (tok/s):    152.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          297.67
---------------Time to First Token----------------
Mean TTFT (ms):                          149.07
Median TTFT (ms):                        175.31
P99 TTFT (ms):                           176.31
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          26.37
Median TPOT (ms):                        26.29
P99 TPOT (ms):                           26.61
---------------Inter-token Latency----------------
Mean ITL (ms):                           26.37
Median ITL (ms):                         26.29
P99 ITL (ms):                            27.02
==================================================

256 256 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  7.87
Total input tokens:                      4096
Total generated tokens:                  4096
Request throughput (req/s):              2.03
Output token throughput (tok/s):         520.75
Peak output token throughput (tok/s):    560.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          1041.51
---------------Time to First Token----------------
Mean TTFT (ms):                          482.49
Median TTFT (ms):                        508.82
P99 TTFT (ms):                           511.87
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          28.92
Median TPOT (ms):                        28.83
P99 TPOT (ms):                           30.08
---------------Inter-token Latency----------------
Mean ITL (ms):                           28.92
Median ITL (ms):                         28.85
P99 ITL (ms):                            29.59
==================================================

256 256 32
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  9.14
Total input tokens:                      8192
Total generated tokens:                  8192
Request throughput (req/s):              3.50
Output token throughput (tok/s):         895.91
Peak output token throughput (tok/s):    1024.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          1791.83
---------------Time to First Token----------------
Mean TTFT (ms):                          892.75
Median TTFT (ms):                        918.29
P99 TTFT (ms):                           923.66
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          32.32
Median TPOT (ms):                        32.23
P99 TPOT (ms):                           34.32
---------------Inter-token Latency----------------
Mean ITL (ms):                           32.32
Median ITL (ms):                         32.25
P99 ITL (ms):                            33.23
==================================================

1024 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  13.41
Total input tokens:                      1024
Total generated tokens:                  512
Request throughput (req/s):              0.07
Output token throughput (tok/s):         38.18
Peak output token throughput (tok/s):    39.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          114.54
---------------Time to First Token----------------
Mean TTFT (ms):                          139.77
Median TTFT (ms):                        139.77
P99 TTFT (ms):                           139.77
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          25.97
Median TPOT (ms):                        25.97
P99 TPOT (ms):                           25.97
---------------Inter-token Latency----------------
Mean ITL (ms):                           25.97
Median ITL (ms):                         25.98
P99 ITL (ms):                            26.65
==================================================

1024 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  14.46
Total input tokens:                      4096
Total generated tokens:                  2048
Request throughput (req/s):              0.28
Output token throughput (tok/s):         141.67
Peak output token throughput (tok/s):    148.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          425.00
---------------Time to First Token----------------
Mean TTFT (ms):                          405.17
Median TTFT (ms):                        490.03
P99 TTFT (ms):                           491.27
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          27.48
Median TPOT (ms):                        27.33
P99 TPOT (ms):                           27.93
---------------Inter-token Latency----------------
Mean ITL (ms):                           27.48
Median ITL (ms):                         27.36
P99 ITL (ms):                            28.17
==================================================

1024 512 16

============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  17.94
Total input tokens:                      16384
Total generated tokens:                  8192
Request throughput (req/s):              0.89
Output token throughput (tok/s):         456.59
Peak output token throughput (tok/s):    512.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          1369.76
---------------Time to First Token----------------
Mean TTFT (ms):                          1652.31
Median TTFT (ms):                        1751.71
P99 TTFT (ms):                           1755.13
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          31.86
Median TPOT (ms):                        31.67
P99 TPOT (ms):                           34.24
---------------Inter-token Latency----------------
Mean ITL (ms):                           31.86
Median ITL (ms):                         31.69
P99 ITL (ms):                            32.87
==================================================

1024 512 32
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  22.23
Total input tokens:                      32768
Total generated tokens:                  16384
Request throughput (req/s):              1.44
Output token throughput (tok/s):         736.87
Peak output token throughput (tok/s):    896.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          2210.61
---------------Time to First Token----------------
Mean TTFT (ms):                          2572.34
Median TTFT (ms):                        2624.78
P99 TTFT (ms):                           3413.52
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          38.44
Median TPOT (ms):                        38.34
P99 TPOT (ms):                           42.02
---------------Inter-token Latency----------------
Mean ITL (ms):                           38.44
Median ITL (ms):                         36.78
P99 ITL (ms):                            38.50
==================================================

2048 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  13.67
Total input tokens:                      2048
Total generated tokens:                  512
Request throughput (req/s):              0.07
Output token throughput (tok/s):         37.44
Peak output token throughput (tok/s):    39.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          187.21
---------------Time to First Token----------------
Mean TTFT (ms):                          248.42
Median TTFT (ms):                        248.42
P99 TTFT (ms):                           248.42
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          26.27
Median TPOT (ms):                        26.27
P99 TPOT (ms):                           26.27
---------------Inter-token Latency----------------
Mean ITL (ms):                           26.27
Median ITL (ms):                         26.27
P99 ITL (ms):                            27.20
==================================================

2048 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  15.43
Total input tokens:                      8192
Total generated tokens:                  2048
Request throughput (req/s):              0.26
Output token throughput (tok/s):         132.72
Peak output token throughput (tok/s):    144.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          663.62
---------------Time to First Token----------------
Mean TTFT (ms):                          759.79
Median TTFT (ms):                        923.31
P99 TTFT (ms):                           924.26
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          28.70
Median TPOT (ms):                        28.39
P99 TPOT (ms):                           29.59
---------------Inter-token Latency----------------
Mean ITL (ms):                           28.70
Median ITL (ms):                         28.42
P99 ITL (ms):                            29.20
==================================================

2048 512 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  20.99
Total input tokens:                      32768
Total generated tokens:                  8192
Request throughput (req/s):              0.76
Output token throughput (tok/s):         390.29
Peak output token throughput (tok/s):    480.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          1951.43
---------------Time to First Token----------------
Mean TTFT (ms):                          2618.76
Median TTFT (ms):                        2726.31
P99 TTFT (ms):                           3479.95
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          35.91
Median TPOT (ms):                        35.71
P99 TPOT (ms):                           39.89
---------------Inter-token Latency----------------
Mean ITL (ms):                           35.91
Median ITL (ms):                         34.30
P99 ITL (ms):                            35.64
==================================================

2048 512 32

============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Benchmark duration (s):                  28.20
Total input tokens:                      65536
Total generated tokens:                  16384
Request throughput (req/s):              1.13
Output token throughput (tok/s):         580.92
Peak output token throughput (tok/s):    800.00
Peak concurrent requests:                32.00
Total token throughput (tok/s):          2904.59
---------------Time to First Token----------------
Mean TTFT (ms):                          4424.94
Median TTFT (ms):                        4518.46
P99 TTFT (ms):                           6886.89
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          46.43
Median TPOT (ms):                        46.26
P99 TPOT (ms):                           53.30
---------------Inter-token Latency----------------
Mean ITL (ms):                           46.43
Median ITL (ms):                         41.77
P99 ITL (ms):                            44.21
==================================================