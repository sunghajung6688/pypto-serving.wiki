# Qwen3-14B dp4 serving 性能测试

**配置**:dp4(4 路 data-parallel);`vllm bench serve --backend openai`,greedy(`--temperature 0`);吞吐为 vllm 报告值(Output / Total token throughput)。扫描(输入, 输出, num-prompts/batch)。

| 输入 | 输出 | batch | TTFT(s) | TPOT(ms) | Output(tok/s) | Total(tok/s) |
|---|---|---|---|---|---|---|
| 256 | 256 | 1 | 0.94 | 70.8 | 13.5 | 26.9 |
| 256 | 256 | 4 | 1.01 | 78.0 | 47.7 | 95.3 |
| 256 | 256 | 16 | 2.96 | 170.3 | 84.5 | 179.1 |
| 256 | 256 | 32 | 6.71 | 303.7 | 95.1 | 197.3 |
| 256 | 256 | 64 | 12.44 | 574.8 | 103.8 | 214.8 |
| 1024 | 512 | 1 | 3.12 | 73.2 | 12.6 | 37.9 |
| 1024 | 512 | 4 | 3.60 | 81.1 | 44.4 | 133.1 |
| 1024 | 512 | 16 | 11.17 | 170.9 | 80.6 | 250.5 |
| 1024 | 512 | 32 | 21.42 | 370.2 | 75.0 | 246.2 |
| 1024 | 512 | 64 | 37.56 | 1549.3 | 70.7 | 264.5 |
| 2048 | 512 | 1 | 8.07 | 81.6 | 10.3 | 51.4 |
| 2048 | 512 | 4 | 7.14 | 84.4 | 39.5 | 197.4 |
| 2048 | 512 | 16 | 19.62 | 190.3 | 65.0 | 362.1 |
| 2048 | 512 | 32 | 37.06 | 790.3 | 58.3 | 349.4 |
| 2048 | 512 | 64 | 69.67 | 1553.4 | 63.7 | 387.8 |

> 高并发 × 长上下文(1024/512@64、2048/512@32·64)的 TPOT 均值远高于中位(如 2048/512@64 均值 1553 ms vs 中位 603 ms),系尾部 decode 停顿拉高;常态延迟看中位更准。


dp1
256 256 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  20.38
Total input tokens:                      256
Total generated tokens:                  256
Request throughput (req/s):              0.05
Output token throughput (tok/s):         12.56
Peak output token throughput (tok/s):    14.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          25.12
---------------Time to First Token----------------
Mean TTFT (ms):                          925.63
Median TTFT (ms):                        925.63
P99 TTFT (ms):                           925.63
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          76.30
Median TPOT (ms):                        76.30
P99 TPOT (ms):                           76.30
---------------Inter-token Latency----------------
Mean ITL (ms):                           76.30
Median ITL (ms):                         73.52
P99 ITL (ms):                            119.00
==================================================

256 256 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  37.05
Total input tokens:                      1024
Total generated tokens:                  1024
Request throughput (req/s):              0.11
Output token throughput (tok/s):         27.64
Peak output token throughput (tok/s):    32.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          55.28
---------------Time to First Token----------------
Mean TTFT (ms):                          3254.00
Median TTFT (ms):                        4050.90
P99 TTFT (ms):                           4052.13
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          132.41
Median TPOT (ms):                        129.39
P99 TPOT (ms):                           141.12
---------------Inter-token Latency----------------
Mean ITL (ms):                           132.41
Median ITL (ms):                         129.38
P99 ITL (ms):                            141.24
==================================================

256 256 8
============ Serving Benchmark Result ============
Successful requests:                     8
Failed requests:                         0
Benchmark duration (s):                  61.16
Total input tokens:                      2048
Total generated tokens:                  1917
Request throughput (req/s):              0.13
Output token throughput (tok/s):         31.34
Peak output token throughput (tok/s):    40.00
Peak concurrent requests:                8.00
Total token throughput (tok/s):          64.83
---------------Time to First Token----------------
Mean TTFT (ms):                          6336.53
Median TTFT (ms):                        6336.27
P99 TTFT (ms):                           6337.52
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          242.41
Median TPOT (ms):                        215.00
P99 TPOT (ms):                           416.70
---------------Inter-token Latency----------------
Mean ITL (ms):                           215.00
Median ITL (ms):                         214.04
P99 ITL (ms):                            238.91
==================================================

256 256 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  104.83
Total input tokens:                      4096
Total generated tokens:                  3693
Request throughput (req/s):              0.15
Output token throughput (tok/s):         35.23
Peak output token throughput (tok/s):    48.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          74.30
---------------Time to First Token----------------
Mean TTFT (ms):                          13667.41
Median TTFT (ms):                        13163.79
P99 TTFT (ms):                           15852.18
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          403.86
Median TPOT (ms):                        359.07
P99 TPOT (ms):                           720.98
---------------Inter-token Latency----------------
Mean ITL (ms):                           357.79
Median ITL (ms):                         350.13
P99 ITL (ms):                            392.56
==================================================

1024 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  42.37
Total input tokens:                      1024
Total generated tokens:                  512
Request throughput (req/s):              0.02
Output token throughput (tok/s):         12.08
Peak output token throughput (tok/s):    14.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          36.25
---------------Time to First Token----------------
Mean TTFT (ms):                          3118.61
Median TTFT (ms):                        3118.61
P99 TTFT (ms):                           3118.61
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          76.82
Median TPOT (ms):                        76.82
P99 TPOT (ms):                           76.82
---------------Inter-token Latency----------------
Mean ITL (ms):                           76.82
Median ITL (ms):                         76.55
P99 ITL (ms):                            82.63
==================================================

1024 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  83.29
Total input tokens:                      4096
Total generated tokens:                  2048
Request throughput (req/s):              0.05
Output token throughput (tok/s):         24.59
Peak output token throughput (tok/s):    32.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          73.77
---------------Time to First Token----------------
Mean TTFT (ms):                          12158.51
Median TTFT (ms):                        15171.54
P99 TTFT (ms):                           15172.25
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          139.14
Median TPOT (ms):                        133.30
P99 TPOT (ms):                           155.96
---------------Inter-token Latency----------------
Mean ITL (ms):                           139.14
Median ITL (ms):                         132.96
P99 ITL (ms):                            147.05
==================================================

1024 512 8
============ Serving Benchmark Result ============
Successful requests:                     8
Failed requests:                         0
Benchmark duration (s):                  140.06
Total input tokens:                      8192
Total generated tokens:                  3840
Request throughput (req/s):              0.06
Output token throughput (tok/s):         27.42
Peak output token throughput (tok/s):    40.00
Peak concurrent requests:                8.00
Total token throughput (tok/s):          85.91
---------------Time to First Token----------------
Mean TTFT (ms):                          20556.51
Median TTFT (ms):                        24354.29
P99 TTFT (ms):                           27677.35
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          261.99
Median TPOT (ms):                        238.16
P99 TPOT (ms):                           439.12
---------------Inter-token Latency----------------
Mean ITL (ms):                           233.60
Median ITL (ms):                         219.28
P99 ITL (ms):                            249.47
==================================================

1024 512 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  255.47
Total input tokens:                      16384
Total generated tokens:                  6442
Request throughput (req/s):              0.06
Output token throughput (tok/s):         25.22
Peak output token throughput (tok/s):    48.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          89.35
---------------Time to First Token----------------
Mean TTFT (ms):                          39077.50
Median TTFT (ms):                        41499.41
P99 TTFT (ms):                           62239.74
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          1093.45
Median TPOT (ms):                        418.26
P99 TPOT (ms):                           3895.44
---------------Inter-token Latency----------------
Mean ITL (ms):                           423.73
Median ITL (ms):                         379.51
P99 ITL (ms):                            428.37
==================================================

2048 512 1
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Benchmark duration (s):                  49.53
Total input tokens:                      2048
Total generated tokens:                  512
Request throughput (req/s):              0.02
Output token throughput (tok/s):         10.34
Peak output token throughput (tok/s):    13.00
Peak concurrent requests:                1.00
Total token throughput (tok/s):          51.68
---------------Time to First Token----------------
Mean TTFT (ms):                          8029.82
Median TTFT (ms):                        8029.82
P99 TTFT (ms):                           8029.82
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          81.22
Median TPOT (ms):                        81.22
P99 TPOT (ms):                           81.22
---------------Inter-token Latency----------------
Mean ITL (ms):                           81.22
Median ITL (ms):                         81.08
P99 ITL (ms):                            87.01
==================================================

2048 512 4
============ Serving Benchmark Result ============
Successful requests:                     4
Failed requests:                         0
Benchmark duration (s):                  98.90
Total input tokens:                      8192
Total generated tokens:                  2048
Request throughput (req/s):              0.04
Output token throughput (tok/s):         20.71
Peak output token throughput (tok/s):    32.00
Peak concurrent requests:                4.00
Total token throughput (tok/s):          103.54
---------------Time to First Token----------------
Mean TTFT (ms):                          22218.36
Median TTFT (ms):                        22121.07
P99 TTFT (ms):                           28650.85
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          149.85
Median TPOT (ms):                        150.00
P99 TPOT (ms):                           161.94
---------------Inter-token Latency----------------
Mean ITL (ms):                           149.85
Median ITL (ms):                         137.15
P99 ITL (ms):                            152.35
==================================================

2048 512 8
============ Serving Benchmark Result ============
Successful requests:                     8
Failed requests:                         0
Benchmark duration (s):                  180.17
Total input tokens:                      16384
Total generated tokens:                  3840
Request throughput (req/s):              0.04
Output token throughput (tok/s):         21.31
Peak output token throughput (tok/s):    40.00
Peak concurrent requests:                8.00
Total token throughput (tok/s):          112.25
---------------Time to First Token----------------
Mean TTFT (ms):                          44350.65
Median TTFT (ms):                        48240.97
P99 TTFT (ms):                           65023.47
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          293.52
Median TPOT (ms):                        273.61
P99 TPOT (ms):                           442.18
---------------Inter-token Latency----------------
Mean ITL (ms):                           265.30
Median ITL (ms):                         224.80
P99 ITL (ms):                            256.10
==================================================

2048 512 16
============ Serving Benchmark Result ============
Successful requests:                     16
Failed requests:                         0
Benchmark duration (s):                  283.60
Total input tokens:                      32768
Total generated tokens:                  7172
Request throughput (req/s):              0.06
Output token throughput (tok/s):         25.29
Peak output token throughput (tok/s):    50.00
Peak concurrent requests:                16.00
Total token throughput (tok/s):          140.83
---------------Time to First Token----------------
Mean TTFT (ms):                          64846.43
Median TTFT (ms):                        65545.78
P99 TTFT (ms):                           107480.87
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          495.04
Median TPOT (ms):                        461.66
P99 TPOT (ms):                           835.35
---------------Inter-token Latency----------------
Mean ITL (ms):                           432.31
Median ITL (ms):                         344.63
P99 ITL (ms):                            391.78
==================================================
