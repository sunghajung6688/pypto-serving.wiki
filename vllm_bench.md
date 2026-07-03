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
