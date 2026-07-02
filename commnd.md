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


[root@suzhou-910c-lc-ip11 pypto-serving]# ASCEND_RT_VISIBLE_DEVICES=15 python examples/model/qwen3_14b/npu_generate.py --model-dir /home/h00887392/Qwen3-14B/ --prompt 'Huawei is' --platform a2a3 --max-seq-len 512 --max-new-tokens 50
2026-07-02 12:31:49.158 I | [perf_hint] 27 hints across 25 sites; see build_output/_jit_qwen3_prefill_host_20260702_123149/report/perf_hints.log
2026-07-02 12:31:51.487 I | [perf_hint] 18 hints across 18 sites; see build_output/_jit_qwen3_decode_host_20260702_123150/report/perf_hints.log
config_path : /home/h00887392/pypto-serving/build_output/_jit_qwen3_prefill_host_20260702_123149/next_levels/prefill_fwd/kernel_config.py
config_path : /home/h00887392/pypto-serving/build_output/_jit_qwen3_decode_host_20260702_123150/next_levels/decode_fwd/kernel_config.py
[2026-07-02 12:32:54.111853][T0xffffae9ce020][ERROR] attach_current_thread: [device_runner_base.cpp:285] rtSetDevice(15) failed: 107001
Traceback (most recent call last):
  File "/home/h00887392/pypto/runtime/python/simpler/worker.py", line 1170, in _chip_process_loop
    cw.init(device_id, bins, log_level=log_level, log_info_v=log_info_v)
  File "/home/h00887392/pypto/runtime/python/simpler/task_interface.py", line 1007, in init
    self._impl.init(
RuntimeError: simpler_init failed with code 107001
