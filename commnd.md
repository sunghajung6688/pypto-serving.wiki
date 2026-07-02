task-submit --device auto --run --max-time 0 --timeout 0  "PTO2_OP_EXECUTE_TIMEOUT_US=50000000 PTO2_STREAM_SYNC_TIMEOUT_MS=55000 PTO2_RING_HEAP=2147483648 PTO2_RING_TASK_WINDOW=262144 PTO2_RING_DEP_POOL=262144 \
  python -m python.cli.main \
    --model /data/linyifan/models/Qwen3-14B \
    --backend npu \
    --platform a2a3 \
    --device {} --port 8900 --max-num-batched-tokens 1024 --max-model-len 4096 --max-num-seqs 16 --long-prefill-token-threshold 1024 --npu-memory-utilization 0.9"

declare -x https_proxy="http://h00887392:990811Hz_@proxycn2.huawei.com:8080"
[root@suzhou-910c-lc-ip11 pypto]# cd ..
[root@suzhou-910c-lc-ip11 h00887392]# cd pypto
[root@suzhou-910c-lc-ip11 pypto]# python examples/hello_world.py
config_path : /home/h00887392/pypto/build_output/_jit_tile_add_20260702_020833/kernel_config.py
Traceback (most recent call last):
  File "/home/h00887392/pypto/examples/hello_world.py", line 42, in <module>
    tile_add(a, b, c, config=RunConfig())
  File "/home/h00887392/pypto/python/pypto/jit/decorator.py", line 1437, in __call__
    return compiled(*ordered_args, config=run_config)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto/python/pypto/ir/compiled_program.py", line 848, in __call__
    return _invoke_compiled(
           ^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto/python/pypto/ir/compiled_program.py", line 380, in _invoke_compiled
    execute_compiled(
  File "/home/h00887392/pypto/python/pypto/runtime/runner.py", line 1261, in execute_compiled
    chip_callable, runtime_name, runtime_config = compile_and_assemble(work_dir, platform, pto_isa_commit)
                                                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto/python/pypto/runtime/device_runner.py", line 412, in compile_and_assemble
    raise FileNotFoundError(f"kernel_config.py not found in {work_dir}")
FileNotFoundError: kernel_config.py not found in /home/h00887392/pypto/build_output/_jit_tile_add_20260702_020833
