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


[chip_process pid=4409 dev=0] ready
[2026-07-02 12:06:23.192906][T0xffff80efc020][INFO_V9] ~StraceScope: [strace.h:129] [STRACE] v=1 pid=4409 tid=4409 inv=1 hid=155e9d34fa48c642 depth=2 name=run_prepared.bind.args ts=5874904417881694 dur=53144490
[2026-07-02 12:06:23.270559][T0xffff80efc020][INFO_V9] ~StraceScope: [strace.h:129] [STRACE] v=1 pid=4409 tid=4409 inv=1 hid=155e9d34fa48c642 depth=2 name=run_prepared.bind.prebuilt ts=5874904471068574 dur=77609140
[2026-07-02 12:06:23.270597][T0xffff80efc020][INFO_V9] ~StraceScope: [strace.h:129] [STRACE] v=1 pid=4409 tid=4409 inv=1 hid=155e9d34fa48c642 depth=1 name=run_prepared.bind ts=5874904417853694 dur=130866880
[2026-07-02 12:06:23.270931][T0xffff80efc020][ERROR] get_aicore_reg_info: [host_regs.cpp:133] halMemCtl failed with rc=42
[2026-07-02 12:06:23.270941][T0xffff80efc020][ERROR] get_aicore_regs: [host_regs.cpp:170] get_aicore_regs(AIC_CTRL): halMemCtl failed: 42
[2026-07-02 12:06:23.270945][T0xffff80efc020][ERROR] run: [device_runner.cpp:241] init_aicore_register_addresses(Ctrl) failed: 42
[2026-07-02 12:06:23.270953][T0xffff80efc020][INFO_V9] ~StraceScope: [strace.h:129] [STRACE] v=1 pid=4409 tid=4409 inv=1 hid=155e9d34fa48c642 depth=1 name=run_prepared.runner_run ts=5874904548733674 dur=343620
[2026-07-02 12:06:23.272022][T0xffff80efc020][INFO_V9] ~StraceScope: [strace.h:129] [STRACE] v=1 pid=4409 tid=4409 inv=1 hid=155e9d34fa48c642 depth=0 name=run_prepared ts=5874904417812274 dur=132333570
Traceback (most recent call last):
  File "/home/h00887392/pypto-serving/examples/model/qwen3_14b/npu_generate.py", line 478, in <module>
    main()
  File "/home/h00887392/pypto-serving/examples/model/qwen3_14b/npu_generate.py", line 458, in main
    result = engine.generate_result(args.model_id, args.prompt, config)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/python/core/engine.py", line 413, in generate_result
    return self._generate_result(model_id, prompt, generate_config)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/python/core/engine.py", line 417, in _generate_result
    return self.generate_batch(model_id, [prompt], config)[0]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/python/core/engine.py", line 132, in generate_batch
    return self._generate_batch_impl(model_id, prompts, generate_config)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/python/core/engine.py", line 229, in _generate_batch_impl
    prefill_result = self._executor.run_prefill(
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/examples/model/qwen3_14b/npu_generate.py", line 304, in metered_prefill
    return orig_prefill(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/python/core/pypto_executor.py", line 69, in run_prefill
    return self._runners[model.config.model_id].run_prefill(model, batch)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto-serving/examples/model/qwen3_14b/runner/npu_runner.py", line 289, in run_prefill
    self._run_distributed_program(
  File "/home/h00887392/pypto-serving/examples/model/qwen3_14b/runner/npu_runner.py", line 490, in _run_distributed_program
    timing = worker.run(callable_spec.compiled, *l3_args)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto/python/pypto/runtime/distributed_runner.py", line 1290, in run
    return self._run_compiled(compiled, *args, config=config)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/h00887392/pypto/python/pypto/runtime/distributed_runner.py", line 1210, in _run_compiled
    _dispatch(
  File "/home/h00887392/pypto/python/pypto/runtime/distributed_runner.py", line 647, in _dispatch
    w.run(orch_fn)
  File "/home/h00887392/pypto/runtime/python/simpler/worker.py", line 3854, in run
    self._orch._drain()
  File "/home/h00887392/pypto/runtime/python/simpler/orchestrator.py", line 445, in _drain
    self._o._drain()
RuntimeError: LocalMailboxEndpoint::run: child failed (worker_id=0, code=1): chip_process dev=0: RuntimeError: run_prepared failed with code 42
[ERROR] 2026-07-02-12:06:25 (PID:3286, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception