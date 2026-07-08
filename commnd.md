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
DEBUG 07-08 02:26:19 [plugins/__init__.py:28] No plugins for group vllm.platform_plugins found.
DEBUG 07-08 02:26:19 [platforms/__init__.py:34] Checking if TPU platform is available.
DEBUG 07-08 02:26:19 [platforms/__init__.py:52] TPU platform is not available because: No module named 'libtpu'
DEBUG 07-08 02:26:19 [platforms/__init__.py:58] Checking if CUDA platform is available.
DEBUG 07-08 02:26:19 [platforms/__init__.py:82] Exception happens when checking CUDA platform: NVML Shared Library Not Found
DEBUG 07-08 02:26:19 [platforms/__init__.py:99] CUDA platform is not available because: NVML Shared Library Not Found
DEBUG 07-08 02:26:19 [platforms/__init__.py:106] Checking if ROCm platform is available.
DEBUG 07-08 02:26:19 [platforms/__init__.py:120] ROCm platform is not available because: No module named 'amdsmi'
DEBUG 07-08 02:26:19 [platforms/__init__.py:127] Checking if XPU platform is available.
DEBUG 07-08 02:26:19 [platforms/__init__.py:146] XPU platform is not available because: No module named 'intel_extension_for_pytorch'
DEBUG 07-08 02:26:19 [platforms/__init__.py:153] Checking if CPU platform is available.
INFO 07-08 02:26:19 [platforms/__init__.py:220] No platform detected, vLLM is running on UnspecifiedPlatform
WARNING 07-08 02:26:22 [_custom_ops.py:20] Failed to import from vllm._C with ModuleNotFoundError("No module named 'vllm._C'")
DEBUG 07-08 02:26:24 [entrypoints/utils.py:163] Setting VLLM_WORKER_MULTIPROC_METHOD to 'spawn'
DEBUG 07-08 02:26:24 [plugins/__init__.py:36] Available plugins for group vllm.general_plugins:
DEBUG 07-08 02:26:24 [plugins/__init__.py:38] - lora_filesystem_resolver -> vllm.plugins.lora_resolvers.filesystem_resolver:register_filesystem_resolver
DEBUG 07-08 02:26:24 [plugins/__init__.py:41] All plugins in this group will be loaded. Set `VLLM_PLUGINS` to control which plugins to load.
DEBUG 07-08 02:26:24 [config/parallel.py:517] Disabled the custom all-reduce kernel because it is not supported on current platform.
Traceback (most recent call last):
  File "/usr/local/Python-3.11/bin/vllm", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 46, in main
    cmd.subparser_init(subparsers).set_defaults(
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/entrypoints/cli/serve.py", line 70, in subparser_init
    serve_parser = make_arg_parser(serve_parser)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/entrypoints/openai/cli_args.py", line 263, in make_arg_parser
    parser = AsyncEngineArgs.add_cli_args(parser)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/engine/arg_utils.py", line 1714, in add_cli_args
    parser = EngineArgs.add_cli_args(parser)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/engine/arg_utils.py", line 919, in add_cli_args
    vllm_kwargs = get_kwargs(VllmConfig)
                  ^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/engine/arg_utils.py", line 281, in get_kwargs
    return copy.deepcopy(_compute_kwargs(cls))
                         ^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/engine/arg_utils.py", line 182, in _compute_kwargs
    default = field.default_factory()
              ^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/pydantic/_internal/_dataclasses.py", line 121, in __init__
    s.__pydantic_validator__.validate_python(ArgsKwargs(args, kwargs), self_instance=s)
  File "/usr/local/Python-3.11/lib/python3.11/site-packages/vllm/config/device.py", line 58, in __post_init__
    raise RuntimeError(
RuntimeError: Failed to infer device type, please set the environment variable `VLLM_LOGGING_LEVEL=DEBUG` to turn on verbose logging to help debug the issue.