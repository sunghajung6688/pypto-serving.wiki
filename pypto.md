# PyPTO 环境从 0 搭建(A3 / CANN 9.0.0)

> 适配本机:aarch64 + CANN 9.0.0 + conda `hz-pypto2`。括号里【本机已就绪】的步骤可跳过。
> 4 个 repo:`pypto`(编译器/IR)、`runtime`(=simpler,芯片 runtime)、`pypto-serving`(serving)、`pypto-lib`(模型)。

---

## Phase 0 — 确认硬件/系统

```bash
cat /usr/local/Ascend/driver/version.info   # A3 应为 Version=26.0.rc1【本机已就绪】
uname -m                                     # aarch64
npu-smi info                                 # 看到卡 = driver OK
```

## Phase 1 — Driver / Firmware / CANN(系统级,一次性)【本机已就绪】

**顺序严格:driver → firmware → CANN**,装完 driver/firmware 要重启。命令以 Huawei 文档为准(repo 不重复,会漂移):
- A3:driver **26.0.rc1** + CANN **9.0.0 community**。
- 下载:Ascend HDK 软件页(driver/firmware `.run`)、CANN 9.0.0 community。
- 验证:`cat /usr/local/Ascend/driver/version.info`、`ls /usr/local/Ascend/cann-9.0.0`。

## Phase 2 — 构建依赖(系统包)

```bash
sudo dnf install -y gcc gcc-c++ make cmake ninja-build python3-devel git
# cmake 要 ≥3.15;dnf 装的老就在 Phase 4 用 pip 装新的
```
aarch64 盒子上 AICPU `.so` 是 native aarch64,本机 gcc/g++ 直接编(x86 主机才需 `aarch64-target-linux-gnu-gcc` 交叉编译器)。

## Phase 3 — Python 隔离环境

用现有 conda env 即可【本机已就绪】:
```bash
conda activate hz-pypto2
```
新盒子想用 venv 的话(**必须** `--system-site-packages`,否则看不到 CANN/驱动 binding):
```bash
cd /data/huangzhuo/pypto
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

## Phase 4 — 预装构建工具(给 `--no-build-isolation` 用)【关键】

Ascend 盒子上 `--no-build-isolation` 要求 scikit-build-core/nanobind/cmake 事先在 env 里,否则 pip 起隔离构建、找不到它们 → 慢/失败:
```bash
pip install --no-build-isolation -U \
  "scikit-build-core>=0.10" "nanobind>=2.0" "cmake>=3.15" ninja pytest \
  "numpy>=2.0" "torch>=2.0"
```

## Phase 5 — clone + 装 4 个 repo(按依赖顺序)

```bash
# (1) simpler runtime —— 芯片 runtime,编出 *.so
cd /data/huangzhuo/pypto/runtime
pip install --no-build-isolation -e .

# (2) pypto —— 编译器/IR/codegen + Python binding
cd /data/huangzhuo/pypto
pip install --no-build-isolation -e .

# (3) pypto-serving —— serving 层(纯 Python)
pip install -e /data/huangzhuo/pypto-serving

# (4) pypto-lib —— 模型库(纯 Python)
pip install -e /data/huangzhuo/pypto-lib
```
simpler/pypto 首次会 cmake 配置 + 编译 C++(`RelWithDebInfo`),出扩展和 `build/lib/.../*.so`。

## Phase 6 — pto-isa(kernel 编译用头)

a2a3 onboard 编译 kernel 需要 pto-isa。**首次跑 example 自动 clone 到 `build/pto-isa`**;没 ssh 加 `--clone-protocol https`。手动:
```bash
cd /data/huangzhuo/pypto/runtime
git clone --branch main https://github.com/hw-native-sys/pto-isa.git build/pto-isa
export PTO_ISA_ROOT=$(pwd)/build/pto-isa
```
> simpler 装时(a2a3 onboard)会把当时的 pto-isa commit 烤进 runtime 二进制;跑时用不同 commit 会报 mismatch → 重装 simpler 对齐。一般自动 clone 就一致。

## Phase 7 — 验证

```bash
python -c "import pypto, simpler; print('import OK')"
python /data/huangzhuo/pypto/examples/hello_world.py                       # pypto 层
python examples/a2a3/host_build_graph/vector_example/test_vector_example.py -p a2a3sim   # sim,不占卡
# serving 端到端:起来 + warmup 过 = runtime 层 OK
cd /data/huangzhuo/pypto-serving
python -m python.cli.main --model /data/linyifan/models/Qwen3-14B \
  --backend npu --platform a2a3 --device 0 --port 8900 \
  --max-num-batched-tokens 1024 --max-model-len 4096
```

## Phase 8 — 日常:改了 C++ 怎么重编

**没有 rebuild-on-import**。改了 pypto 或 simpler 的 C++/platform 后,**重跑对应那条 `pip install --no-build-isolation -e .`** 才生效(增量,走 cmake cache)。直接跑会用到旧 `.so`。

---

## 三个最容易翻车的点

1. **`--system-site-packages`**(Phase 3 venv 场景)—— 不带,venv 看不到 CANN binding。
2. **`--no-build-isolation`**(Phase 4 + Phase 5,两处)—— 不带,Ascend 上构建失败或巨慢。
3. **pto-isa build-time vs run-time commit 一致**(Phase 6)—— 不一致报 mismatch。

## 装完之后跑测试

```bash
cd /data/huangzhuo/pypto
python -m pytest tests/ut -n auto --maxprocesses 8 -v          # pypto 单测
cd runtime && python -m pytest tests/ut -n auto -q             # simpler 单测
# 系统测试(占卡)按 running-onboard 规则包 task-submit
```

## 参考

- `runtime/docs/install.md`(simpler 权威安装,含 A3/A5 版本对照)
- `runtime/docs/getting-started.md`(pto-isa、prereq)
- `README.md` Getting Started(pypto 通用安装,CPU 开发机用)
