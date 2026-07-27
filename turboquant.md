# TurboQuant 技术文档

> 本文档描述 TurboQuant 的**原理**、在 pypto-serving 中的**接入流程**，以及 **lib 侧量化/反量化算子与 prefill/decode pipeline**。
> 对应分支：`turboquant3`（在重构后的 clean main 上接的一条独立路径，与 FP 路径并存）；落地模型：Qwen3-14B（Ascend NPU）。

---

## 目录

- [一、概述](#一概述)
- [二、原理](#二原理)
- [三、代码架构（两层）](#三代码架构两层)
- [四、算子开发与接入流程](#四算子开发与接入流程)
- [五、当前端到端 TurboQuant 流程](#五当前端到端-turboquant-流程)
- [六、关键坑（开发教训）](#六关键坑开发教训)
- [七、验证与调试](#七验证与调试)
- [八、实现映射表（论文 ↔ pypto）](#八实现映射表论文--pypto)

---

## 一、概述

**TurboQuant**（ICLR 2026, arXiv 2504.19874）是一种用于 LLM 推理的**在线 KV cache 量化**方法。核心目标：

> 把 KV cache 从 BF16/FP16（~16 bit/值）压缩到 **4 bit/值**，且精度损失极小。

关键手段是**随机旋转 + 各坐标独立的最优标量量化**。当前实现固定为 **4-bit（16 levels）纯 PolarQuant**，覆盖 Qwen3-14B 的 prefill 与 decode 两条路径；QJL 残差段未上生产。

代码分两层：

| 层 | 位置 | 职责 |
|----|------|------|
| **Serving 层（host）** | `pypto_serving/config/types.py`、`pypto_serving/model/common/runner/model_runner.py`、`pypto_serving/model/qwen/{npu_executor,npu_runner,qwen3_l3_dispatch}.py` | 配置、压缩缓存页分配、旋转矩阵/码本构造、TQ kernel 编译与 26 参数排布、host 侧采样 |
| **Kernel 层（NPU）** | `pypto-lib/models/qwen3/14b/` | 用 pypto DSL 写的量化/反量化 inline 算子 + 带 TQ 的 prefill/decode forward |

> 与早期实现的关键区别：**量化和 nibble-packing 全在 NPU kernel 内完成**，serving 层不再有 host 侧 compressor / bit-packer；serving 只负责分配缓存页、生成 `rot_matrices` + `tq_codebook`、编译 kernel、排 kernel args、在 host 上对 raw logits 采样。

---

## 二、原理

### 2.1 核心思想

一个 d 维向量 x，经过**随机正交旋转矩阵 R**（Haar 分布，`R = qr(randn)`）后，仍均匀分布在单位球面 S^{d−1} 上。关键是：**球面均匀分布的任一坐标服从一个已知分布**（论文 Lemma 1）——严格是 (scaled/shifted) **Beta 分布** `f_X(x) ∝ (1−x²)^{(d−3)/2}`，高维下由**测度集中 + 中心极限定理**收敛到 `N(0, 1/d)`；且高维下各坐标**近独立**。

旋转的真正作用不是改变分布（球上仍球上），而是把**任意输入**"标准化"成一组分布已知、近独立的坐标 —— 这样就能用**同一套预计算的标量量化器**处理所有向量（data-oblivious），并对每个坐标**独立**做最优标量量化，而不需要复杂的向量量化（VQ）搜索。这把"对整向量量化"降维成"对一堆 i.i.d. 标量量化"，极大简化了硬件实现。

整条流程还要单独把向量的 **L2 范数 γ 提取出来存成 1 个 FP32**，只对**归一化后的单位向量**做旋转与量化。这是**理论要求**：上述坐标分布只在**单位球**上成立（论文 Theorem 1/2 的 distortion 界都对 `‖x‖=1` 给出），所以必须先归一化；非单位向量则单独存 `γ`，反量化后 rescale（论文明确建议此法）。

### 2.2 算法 1：PolarQuant（MSE 最优）

**量化**：

```
x ∈ R^d
  → 提取 L2 范数: γ = ‖x‖，归一化 x̂ = x/γ          ← γ 单独存为 1 个 FP32 scale
  → 随机旋转:     y = R @ x̂                         ← R: Haar 正交矩阵
  → 标量量化:     idx[j] = #{b ∈ boundaries : y[j] ≥ b}   ← Lloyd-Max 码本，15 个边界
  → nibble-pack:  byte[c] = idx[c+HALF]*16 + idx[c]       ← 两个 4-bit index 压成 1 字节
  → 存储:         (UINT8 packed ∈ [0,255], γ)
```

> 量化 index 用**累加 GE 比较** `Σ cmp(y, b_i, GE)` 实现，等价于 `searchsorted(boundaries, y)`，但**对边界命中点（如对称中点 0.0）的计数与硬件 `pl.cmp` 完全一致**，golden 比对时必须用同一种定义。

**反量化**：

```
ŷ = centroids[idx]            ← 查码本（先 unpack nibble）
ŷ = ŷ / ‖ŷ‖                   ← 关键：重新归一化回单位球（范数校正）
x̂ = (R^T @ ŷ) · γ             ← 逆旋转 + 还原范数
```

> 反量化时的 **"重新归一化到单位球"** 是 PolarQuant 精度的关键一步：量化会破坏单位长度，反量化时必须先把每个向量的长度拉回 1，再做逆旋转。当前 kernel 还把 **scale 乘在旋转域**（unrotate 之前），数学上 scale 可交换过线性 unrotate，但匹配 kernel 的算子顺序能对齐 rounding 点。

### 2.3 算法 2：完整 TurboQuant（内积最优 = Alg1 + QJL）

**关键洞察：MSE 最优的 PolarQuant 对内积估计是有偏的。** 1-bit 极端情形下 `Q_mse(x)=sign(R·x)`、`dequant=√(2/πd)·R^T·z`，代入得 `E[⟨y, dequant(Q(x))⟩] = (2/π)·⟨y,x⟩` —— 乘性 bias `2/π ≈ 0.637`（bit 越高 bias 越小）。这对要保内积的 K cache 不利。

完整 TurboQuant（论文 Algorithm 2，`Q_prod`）用两段式消偏：**(b−1) bit PolarQuant + 1 bit QJL = b bit 总和**：

- Stage 1：PolarQuant（b−1 bit）→ MSE 最优重建 `x̃_mse`，残差 `r = x − x̃_mse`（`E[‖r‖]` 很小）；
- Stage 2：**QJL**（Quantized Johnson-Lindenstrauss）对残差做 1-bit 符号量化：
  ```
  qjl = sign(S · r),         S ∈ R^{d×d},  i.i.d. N(0,1)
  r̂   = √(π/(2d)) · ‖r‖ · S^T · qjl       ← 反量化
  重建  x̂ = x̃_mse + r̂
  ```
- 存储三元组 `(idx, qjl, ‖r‖)`。

QJL 性质（论文 Definition 1 / Lemma 4）：内积**无偏** `E[⟨y, x̂⟩] = ⟨y,x⟩`，方差界 `Var ≤ (π/2)/d · ‖y‖²`。论文 Theorem 2 给 `Q_prod` 内积 distortion 上界 `≤ √(3π²)/d · ‖y‖² · 4^{−b}`（b=1,2,3,4 → 1.57/d, 0.56/d, 0.18/d, 0.047/d）。

### 2.4 K 与 V 的压缩策略

| Cache | 算法 | 理由 |
|-------|------|------|
| K cache | PolarQuant | 保**内积**（attention 分数 `Q@K^T`）|
| V cache | PolarQuant (MSE) | 保 **MSE**（`softmax·V` 的重建）|

K/V 均用 PolarQuant，区别仅在于 K 在量化前多了一步 RoPE。

### 2.5 Lloyd-Max 码本构造（连续 1D k-means）

最优标量量化在已知分布下等价于**连续一维 k-means**（论文 Eq. 4）：把 [−1,1] 划成 2^b 个区间，最优解是 **Voronoi 划分**——边界 = 相邻质心中点。这组条件即 **Lloyd-Max**（论文称 Max-Lloyd），两个条件交替迭代（各自单步降 MSE）到收敛：

```
边界:  boundaries[i] = (centroids[i] + centroids[i+1]) / 2          ← 最近邻条件
质心:  c_i = E[X | X 落在 boundaries[i-1]..boundaries[i] 内]          ← 质心条件
```

收敛后得 2^b 个升序 centroid + 2^b−1 个边界，预计算存表。在"中等高维 f_X ≈ 高斯"时，可用 `N(0, 1/d)`（`σ=1/√d`）的解析 CDF/PDF 求条件期望；1-bit 闭式解 `±√(2/π)/√d`，2-bit `{±0.453, ±1.51}/√d`。4-bit 即 16 个 centroid、15 个边界。

**精度量级**（论文 Theorem 1，单位球 MSE distortion `D_mse ≤ √(3π/2)·4^{−b}`）：

| bit b | 1 | 2 | 3 | **4** |
|-------|---|---|---|-------|
| D_mse ≈ | 0.36 | 0.117 | 0.03 | **0.009** |

即 4-bit PolarQuant 在单位球上的归一化重建 MSE 约 0.009。

### 2.6 旋转矩阵

| 类型 | 构造 | apply 成本 |
|------|------|-----------|
| Dense | `qr(randn)` → Haar 正交 | O(d²) |
| Fast | `D₁ · H · D₂`（±1 对角 + Walsh-Hadamard）| O(d log d) |

采用**每层独立的 dense 正交矩阵**（`qr(randn)`），一次性生成、按层 slice 供给各层（落地细节见 4.1.3 / 4.2.7）。

### 2.7 非整数 bit / outlier 通道

论文支持非整数 bit（如 2.5-bit、3.5-bit）：把通道拆成 outlier（高 bit）+ normal（低 bit），不同通道用不同 bit 预算。

### 2.8 近最优性（信息论下界）

论文用 **Shannon 下界（SLB）+ Yao 极大极小**（Theorem 3）证明：对**任何**量化器 `Q: R^d → {0,1}^{b·d}`，都存在困难输入使

```
D_mse(Q)  ≥ 4^{−b}                       # MSE 下界
D_prod(Q) ≥ ‖y‖²/d · 4^{−b}              # 内积下界
```

而 TurboQuant 的上界（Theorem 1/2）只比下界多一个常数因子 `√(3π/2) ≈ 2.7`（b=1 时仅 ≈1.45），故称 **near-optimal**。实验上 KV cache 压缩 >5×，3.5 bit/channel 质量中性、2.5 bit 轻微退化（均论文数据）。

---

## 三、代码架构（两层）

```
pypto-serving/
├── pypto_serving/
│   ├── config/types.py                              ← KvQuantConfig + RuntimeConfig.kv_quant_config
│   ├── cli/main.py                                  ← --tq flag → KvQuantConfig(enabled=True)
│   ├── model/common/runner/model_runner.py          ← _KvCachePool（4 个量化页 + init_kv_cache 分支）
│   └── model/qwen/
│       ├── npu_executor.py                          ← _compile_tq_kernels / _build_tq_rot_matrices / _build_tq_codebook / _validate_tq_shape
│       ├── npu_runner.py                            ← _kv_bytes_per_page / _prefill_kernel_args / _decode_kernel_args（26 参数）
│       └── qwen3_l3_dispatch.py                     ← qwen3_prefill_tq_host / qwen3_decode_tq_host（@pl.jit.host 包装）
│
└── pypto-lib/models/qwen3/14b/
    ├── config.py                                    ← QWEN3_14B / QWEN3_14B_DIMS / QWEN3_14B_TILING 常量
    ├── turboquant_kv.py                             ← 共享算子：solve_lloyd_max + turboquant_kv_quantize + turboquant_kv_dequant_chunk
    ├── qwen3_14b_prefill_tq_draft.py                ← 带 inline TQ 的完整 prefill forward（WIP，CI 排除）
    ├── qwen3_14b_decode_tq_draft.py                 ← 带 TQ 的 decode forward（WIP，CI 排除）
    └── rms_lm_head.py                               ← 最终 RMSNorm + LM head（FP/TQ 共用）
```

| 文件 | 角色 |
|------|------|
| `config/types.py` | `KvQuantConfig` frozen dataclass（配置入口）|
| `model_runner.py` | `_KvCachePool` 持有 `quant_k/v_pages`（UINT8）+ `k/v_scales_pages`（FP32）；`init_kv_cache` 按 `kv_quant_config.enabled` 走量化分配分支 |
| `npu_executor.py` | TQ kernel 编译入口：加载 lib 模块、校验形状、构造 `rot_matrices`/`tq_codebook`/静态 rope、`supports_device_*=False` |
| `npu_runner.py` | `_kv_bytes_per_page`（TQ 感知）、`_prefill/_decode_kernel_args`（按 TQ 26 参数顺序排布）、hidden_states 输入缓冲 |
| `qwen3_l3_dispatch.py` | 26 参数 `@pl.jit.host` 包装，转发到 lib 的 `prefill_fwd_tq`/`decode_fwd_tq` |
| `turboquant_kv.py` | kernel 侧码本求解 + `turboquant_kv_quantize()`（nibble-pack）+ `turboquant_kv_dequant_chunk()`（half/half 分离反量化）|
| `qwen3_14b_*_tq_draft.py` | 带 TQ 的完整 prefill/decode forward，量化/反量化 inline 进 attention |

> `*_tq_draft.py` 是 WIP，被 CI 排除；serving 通过专用的 `_draft.py` loader 在运行时加载它们。

---

## 四、算子开发与接入流程

### 4.1 Serving 层

#### 4.1.1 配置：`KvQuantConfig`（`pypto_serving/config/types.py`）

```python
@dataclass(frozen=True)
class KvQuantConfig:
    enabled: bool = False
    key_bits: int = 4
    value_bits: int = 4
    residual_window: int = 128     # QJL 残差窗口
    protected_layers: int = 0      # 首尾受保护层数
    protected_bits: int = 4        # 受保护层 bit 数
```

> **当前只有 `enabled` 被消费**。CLI `--tq` 仅构造 `KvQuantConfig(enabled=True)`；`key_bits/value_bits/residual_window/protected_layers/protected_bits` 在 serving 与 kernel 中均无引用，属于**预留接口**。实际位宽写死 4-bit、无层自适应精度、无 QJL。

`KvQuantConfig` 挂在 `RuntimeConfig.kv_quant_config`，一路传到 runner / executor。

#### 4.1.2 压缩 KV 缓存分配（`model_runner.py`）

`_KvCachePool` 在 TQ 模式下持有 4 个扁平分页张量（FP 模式则持有 `key_pages/value_pages` 二选一，互斥）：

| 字段 | dtype | 物理含义 |
|------|-------|---------|
| `quant_k_pages` | UINT8 | K 的 nibble-packed index（每行 `head_dim//2` 字节）|
| `quant_v_pages` | UINT8 | V 的 nibble-packed index |
| `k_scales_pages` | FP32 | K 的 per-row L2 范数 γ（每行 1 个）|
| `v_scales_pages` | FP32 | V 的 per-row L2 范数 γ |

`init_kv_cache` 检查 `runtime.kv_quant_config.enabled`：是则按量化形状分配上述 4 个池；否则走 FP 的 `key_pages/value_pages`（`close()` 释放全部）。所有池都是**扁平 2D**，`num_layers` 维度 fold 进首维 `cache_rows`：

```
cache_rows = num_layers × num_pages × num_kv_heads × page_size          # FP/TQ 共用同一 cache_rows
quant_*_pages  : (cache_rows, head_dim // 2)   UINT8     # nibble-packed，每行 head_dim//2 字节
*_scales_pages : (cache_rows, 1)               FP32      # 每行 1 个 γ
key/value_pages: (cache_rows, head_dim)        BF16      # FP 对照
```

kernel 按「层 → 物理页 → KV head → 页内 token 槽」寻址（cache_rows 被 num_layers 等分）：

```
layer_cache_rows = num_pages × num_kv_heads × page_size              # 每层独占的一段
layer_cache_base = layer_idx × layer_cache_rows
cache_row        = layer_cache_base + (pbid × num_kv_heads + kvh) × page_size + offset
                                                                     # pbid=物理页号, kvh=KV头, offset=页内 token 槽
```

quant 列宽 `head_dim//2`（nibble）、scales 列宽 1，与上面 `cache_row` 一一对应；这就是 prefill/decode 里 `quant_k_cache[cache_row, :]` / `quant_k_scales[cache_row, 0]` 的来源。

页数由 `_compute_kv_cache_pages` 按 vLLM 式预算决定（`total × utilization − peak_non_kv`，profile warm-up 后调用），每页字节数由 `_kv_bytes_per_page` 给出（见 5.4）。

#### 4.1.3 编译期 artifacts（`npu_executor.py:_compile_tq_kernels`）

TQ 模式下 executor 走 `_compile_tq_kernels`（FP 走 `_compile_kernels`，二者并存）：

1. **加载 lib 模块**：经 `_draft.py` loader 从 pypto-lib 读入 `prefill_tq` / `decode_tq` / `turboquant_kv`，把 `prefill_fwd_tq` / `decode_fwd_tq` 绑定到 `qwen3_l3_dispatch`。
2. **形状校验**（`_validate_tq_shape` + `_validate_supported_shape`）—— 以下都是 kernel **编译期写死的常量**，运行时改值必须重编 kernel：
   - `max_batch_size` == `BATCH`：decode 用 `BATCH_TILE` 循环 + `[BATCH × TOTAL_Q_GROUPS × Q_HEAD_PAD, …]` 等静态 buffer，batch 直接出现在静态 shape 里；
   - `num_hidden_layers` == `NUM_LAYERS`：层数循环上界虽取自权重动态 dim，但 cache 按 num_layers 等分寻址（见 4.1.2），层数不一致会破坏 `layer_cache_base` 的等分，故强制匹配；
   - padded vocab == `VOCAB` 且 `vocab_size` == `REAL_VOCAB`：`lm_head_weight` 为 `[VOCAB, HIDDEN]`、输出 `[batch, VOCAB]`，VOCAB 是 padded 后的编译期常量；REAL_VOCAB 用于 padded-token 的有效 token masking；
   - `page_size` == 128（`BLOCK_SIZE`）：attention 按 `BLOCK_SIZE=128` 分块，page_size 必须对齐（此约束 FP/TQ 共用）。
3. **构造 `rot_matrices`**（`_build_tq_rot_matrices`）：

   ```python
   torch.manual_seed(42)
   rot = []
   for _ in range(num_layers):
       q, _ = torch.linalg.qr(torch.randn(head_dim, head_dim))   # 裸 qr，不做列符号归一化
       rot.append(q)
   rot_matrices = torch.cat(rot, dim=0).to(torch.bfloat16).contiguous()   # [num_layers*head_dim, head_dim]
   ```

   seed=42 与 lib decode draft 的 golden `init_rot_matrices` 一致，保证 serving 喂给 kernel 的旋转矩阵与参考实现可对齐。**注意：早期文档里的 `seed = 42 + layer*1000` 与 `Q = Q * sign(diag(R))` 方案已废弃**（见坑 4）。

4. **构造 `tq_codebook`**（`_build_tq_codebook`）：调 `turboquant_kv.solve_lloyd_max(head_dim, 4)`，取 centroids 成 `[1, 16]` FP32。
5. **静态 rope 表**：prefill TQ 声明了静态 `[MAX_SEQ=4096, HEAD_DIM]` 的 rope 表（`tq_prefill_rope_cos/sin`）；decode 用动态 `[max_seq, HEAD_DIM]` 的 `rope_cos/sin`。
6. **`supports_device_* = not tq_mode`**：TQ decode 返回 **raw logits**（没有融合的设备端采样/embedding 查表），所以设备端 greedy sampling 关闭，由 host 对 logits 做 argmax/sample。

#### 4.1.4 运行期 kernel args（`npu_runner.py`）

- **`_kv_bytes_per_page`**（TQ 感知，替代了旧的多处内联拷贝）：

  ```python
  rows_per_page = num_layers * num_kv_heads * page_size
  # TQ: 每行 head_dim//2 字节 nibble index + 4 字节 FP32 scale，K+V 各一份
  tq_bytes  = rows_per_page * 2 * (head_dim // 2 + 4)
  fp_bytes  = rows_per_page * 2 * head_dim * dtype_bytes
  ```

- **`_prefill_kernel_args` / `_decode_kernel_args`** 按 `_tq_mode` 分派两套签名（均为 **26 参数**）。TQ 顺序与 FP 不同：
  - **无** `chunk_lens/chunk_offsets`（FP prefill 才有）；
  - TQ **prefill/decode 都以 `hidden_states`（embedding，BF16）为第一参**；FP 则以 `token_ids` 为输入（FP decode 还有 `embed_weight/sampled_ids_in/sampled_ids_out/next_hidden`）；
  - `seq_lens` 在 prefill 中位于 pos 1；
  - 中段是 `quant_k/v_cache, quant_k/v_scales, rot_matrices, tq_codebook`；
  - 尾部是 `wo, post_rms_weight, w_gate, w_up, w_down, final_norm_weight, lm_head_weight, logits`。

**TQ 26 参数完整顺序**（`pl.Out` 的 `out` 计入第 26；host wrapper / dummy_args / runtime kernel_args 三处必须一致，提交时已做 4-artifact 对齐）：

| # | prefill `qwen3_prefill_tq_host` | decode `qwen3_decode_tq_host` |
|---|---|---|
| 1  | hidden_states | hidden_states |
| 2  | **seq_lens** | input_rms_weight |
| 3  | input_rms_weight | wq |
| 4  | wq | wk |
| 5  | wk | wv |
| 6  | wv | q_norm_weight |
| 7  | q_norm_weight | k_norm_weight |
| 8  | k_norm_weight | **seq_lens** |
| 9  | rope_cos（静态 [4096,hd]） | block_table |
| 10 | rope_sin（静态 [4096,hd]） | slot_mapping |
| 11 | block_table | rope_cos（动态 [max_seq,hd]） |
| 12 | slot_mapping | rope_sin（动态 [max_seq,hd]） |
| 13 | quant_k_cache | quant_k_cache |
| 14 | quant_v_cache | quant_v_cache |
| 15 | quant_k_scales | quant_k_scales |
| 16 | quant_v_scales | quant_v_scales |
| 17 | rot_matrices | rot_matrices |
| 18 | tq_codebook | tq_codebook |
| 19 | wo | wo |
| 20 | post_rms_weight | post_rms_weight |
| 21 | w_gate | w_gate |
| 22 | w_up | w_up |
| 23 | w_down | w_down |
| 24 | final_norm_weight | final_norm_weight |
| 25 | lm_head_weight | lm_head_weight |
| 26 | out（logits） | out（logits） |

两路差异：① `seq_lens` prefill 在 #2、decode 在 #8；② prefill rope 是静态 `[MAX_SEQ=4096, head_dim]`（runner 用 `tq_prefill_rope_cos/sin`），decode rope 是动态 `[max_seq, head_dim]`（runner 用 `rope_cos/sin`）；③ `block_table/slot_mapping` 在 prefill 排在 rope 之后、decode 排在 rope 之前。FP 路径另多 `chunk_lens/chunk_offsets`（prefill）与 `embed_weight/sampled_ids_in/sampled_ids_out/next_hidden`（decode），TQ 全部砍掉。

TQ 还会额外上传 4 个静态张量 `rot_matrices / tq_codebook / tq_prefill_rope_cos / tq_prefill_rope_sin`。

- **decode 输入缓冲**：TQ decode 第一参是 hidden_states，runner 专门分配了 `decode_hidden_buffer`；token_ids 缓冲保留但 TQ 不用（保持静态上传路径与 FP 一致）。

#### 4.1.5 Host 包装（`qwen3_l3_dispatch.py`）

`qwen3_prefill_tq_host` / `qwen3_decode_tq_host` 是 26 参数的 `@pl.jit.host` 函数，按 TQ 签名顺序把参数原样转发给 lib 的 `prefill_fwd_tq` / `decode_fwd_tq`。host wrapper、dummy_args、runtime kernel_args 三者顺序必须一致（已在 4-artifact 对齐中验证）。

### 4.2 Kernel 层（lib 算子）

#### 4.2.0 文件与加载

| 文件 | 顶层算子 | 说明 |
|------|---------|------|
| `turboquant_kv.py` | `turboquant_kv_quantize` / `turboquant_kv_dequant_chunk`（均 `@pl.jit.inline`）| 共享量化/反量化，被 prefill 与 decode 复用 |
| `qwen3_14b_prefill_tq_draft.py` | `prefill_fwd_tq`（`@pl.jit`）| 完整 prefill forward，量化写 cache、attention 反量化读 cache |
| `qwen3_14b_decode_tq_draft.py` | `decode_fwd_tq`（`@pl.jit`）| 完整 decode forward，既量化新 token、又反量化读历史 |

#### 4.2.1 关键常量

来自 `config.py` 与各 draft 文件：

| 常量 | 值 | 含义 |
|------|----|------|
| `NUM_HEADS` | 40 | Q 头数 |
| `NUM_KV_HEADS` | 8 | KV 头数（GQA）|
| `HEAD_DIM` | 128 | 每头维度 |
| `HALF_DIM` | 64 | `HEAD_DIM//2`，RoPE 半维 / nibble-packed 每行字节数 |
| `KV_HIDDEN` | 1024 | `NUM_KV_HEADS × HEAD_DIM` |
| `MAX_SEQ` | 4096 | prefill TQ 静态 rope 表长度（曾为 128 draft 占位，长 prompt >128 会 OOB rope → garbage）|
| `EPS` | 1e-6 | 数值稳定 |
| `N_LEVELS` | 16 | 4-bit → 16 级 |
| `TOK_TILE` | 16 | prefill token 块 |
| `SEQ_TILE` / `BLOCK_SIZE` | 128 | attention 序列块 / page_size |
| `CMP_TILE` / `CMP_TILE_SV` | 64 | 融合反量化块（SV 因 Vec buffer 更小）|
| `CMP_CHUNK` | 32 | gather 子块（32 行 × 1B = 32 字节对齐）|

#### 4.2.2 码本求解（`turboquant_kv.solve_lloyd_max`）

模块加载时算一次：

```python
_lm_centroids, _lm_boundaries = solve_lloyd_max(HEAD_DIM, bits=4)
_b0.._b14 = [float(x) for x in _lm_boundaries]   # 15 个标量边界常量
```

这 15 个边界常量会被编译进量化算子。serving 端 `_build_tq_codebook` 也调同一个函数取 centroids 成 `[1,16]`。

#### 4.2.3 量化算子 `turboquant_kv_quantize()`（`@pl.jit.inline`）

对每个 KV head、批处理 `TOK_TILE=16` 个 token（decode 时 pad 到 16 只消费 row 0），4 个 scope：

**Scope A — K RoPE + L2 范数 + 归一化**
```
k_lo, k_hi = split(k_proj)
rot_lo = k_lo*cos_lo − k_hi*sin_lo
rot_hi = k_hi*cos_hi + k_lo*sin_hi
γ = sqrt(row_sum(rot²) + EPS)        ← 逐行 pl.write 存为 scale（必须捕获返回值，见坑 1/2）
k̂ = rot / γ                           ← 归一化到单位球
```

**Scope B — K 旋转 + Lloyd-Max 量化 + nibble-pack**
```
k_rot = k̂ @ rot_matrix               ← 随机正交旋转（rot_matrix 作为 kernel 输入按层 slice）
k_idx = Σ_{i=0..14} cmp(k_rot, b_i, cmp_type=5)   ← 15 次 GE 累加 → index ∈ [0,15]
                                         ← 必须用标量 b_i 比较（见坑 8）
# nibble-pack（half/half 布局）：byte c = idx[c+HALF]*16 + idx[c]
# 用 FP32 算术（mul/add），不用 shls/and_/or_（tile-only，见坑 6）
k_packed_u8 = cast(cast(cast(k_packed, INT32, trunc), FP16, round), UINT8, trunc)
quant_k_temp ← k_packed_u8           ← [TOK_TILE, KV_HIDDEN//2]
```

> cast 链 `FP32 → INT32(trunc) → FP16(round) → UINT8(trunc)` 是 pypto 的 4 字节→1 字节 cast workaround。

**Scope C/D — V**：同 K，但 V **不做 RoPE**（直接 L2 范数 + 归一化 + 旋转 + 量化）。

输出：`quant_k_temp / quant_v_temp`（UINT8 nibble-packed）+ `k_scales_buf / v_scales_buf`（FP32，每 token 每 KV head 一个 γ）。

#### 4.2.4 反量化算子 `turboquant_kv_dequant_chunk()`（`@pl.jit.inline`）

反量化一个 `CMP_CHUNK=32` 行的块。**关键：lo/hi 两半从头到尾分开处理，绝不 concat/assemble gather 结果**（见坑 7）：

```python
# 1. Unpack nibble（half/half）：UINT8 → FP16 → FP32，lo = fmods(16)，hi = div(16) trunc
idx_fp32 = cast(cast(quant_indices, FP16), FP32)
lo_idx = cast(fmods(idx_fp32, 16.0), INT32, trunc)     # 0..15
hi_idx = cast(div(idx_fp32, 16.0),  INT32, trunc)      # 0..15
centroids_lo = gather(tq_codebook, dim=-1, index=lo_idx)   # [CMP_CHUNK, HALF_DIM]
centroids_hi = gather(tq_codebook, dim=-1, index=hi_idx)

# 2. 重新归一化到单位球（||dec||² = Σlo² + Σhi²）+ 还原 L2 范数（旋转域）
dec_sq   = row_sum(lo²) + row_sum(hi²)
inv_norm = rsqrt(dec_sq + EPS)
lo_scaled = row_expand_mul(row_expand_mul(centroids_lo, inv_norm), quant_scales)
hi_scaled = row_expand_mul(row_expand_mul(centroids_hi, inv_norm), quant_scales)

# 3. 逆旋转：dec @ rot^T = lo @ rot_lo^T + hi @ rot_hi^T（分开 matmul 再相加）→ BF16
dec_unrot = matmul(cast(lo_scaled, BF16), rot_lo, b_trans=True, out_dtype=FP32)
         + matmul(cast(hi_scaled, BF16), rot_hi, b_trans=True, out_dtype=FP32)
out_bf16 = assemble(out_bf16, cast(dec_unrot, BF16), [0, 0])
```

**调用约定**：调用方必须把它包在 `pl.at` scope 里，自行 slice 出一个 `CMP_CHUNK` 的 packed index + scale，创建 BF16 输出 buffer，再把结果 assemble 进更大的 buffer。

#### 4.2.5 Prefill pipeline（`qwen3_14b_prefill_tq_draft.py`）

顶层 `prefill_fwd_tq (@pl.jit)`：

1. **码本展开**：`tq_codebook [1,16]` → `[CMP_CHUNK, 16]`（`col_expand_mul`），所有层共用一次。
2. **逐层** `prefill_layer_tq (@pl.jit.inline)`，按 token 块 `TOK_TILE=16` 推进：
   - **Scope 1**：input RMSNorm → Q/K/V projection → Q/K per-head RMSNorm。
   - **Scope 2a**：`turboquant_kv_quantize()` —— K/V RoPE（V 无）+ L2 范数 + 旋转 + 量化 + nibble-pack。
   - **Scope 2b**（逐 token）：
     - **scatter** 量化结果进分页 cache（`quant_k_cache + quant_k_scales`，V 同；nibble-packed，每 head `HALF_DIM` 宽）；
     - **Q RoPE**（Q 保持原空间，**不**乘旋转矩阵）；逐头处理；
     - **QK 反量化+matmul**：分块调 `turboquant_kv_dequant_chunk` 把 K 写进 BF16 **GM buffer**（`k_bf16_buf`，坑 3），再 `pl.slice` 做 `Q @ K^T`；
     - **online softmax** 累积；
     - **SV 反量化+matmul**：同样反量化 V 到 GM buffer，乘 softmax 权重；
     - **ctx = oi/li**：K/V 已反量化+逆旋转回原空间，所以 ctx 也在原空间。
   - **Scope 3**：output projection + residual + post RMSNorm + SwiGLU MLP + residual。
3. gather last token → `rms_lm_head` → 输出 `[batch, vocab]` FP32 logits。

> **Q 预旋转已禁用**：Q 只走 RoPE、不乘 `rot_matrix`；只有 attention 输出需要逆旋转。这与"纯 PolarQuant、不用 QJL"的生产策略一致。

#### 4.2.6 Decode pipeline（`qwen3_14b_decode_tq_draft.py`）

顶层 `decode_fwd_tq (@pl.jit)` → `decode_layer_tq (@pl.jit.inline)`。Decode **既量化新 token、又从 cache 反量化读历史**：

1. **码本展开** + copy hidden 到 padded `[BATCH, HIDDEN]`。
2. **Scope 1**：RMSNorm + Q/K/V projection + Q/K per-head norm（`qk_norm`）。
3. **Scope 2**（逐 batch）：
   - **新 token 量化**：把单个新 token 的 K/V pad 成 `[16, KV_HIDDEN]`（只填 row 0，1–15 行未初始化），复用 `turboquant_kv_quantize()`，scatter **row 0** 结果进 cache。
   - **Q RoPE**：**逐头 `[1, HEAD_DIM]`** 处理（避免 `[Q_HEAD_BATCH, HEAD_DIM]` 批 slice 破坏前两行的 bug，见坑 5）。
   - **attention 反量化**：从分页 cache 分块 gather 历史 K/V → `turboquant_kv_dequant_chunk`（写入 GM BF16 buffer）→ QK/SV matmul → online softmax → `ctx = oi/li`。
4. **Scope 3**：output projection + residual + post RMSNorm + SwiGLU MLP（用 `pl.spmd` + `UP_DOWN` split）+ residual。
5. 最终 `rms_lm_head` → 输出 `[batch, vocab]` FP32 logits。

#### 4.2.7 旋转矩阵 + 码本如何进入 kernel

- `rot_matrices`：host 端 `[num_layers*head_dim, head_dim]` BF16；kernel 内 `rot_slice = pl.slice(rot_matrices, [HEAD_DIM, HEAD_DIM], [layer_idx*HEAD_DIM, 0])` 按层切。**旋转矩阵是 kernel 输入，kernel 内不再独立生成**，所以 host 与 kernel 天然共用同一份（见坑 4）。
- `tq_codebook`：host 端 `[1, 16]` FP32（`solve_lloyd_max` 的 centroid）；kernel 内先 `col_expand_mul` 成 `[CMP_CHUNK, 16]` 再 gather。

### 4.3 实现与论文的差异

第二章按论文原貌讲原理；本仓库的落地实现做了以下简化/取舍（均为有意的工程选择，非缺陷）：

**① 码本分布：高斯近似代替 Beta。** 论文 Lemma 1 的严格分布是球面坐标的 Beta `f_X ∝ (1−x²)^{(d−3)/2}`；`solve_lloyd_max` 直接用 `N(0,1/d)` 高斯求码本。d=128 足够大，Beta≈Gauss，两者数值几乎重合（论文亦在"中等高维 f_X 近似高斯"下给出闭式 centroid）。

**② 无 QJL：K/V 统一纯 PolarQuant（4-bit）。** 论文为保内积无偏用 `Q_prod` = PolarQuant(b−1) + QJL(1bit)；实现 K/V 都用纯 PolarQuant 4-bit，接受其内积 bias。权衡：4-bit 下 PolarQuant 的 MSE distortion ≈ 0.009（见 2.5），内积 bias 足够小；而 QJL 的 (π/2) 方差会被 softmax 直接放大成 attention 噪声，得不偿失。（`qwen3_14b_decode_tq_draft.py` 顶层签名里残留的 "QJL" 注释是早期实验痕迹，实际无 QJL 张量传入。）

**③ 固定 4-bit，无 outlier / 非整数 bit。** 论文支持 3.5/2.5 bit 的 mixed-precision（outlier 通道给更高 bit）；实现固定 4-bit 均匀，未做通道差异化。`KvQuantConfig` 的 `key_bits / value_bits / protected_layers / protected_bits / residual_window` 均为预留字段，当前无代码引用（见 4.1.1）。

**④ Q 不旋转（attention 落地的等价化简）。** 论文是通用 VQ，不涉及 attention；实现里 dequant 已含 `R^T`（逆旋转，K/V 回到原空间），故 Q 只走 RoPE、不乘 `R`，attention 输出 ctx 自然在原空间 —— 即"旋转只作用于被量化的 K/V，Q 不参与"。

---

## 五、当前端到端 TurboQuant 流程

### 5.1 启用方式

- **NPU**：`examples/model/qwen3_14b/npu_generate.py --tq`（`--tq` → `tq_mode=True` → `KvQuantConfig(enabled=True)`）。
- **serving CLI**：`pypto-serving --model <dir> --tq ...`（`cli/main.py` 把 `--tq` 翻成 `KvQuantConfig(enabled=True)` 注入 `RuntimeConfig`）。

`args.tq_mode` 经**两条独立路径**下发，必须同步为真，否则会出现「FP cache 配 TQ kernel」的错配：

- **`RuntimeConfig.kv_quant_config = KvQuantConfig(enabled=True)`**（`cli/main.py`）→ runner 据此在 `init_kv_cache` 分配量化 cache（4 个 `quant_*` / `*_scales` 池）；
- **`executor_kwargs["tq_mode"] = True`** → `NpuExecutor(tq_mode=True)` 据此走 `_compile_tq_kernels` 编译 TQ kernel、并令 `supports_device_*=False`（host 采样）。

`examples/model/qwen3_14b/npu_generate.py` 同样两路（`tq_mode=args.tq_mode` 传 executor、`kv_quant_config=KvQuantConfig(enabled=True) if args.tq_mode else None` 传 RuntimeConfig）。

### 5.2 端到端调用链

```
engine.generate_result()
  └─ executor.run_prefill() / run_decode()        (runner)
       └─ _run_l2_program(compiled.prefill/decode, <26 args>)
            └─ NPU kernel: prefill_fwd_tq / decode_fwd_tq
                 ├─ turboquant_kv_quantize        (写量化 cache)
                 └─ turboquant_kv_dequant_chunk   (attention 读量化 cache)
       └─ [TQ] host 对 raw logits argmax/sample   (supports_device_*=False)
```

**编译期**（`npu_executor.py`）准备 TQ artifacts：旋转矩阵（`manual_seed(42)`+裸`qr`+`cat`）、码本（`solve_lloyd_max`）、静态 prefill rope 表、形状校验。

**运行期**（`npu_runner.py`）按 `_tq_mode` 分派两套 26 参数签名，把 `hidden_states`、量化 cache/scales、`rot_matrices`、`tq_codebook`、权重、logits 按序排布。

### 5.3 数据流图

```
hidden_states (BF16, embedding)                       ← TQ 第一参（FP 用 token_ids）
    │
    ├── RMSNorm → Q_proj → per-head norm → Q RoPE (原空间) ──→ Attention (Q 侧)
    │                                                            │
    ├── RMSNorm → K_proj ──┐                                    │
    │                      ├── RoPE + L2 范数 + 归一化            │
    ├── RMSNorm → V_proj ──┘   + 随机旋转                        │
    │                      │                                    │
    │          ┌───────────┘                                    │
    │          ▼                                                ▼
    │    Lloyd-Max 量化 → nibble-pack → quant_k/v_cache (UINT8, head_dim//2 B/行)
    │          │              + scales (FP32 γ, 1 个/行)
    │          │                  │
    │          │  Attention 反量化 ◄─────┘
    │          │  unpack → gather(codebook) → 归一化单位球 → ×scale → 逆旋转 (half/half 分离)
    │          │                  │
    │          └──────────────────┘
    │                     │
    │                attn_row (BF16, 原空间)
    │                     │
    ├── out_proj + residual
    ├── post RMSNorm
    ├── SwiGLU MLP + residual
    ▼
   next_hidden (BF16)        quant_k/v_cache 已写好供 decode 使用
   ...
   final RMSNorm + LM head → logits (FP32) → host 采样
```

### 5.4 内存布局与压缩比

每页字节数（`_kv_bytes_per_page`）：

```
rows_per_page = num_layers × num_kv_heads × page_size
FP : rows_per_page × 2 × head_dim × dtype_bytes                # BF16: 每行 256 B
TQ : rows_per_page × 2 × (head_dim//2 + 4)                     # 每行 64 B nibble + 4 B scale = 68 B
```

以 `head_dim=128` 为例，单行 KV：BF16 256 B → TQ 68 B，**约 3.8× 压缩**（含 per-row FP32 scale）。

### 5.5 TQ 与 FP 路径差异对照

| 维度 | FP | TQ |
|------|----|----|
| 启用 | 默认 | `--tq` / `kv_quant_config.enabled` |
| prefill/decode 输入 | `token_ids`（kernel 内 embed）| `hidden_states`（embedding）|
| KV cache | `key_pages/value_pages`（BF16）| `quant_k/v_pages`（UINT8 nibble）+ `k/v_scales_pages`（FP32）|
| prefill chunk | 带 `chunk_lens/chunk_offsets` | 无 |
| TQ 专属静态量 | — | `rot_matrices`、`tq_codebook`、prefill 静态 rope 表 |
| 采样 | 设备端 greedy（`supports_device_*=True`）| host 端对 raw logits 采样（`supports_device_*=False`）|
| kernel 参数数 | 25（prefill）/ 26（decode）| **26 / 26** |

---

## 六、关键坑（开发教训）

这些坑定义了当前代码的写法，开发时务必遵守。

### 坑 1：`pl.write` 不捕获返回值 → 被 DCE 删掉（静默写零）

```python
buf = pl.write(buf, [r, c], val)   # ✅ 正确：必须捕获返回值
pl.write(buf, [r, c], val)         # ❌ 被 dead-code-eliminate，buffer 保持全 0
```

写 scale 时（`turboquant_kv.py` 里 `k_scales_buf` / `quant_k_scales` 的逐行写）必须捕获。

### 坑 2：`[TOK_TILE, 1]` 窄列 `pl.assemble` 只写第 0 行

`pl.reshape(row_sum, [TOK_TILE, 1])` 得到的 ColMajor 张量，`pl.assemble` 进 RowMajor buffer 时只填第 0 行。**workaround**：flatten 成 `[TOK_TILE]` 再逐行 `pl.write`。

### 坑 3：Ascend BF16 matmul 输入 layout 不匹配

**现象**：`pl.matmul(q_padded, k_bf16, b_trans=True)` 输出垃圾，但 Q 和 K 各自 dump 都对（cos≈1.0），离线算 `Q@K^T` 也对不上 kernel 实际输出（cos≈0）。

**根因**：`q_padded` 是 GM-slice 的 BF16（row-major 内存布局，来自 `pl.slice`），而反量化临时张量是 `pl.cast(FP32→BF16)` 出来的 tile（register/cube 布局）。Ascend cube 引擎在两个输入内部 layout 不一致时会算错。

**修复**：镜像 FP prefill 的写法 —— 把反量化后的结果 assemble 到一个 **BF16 GM buffer**（`k_bf16_buf` / `v_tile_full`，在 Q-group scope 外创建），在**单独的 `pl.at` scope** 里分块 assemble，再 `pl.slice` 出来做 matmul。这样两个 matmul 输入都是 GM-slice BF16（同 layout）：

```python
k_bf16_buf = pl.create_tensor([SEQ_TILE, HEAD_DIM], dtype=pl.BF16)   # Q-group scope 外
with pl.at(level=pl.Level.CORE_GROUP, name_hint="qk_dequant"):
    for k_sub in pl.range(SEQ_TILE // CMP_CHUNK):
        chunk_out = pl.create_tensor([CMP_CHUNK, HEAD_DIM], dtype=pl.BF16)
        turboquant_kv_dequant_chunk(k_indices, k_scales_sub, tq_codebook, rot_matrix, chunk_out)
        k_bf16_buf = pl.assemble(k_bf16_buf, chunk_out, [k_sub*CMP_CHUNK, 0])
# matmul 时两边都是 GM-slice BF16
k_tile = pl.slice(k_bf16_buf, [SEQ_TILE, HEAD_DIM], [0, 0])
raw_scores = pl.matmul(q_padded, k_tile, b_trans=True, out_dtype=pl.FP32)
```

prefill 与 decode 都已应用此修复。

### 坑 4：旋转矩阵在 host/kernel 间的一致性（结论已更新）

**当前架构**：`rot_matrices` 由 host 端 `_build_tq_rot_matrices` 用 `torch.manual_seed(42)` + 裸 `torch.linalg.qr(torch.randn(...))` + `torch.cat` 生成，作为 kernel **输入参数**传入；kernel 内 `pl.slice(rot_matrices, ...)` 按层切。因此 host 与 kernel **天然共用同一份张量**，不存在两端分别生成导致的不一致。

**废弃方案**：早期文档里的两点修复 —— `seed = 42 + layer*1000`、`Q = Q * sign(diag(R))` —— 在当前代码中**均不存在**。它们解决的是"NPU/CPU 两端各自生成旋转矩阵、种子/列符号不一致"的旧问题；现在旋转矩阵只生成一次（host）再传入，问题天然消失。

**仍需遵守**：host 端构造方式（`manual_seed(42)` + 裸 `qr` + `cat` 成 `[num_layers*head_dim, head_dim]`）必须与任何 golden 参考实现一致 —— serving 用 seed=42，与 lib decode draft 的 `init_rot_matrices`（seed=42）对齐；prefill draft 的 golden 自测用 seed=0（各 draft 测试自洽即可，与 serving 无关，因为旋转矩阵只是 kernel 的输入）。

### 坑 5：Decode Q RoPE 批 slice 破坏前两行

**现象**：decode 的 Q 头 0–1 attention 分数异常；`all_q_padded` 头 0–1 cos 偏低，其余正常。

**根因**：把多个 Q head 当 `[Q_HEAD_BATCH, HEAD_DIM]` 批处理，后续 `pl.slice` 会破坏前两行。

**修复**：逐头 `[1, HEAD_DIM]` 处理（`scatter_q_rope` scope 里 `for qi in pl.range(Q_HEAD_BATCH)`，匹配 prefill 的写法）。

### 坑 6：nibble-pack/unpack 必须用算术，不能用位运算

`pl.shls / pl.and_ / pl.or_` 是 **tile-only** 算子，拒绝作用在 GM-slice 张量上。所以 nibble-pack（`byte = hi*16 + lo`）和 unpack（`lo = fmods(16)`、`hi = div(16)`）全部用**统一算术**（`mul/add/div/fmods`）实现：

- pack：`k_packed = add(mul(k_hi, 16.0), k_lo)`（FP32，16=2⁴ 精确）；
- 再走 cast 链 `FP32 → INT32(trunc) → FP16(round) → UINT8(trunc)`（pypto 4 字节→1 字节 workaround）；
- unpack：`UINT8 → FP16 → FP32`，`lo = fmods(idx, 16.0)`，`hi = div(idx, 16.0)`（trunc，因 16=2⁴ 在 FP 下整除精确）。

### 坑 7：反量化 lo/hi 两半不可 concat

反量化时 lo/hi 两半的 gather 结果**从头到尾保持分离**，不能 concat/assemble 成一个 `[CMP_CHUNK, HEAD_DIM]` 再统一处理。

**根因**：codegen 的 `tmov` 拒绝 assemble gather 子-tile；concat 会让 runtime 死锁。

**依据**（线性可分）：`||dec||² = Σlo² + Σhi²`；`dec @ rot^T = lo @ rot_lo^T + hi @ rot_hi^T`。所以 renorm、scale、unrotate 都能拆成两半分别做，最后把两个 matmul 结果相加即可。

### 坑 8：Lloyd-Max 边界比较必须用标量

量化 index 的 15 次 `pl.cmp(k_rot, b_i, cmp_type=5)` 累加，右值 `b_i` **必须是标量常量**（`_b0.._b14`），不能用 `pl.full(...)` 构造的同形 tile。

**根因**：tile-vs-scalar 比较 lowers 到 `TCMPS`，CPU-sim 实现正确；tile-vs-tile 比较 lowers 到 `TCMP`，其 CPU-sim 无法建模 FP32-src → UINT8-mask-dst，在 `a2a3sim` 上编译失败。两者数值等价，设备端都正确，但 sim 路径只接受标量形式。

---

## 七、验证与调试

### 7.1 Golden 测试

各 draft 文件底部带 golden 测试（FP forward 为参考），容差 `rtol = atol = 5e-3`：

- **prefill**：逐元素比对。
- **decode**：用 **pass-rate 比对**（`make_pass_rate_compare`，默认阈值 `--pass-rate 0.98`），即 ≥98% 的 `out` 元素满足 atol/rtol 即通过，用于容忍多层 BF16 decode 的 1–2 ULP 长尾。

运行：
```bash
python models/qwen3/14b/qwen3_14b_prefill_tq_draft.py -p a2a3 -d 0
python models/qwen3/14b/qwen3_14b_decode_tq_draft.py -p a2a3 -d 0
```

### 7.2 调试方法论（精度发散时的升级阶梯）

1. **layer 0、首步 decode**：两者输入 token embedding 相同 → 差异必在 KV cache 或 attention。dump `quant_k`、`hidden`、`attn_out`、`scores`。
2. **prefill 验证**：先确认 prefill `quant_k`、`hidden` 正确，再进 decode。
3. **K 路径分段**：dump `k_proj → k_normed → k_rope → k_rot → quant_k → k_dequant`，用 `cos(calc, actual)` 定位断点。
4. **Q 路径验证**：对比 `q_proj_norm`、`all_q_padded`，检查 RoPE assembly。
5. **scores 直接对比**：`cos(NPU_scores, CPU_scores)` 隔离 attention 计算。

### 7.3 内部值 dump

定位"算子内部某个中间值"的正确性，用 **`kernel-internal-dump`** skill（`pl.Out` 机制）。要点：

- 快照**必须**在 `with pl.at(...)` scope 内部，否则静默产出全零。
- **FP 参考只在 layer 0 / prefill 有效**（layer>0 的输入已被量化污染）；layer>0 用**自洽无 FP 测试**。
- host 侧反量化 dump **不是** kernel 输出，不能当作 kernel 正确性证据。
- attention 分解：`ctx = oi/li`，其中 `li` 只依赖 scores，所以 **li 崩塌**（FP 与 TQ 间 softmax 从尖峰变均匀）⇒ 一定是 **K/score 的 bug**，不是 V。

---

## 八、实现映射表（论文 ↔ pypto）

| 论文步骤 | Python 参考 | pypto kernel |
|---------|------------|--------------|
| L2 范数 + 归一化 | `γ = ‖x‖; x̂ = x/γ` | `k_l2_norm = sqrt(row_sum(k²)+ε); inv_norm = recip(k_l2_norm)` |
| 随机旋转 | `y = R @ x̂` | `k_rot = matmul(k_norm_bf16, rot_matrix)`（rot_matrix 作输入按层 slice）|
| Lloyd-Max 量化 | `searchsorted(boundaries, y)` | 15× `pl.cmp(k_rot, b_i, cmp_type=5)` 累加（标量 b_i）|
| nibble-pack | — | `add(mul(hi,16), lo)` + `FP32→INT32→FP16→UINT8` cast 链 |
| 存 index + scale | `(indices, γ)` | `quant_k_cache`（UINT8 nibble）+ `quant_k_scales`（FP32）|
| 反量化 | `centroids[idx] × γ` | unpack → `gather(codebook)` → 归一化单位球 → ×scale（lo/hi 分离）|
| 逆旋转 | `R^T @ ŷ` | `lo@rot_lo^T + hi@rot_hi^T`（attention context unrotate）|

---

## 附：参考实现与论文

- **论文**：*TurboQuant: Online Vector Quantization with Near-optimal Distortion*（ICLR 2026, arXiv 2504.19874）
- **参考 Python 实现**：`turboquant_plus/turboquant/`（含 `polar_quant.py`、`turboquant.py`、`rotation.py`、`codebook.py`、`kv_cache.py`、`outlier.py`）
