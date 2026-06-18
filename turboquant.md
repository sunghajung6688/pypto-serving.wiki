# TurboQuant 技术文档

> 本文档描述 TurboQuant 的**原理**、在 pypto-serving 中的**算子开发流程**，以及**当前端到端的 TurboQuant 流程**。
> 对应分支：`turboquant`；落地模型：Qwen3-14B（Ascend NPU）。

---

## 目录

- [一、概述](#一概述)
- [二、原理](#二原理)
- [三、代码架构（两层）](#三代码架构两层)
- [四、算子开发流程](#四算子开发流程)
- [五、当前端到端 TurboQuant 流程](#五当前端到端-turboquant-流程)
- [六、已解决的关键坑（开发教训）](#六已解决的关键坑开发教训)
- [七、验证与调试](#七验证与调试)
- [八、实现映射表（论文 ↔ pypto）](#八实现映射表论文--pypto)

---

## 一、概述

**TurboQuant**（ICLR 2026, arXiv 2504.19874）是一种用于 LLM 推理的**在线 KV cache 量化**方法。核心目标：

> 把 KV cache 从 BF16/FP16（~16 bit/值）压缩到 **2–4 bit/值**，且精度损失极小。

关键手段是**随机旋转 + 各坐标独立的最优标量量化**。当前 pypto-serving 中的实现固定为 **4-bit（16 levels）的纯 PolarQuant**，覆盖 Qwen3-14B 的 prefill 与 decode 两条路径。

代码分两层：

| 层 | 位置 | 职责 |
|----|------|------|
| **Serving 层（host）** | `python/core/turboquant/`、`python/core/kv_cache.py` | 配置、旋转矩阵生成、Lloyd-Max 码本、bit-packing、压缩缓存分配、把 artifacts 上传 NPU |
| **Kernel 层（NPU）** | `pypto-lib/models/qwen3/14b/` | 用 pypto DSL 写的真正量化/反量化 JIT 算子，inline 进 prefill/decode forward |

---

## 二、原理

### 2.1 核心思想

一个 d 维向量 x，经过**随机正交旋转矩阵 R**（Haar 分布）后，每个坐标变成 i.i.d.、近似服从 `N(0, 1/d)` 的分布（d 较大时，由球面均匀分布的投影给出）。

既然旋转后**每个坐标的分布已知且独立**，就可以对每个坐标**单独**做最优标量量化，而不需要复杂的向量量化（VQ）搜索。这把“对整向量量化”降维成了“对一堆 i.i.d. 标量量化”，极大地简化了硬件实现。

整条流程还要单独把向量的 **L2 范数 γ 提取出来存成 1 个 FP32**，只对**归一化后的单位向量**做旋转与量化。反量化时再还原范数。

### 2.2 算法 1：PolarQuant（MSE 最优 —— 生产实际使用的就是这个）

**量化**：

```
x ∈ R^d
  → 提取 L2 范数: γ = ‖x‖，归一化 x̂ = x/γ          ← γ 单独存为 1 个 FP32 scale
  → 随机旋转:     y = R @ x̂                         ← R: Haar 正交矩阵
  → 标量量化:     idx[j] = argmin_k |y[j] − c[k]|   ← Lloyd-Max 码本 c[0..15]
  → 存储:         (indices ∈ [0,15], γ)             ← 4 bit/坐标 + 1 个 FP32 范数
```

**反量化**：

```
ŷ = centroids[idx]            ← 查码本
ŷ = ŷ / ‖ŷ‖                   ← 关键：重新归一化回单位球（范数校正）
x̂ = (R^T @ ŷ) · γ             ← 逆旋转 + 还原范数
```

> 反量化时的 **“重新归一化到单位球”** 是 PolarQuant 精度的关键一步：量化会破坏单位长度，反量化时必须先把每个向量的长度拉回 1，再做逆旋转。

### 2.3 算法 2：完整 TurboQuant（内积最优 = Alg1 + QJL）—— 未上生产

完整 TurboQuant 是两段式：**(b−1) bit PolarQuant + 1 bit QJL = b bit 总和**。

- Stage 1：PolarQuant（b−1 bit）→ MSE 最优重建 `x_mse`，残差 `r = x − x_mse`
- Stage 2：QJL（1 bit）对残差做符号投影，保证**内积无偏**：
  ```
  signs = sign(S @ r),  S: 正交投影矩阵
  重建:  r̂ = √(π/2)/√d · ‖r‖ · S^T · signs
  ```

QJL 性质（S 正交）：内积无偏 `E[⟨x̂,y⟩] = ⟨x,y⟩`，但方差被放大 π/2，MMSE 收缩因子 `α* = 2/π ≈ 0.6366`。

> **QJL 当前没有上生产。** 原因：softmax 会把 QJL 放大的方差直接转成 attention 噪声。llama.cpp 的生产 fork 和本仓库的 pypto kernel 都只用**纯 PolarQuant（算法 1）**。

### 2.4 K 与 V 的压缩策略

| Cache | 算法 | 理由 |
|-------|------|------|
| K cache | PolarQuant | 保**内积**（attention 分数 `Q@K^T`）|
| V cache | PolarQuant (MSE) | 保 **MSE**（`softmax·V` 的重建）|

当前实现中 K/V **统一走 PolarQuant**，区别仅在于 K 在量化前多了一步 RoPE。

### 2.5 Lloyd-Max 码本构造（解析法）

旋转后坐标 ~ `N(0, σ²)`，`σ = 1/√d`。最优标量量化器满足 Lloyd-Max 条件，用**解析的高斯 CDF/PDF**迭代求条件期望到收敛：

```
边界:  boundaries[i] = (centroids[i] + centroids[i+1]) / 2
质心:  E[X | a < X < b] = σ · (φ(a/σ) − φ(b/σ)) / (Φ(b/σ) − Φ(a/σ))
       φ = 标准正态 PDF，Φ = CDF
```

迭代收敛后得到 2^bits 个 centroid（升序）和 2^bits−1 个边界。1-bit 有闭式解 `{-√(2/πd), +√(2/πd)}`，2-bit 为 `{±1.51, ±0.453}/√d`。

### 2.6 旋转矩阵

| 类型 | 构造 | apply 成本 |
|------|------|-----------|
| Dense（生产 kernel 用）| `qr(randn)` → Haar 正交 | O(d²) |
| Fast | `D₁ · H · D₂`（±1 对角 + Walsh-Hadamard）| O(d log d) |

pypto kernel 用**每层独立的 dense 正交矩阵**（`rot_matrix`）。论文参考实现（`turboquant_plus/`）生产侧用 Fast 旋转。

### 2.7 非整数 bit / outlier 通道

论文支持非整数 bit（如 2.5-bit、3.5-bit）：把通道拆成 outlier（高 bit）+ normal（低 bit）。**当前 pypto kernel 未实现**，固定 4-bit 均匀。

---

## 三、代码架构（两层）

```
pypto-serving/
├── python/core/
│   ├── types.py                      ← KvQuantConfig
│   ├── kv_cache.py                   ← 压缩缓存分配 + KVCompressor 接入
│   └── turboquant/
│       ├── __init__.py
│       ├── compressor.py             ← 旋转矩阵生成 + bit-packing + KVCompressor（层自适应精度）
│       └── lloyd_max.py              ← 解析 Lloyd-Max 码本（带 lru_cache）
│
└── pypto-lib/models/qwen3/14b/
    ├── config.py                     ← HEAD_DIM/NUM_KV_HEADS/... 常量
    ├── turboquant_kv.py              ← 共享算子：码本 + quantize + dequant_chunk
    ├── qwen3_14b_prefill_tq.py       ← 带 inline TQ 的完整 prefill forward
    └── qwen3_14b_decode_tq.py        ← 带 TQ 的 decode forward
```

| 文件 | 角色 |
|------|------|
| `turboquant/compressor.py` | `generate_rotation_matrix()`、`TurboQuantCompressor`、`KVCompressor`（每层一个压缩器，层自适应精度）、`get_rot_matrices()` 导出上传 |
| `turboquant/lloyd_max.py` | `solve_lloyd_max()` + `LloydMaxCodebook`（按 (d,bits) 缓存）|
| `pypto-lib/.../turboquant_kv.py` | kernel 侧码本求解 + `turboquant_kv_quantize()` + `turboquant_kv_dequant_chunk()` |

---

## 四、算子开发流程

### 4.1 Serving 层

#### 4.1.1 配置：`KvQuantConfig`（`python/core/types.py`）

```python
@dataclass
class KvQuantConfig:
    enabled: bool = False
    key_bits: int = 4
    value_bits: int = 4
    residual_window: int = 128     # QJL 残差窗口（当前未启用）
    protected_layers: int = 0       # 首尾受保护层数
    protected_bits: int = 4         # 受保护层 bit 数
```

#### 4.1.2 旋转矩阵生成（`compressor.py`）

```python
def generate_rotation_matrix(d, seed=42, device="cpu"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn(d, d, generator=gen)
    Q, R = torch.linalg.qr(G)
    diag_sign = torch.sign(torch.diag(R))
    diag_sign[diag_sign == 0] = 1.0
    return (Q * diag_sign.unsqueeze(0)).to(device)
```

两个关键点（都是踩坑后定下的）：

1. **种子方案**：`seed = 42 + layer_idx * 1000`，每层一个独立 `Generator`。早期 NPU 用顺序 `torch.manual_seed(42)`、CPU 用 `seed + layer*1000`，导致 layer 0 之外全部发散。
2. **QR 列符号归一化**：`Q = Q * sign(diag(R))`。原始 `qr` 的列符号不确定，NPU/CPU 即使同种子也会因列翻转产生不同量化 index。

#### 4.1.3 `KVCompressor`（层自适应精度）

每层建一个 `TurboQuantCompressor`：

```python
for layer_idx in range(num_layers):
    is_protected = (layer_idx < config.protected_layers
                    or layer_idx >= num_layers - config.protected_layers)
    eff_key_bits = config.protected_bits if is_protected else config.key_bits
    eff_val_bits = config.protected_bits if is_protected else config.value_bits
    self.key_compressors.append(
        TurboQuantCompressor(head_dim, eff_key_bits, seed=42 + layer_idx*1000, device=device))
    self.val_compressors.append(...)
```

`get_rot_matrices()` 把所有层的旋转矩阵 stack 成 `(num_layers, head_dim, head_dim)` 的 BF16 张量上传 NPU：

```python
def get_rot_matrices(self, device="cpu"):
    return torch.stack([c.Pi for c in self.key_compressors]).bfloat16().to(device)
```

#### 4.1.4 bit-packing 工具（host 侧存储用）

`TurboQuantCompressor._bit_pack / _bit_unpack` 把 UINT8 index 压进 sub-8-bit 字节。**注意：当前 NPU kernel 实际写的是非压缩的 UINT8（每元素 1 字节，值 0–15），bit-packing 是 host 侧预留工具。**

#### 4.1.5 压缩 KV 缓存分配（`python/core/kv_cache.py`）

`_CachePool` 持有 4 个张量：

| 字段 | dtype | shape | 含义 |
|------|-------|-------|------|
| `quant_key_indices` | UINT8 | `[L, max_seq_pages, H_kv, page_size, head_dim]` | K 的 4-bit index（0–15，非压缩，1 字节）|
| `quant_key_norms` | FP32 | `[L, max_seq_pages, H_kv, page_size, 1]` | K 的 L2 范数 γ |
| `quant_val_indices` | UINT8 | 同 K | V 的 4-bit index |
| `quant_val_norms` | FP32 | 同 K | V 的 L2 范数 γ |

其中 `L = num_hidden_layers`，`H_kv = num_key_value_heads`，`page_size` 来自 `RuntimeConfig`。**分页布局（paged）** 与普通 BF16 KV cache 一致，只是把 `[page_size, head_dim]` 的 BF16 换成 `[UINT8 index + FP32 scale]`。

`KVCompressor` 在 `register_model()` 里按 `kv_quant_config.enabled` 实例化并挂在 pool 上。

### 4.2 Kernel 层

#### 4.2.1 关键常量

来自 `config.py` 与 `turboquant_kv.py`：

| 常量 | 值 | 含义 |
|------|----|------|
| `NUM_HEADS` | 40 | Q 头数 |
| `NUM_KV_HEADS` | 8 | KV 头数（GQA）|
| `HEAD_DIM` | 128 | 每头维度 |
| `HALF_DIM` | 64 | RoPE 半维 |
| `KV_HIDDEN` | 1024 | `NUM_KV_HEADS × HEAD_DIM` |
| `EPS` | 1e-6 | 数值稳定 |
| `N_LEVELS` | 16 | 4-bit → 16 级 |
| `TOK_TILE` | 16 | prefill token 块 |
| `SEQ_TILE` / `BLOCK_SIZE` | 128 | attention 序列块 |
| `CMP_TILE` | 64 | 融合反量化块 |
| `CMP_CHUNK` | 32 | gather 子块（32 行 × 1B = 32 字节对齐）|

#### 4.2.2 码本求解（`turboquant_kv.py`）

模块加载时算一次：

```python
_lm_centroids, _lm_boundaries = solve_lloyd_max(HEAD_DIM, bits=4)
_b0.._b14 = [float(x) for x in _lm_boundaries]   # 15 个边界常量
```

这 15 个边界常量会被编译进量化算子。

#### 4.2.3 量化算子 `turboquant_kv_quantize()`（`@pl.jit.inline`）

对每个 KV head、批处理 `TOK_TILE=16` 个 token，4 个 scope：

**Scope A — K RoPE + L2 范数 + 归一化**
```
k_lo, k_hi = split(k_proj)
rot_lo = k_lo*cos_lo − k_hi*sin_lo
rot_hi = k_hi*cos_hi + k_lo*sin_hi
γ = sqrt(row_sum(rot²) + EPS)        ← 存为 scale
k̂ = rot / γ                           ← 归一化到单位球
```

**Scope B — K 旋转 + Lloyd-Max 量化**
```
k_rot = k̂ @ rot_matrix               ← 随机正交旋转
k_idx = Σ_{i=0..14} cmp(k_rot, b_i)   ← 15 次 ≥ 比较，每次命中 +1 → index ∈ [0,15]
# FP32 → INT32(trunc) → FP16(round) → UINT8(trunc)   ← pypto 4字节→1字节 cast 通路
quant_k_temp ← k_idx (UINT8)
```

> “15 次 `pl.cmp(..., cmp_type=5)` 累加”等价于 `searchsorted(boundaries, k_rot)`，是 Lloyd-Max 标量量化在 NPU 上的展开实现。

**Scope C/D — V**：同 K，但 V **不做 RoPE**。

反量化时 cast 链是 4→1 字节的 workaround：`FP32 → INT32(trunc) → FP16(round) → UINT8(trunc)`。

#### 4.2.4 反量化算子 `turboquant_kv_dequant_chunk()`（`@pl.jit.inline`）

反量化一个 `CMP_CHUNK=32` 行的块，与量化严格对称：

```python
# 1. Gather: UINT8 → FP16 → INT32 → gather(codebook) → FP32 centroids
idx_f16 = pl.cast(quant_indices, pl.FP16)
idx_i32 = pl.cast(idx_f16, pl.INT32)
dec     = pl.gather(tq_codebook, dim=-1, index=idx_i32)   # [CMP_CHUNK, HEAD_DIM] FP32

# 2. 重新归一化到单位球 + 还原 L2 范数
dec_unit   = row_expand_mul(dec, rsqrt(row_sum(dec²) + EPS))
dec_scaled = row_expand_mul(dec_unit, quant_scales)

# 3. 逆旋转回原空间 + cast BF16
dec_bf16  = pl.cast(dec_scaled, pl.BF16)
dec_unrot = pl.matmul(dec_bf16, rot_slice, b_trans=True, out_dtype=pl.FP32)
out_bf16  = pl.assemble(out_bf16, pl.cast(dec_unrot, pl.BF16), [0,0])
```

**调用约定**：调用方必须把它包在 `pl.at` scope 里，并自行 slice 出一个 `CMP_CHUNK`、创建 BF16 输出 buffer、把结果 assemble 进更大的 buffer。

#### 4.2.5 Prefill pipeline（`qwen3_14b_prefill_tq.py`）

顶层 `prefill_fwd_tq (@pl.jit)`：

1. **码本展开**：`tq_codebook [1,16]` → `[CMP_CHUNK, 16]`（`pl.col_expand_mul`），所有层共用一次。
2. **逐层** `prefill_layer_tq (@pl.jit.inline)`：
   - **Scope 1**：input RMSNorm → Q/K/V projection → Q/K per-head RMSNorm
   - **Scope 2a**：`turboquant_kv_quantize()` —— K/V RoPE + L2 范数 + 旋转 + 量化
   - **Scope 2b**：
     - **scatter** 量化结果进分页 cache（`quant_k_cache + quant_k_scales`，V 同）
     - **Q RoPE**（Q 保持原空间，**不**乘旋转矩阵）
     - **QK 反量化+matmul**：分块调 `turboquant_kv_dequant_chunk` 把 K 写进 BF16 GM buffer，再 `pl.slice` 做 `Q @ K^T`
     - **online softmax** 累积
     - **SV 反量化+matmul**：同样反量化 V，乘 softmax 权重
     - **ctx 逆旋转**：`ctx @ rot_matrix^T`，因为 K/V 已被反量化+逆旋转回原空间，所以 ctx 也在原空间
   - **Scope 3**：output projection + residual + post RMSNorm + MLP
3. gather last token → `rms_lm_head`

> **Q 预旋转已禁用**：Q 只走 RoPE、不乘 `rot_matrix`；只有 attention 输出需要逆旋转。这与“纯 PolarQuant、不用 QJL”的生产策略一致。

#### 4.2.6 Decode pipeline（`qwen3_14b_decode_tq.py`）

顶层 `decode_fwd_tq (@pl.jit)` → `decode_layer_tq (@pl.jit.inline)`。Decode **既量化新 token、又从 cache 反量化读历史**：

1. **Scope 1**：RMSNorm + Q/K/V projection + per-head norm
2. **新 token 量化**：把单个新 token 的 K/V pad 成 `[16, KV_HIDDEN]`，复用 `turboquant_kv_quantize()`，scatter 第 0 行结果进 cache。
3. **Q RoPE**：**逐头 `[1, HEAD_DIM]`** 处理（避免 `[Q_HEAD_BATCH, HEAD_DIM]` 批 slice 破坏前两行的 bug）。
4. **attention 反量化**：从分页 cache 分块 gather 历史 K/V → `turboquant_kv_dequant_chunk` → QK/SV matmul → online softmax。

#### 4.2.7 旋转矩阵 + 码本如何进入 kernel

- `rot_matrices`：host 端 `(num_layers, head_dim, head_dim)` BF16；kernel 内 `rot_slice = pl.slice(rot_matrices, [HEAD_DIM, HEAD_DIM], [rot_base, 0])` 按层切。
- `tq_codebook`：host 端 `[1, 16]` FP32（`solve_lloyd_max` 的 centroid）；kernel 内先 `col_expand_mul` 成 `[CMP_CHUNK, 16]` 再 gather。

---

## 五、当前端到端 TurboQuant 流程

### 5.1 启用方式

- **NPU**：`examples/model/qwen3_14b/npu_generate.py --tq`（`--tq` → `tq_mode=True`）
- **CPU 参考**：`examples/model/qwen3_14b/cpu_generate.py` 里 `use_tq=True` 构造 `KvQuantConfig(enabled=True, key_bits=4, value_bits=4)`

`tq_mode` 一路传到 executor（`NpuExecutor(tq_mode=...)`），决定编译 TQ kernel 还是 FP kernel，以及是否分配压缩缓存。

### 5.2 端到端调用链

```
engine.generate_result()
  └─ executor.run_prefill() / run_decode()        (runner)
       └─ _run_l2_program(compiled.prefill/decode, <args>)
            └─ NPU kernel: prefill_fwd_tq / decode_fwd_tq
```

**编译期**（`npu_executor.py`）准备 TQ artifacts：

- **旋转矩阵**：按 `seed = 42 + layer*1000` + QR 列符号归一化，逐层生成，stack 成 `(num_layers, head_dim, head_dim)` BF16。
- **码本**：调 `turboquant_kv.solve_lloyd_max(head_dim, bits=4)`，取 centroid 成 `[1, 16]` FP32。

**运行期**（`npu_runner.py`）按 `_tq_mode` 分派两种 kernel 签名：

| 模式 | kernel | 关键入参 |
|------|--------|---------|
| TQ | `prefill_tq` / `decode_tq` | `quant_k_cache, quant_v_cache, quant_k_scales, quant_v_scales, rot_matrices, tq_codebook` + 权重 |
| FP | `prefill` / `decode` | `k_cache, v_cache`（BF16）+ 权重 |

TQ 路径**没有** `chunk_lens/chunk_offsets`（这些是非 TQ 路径的）。

### 5.3 数据流图

```
hidden_states (BF16)
    │
    ├── RMSNorm → Q_proj → Q RoPE (原空间) ──────────→ Attention (Q 侧)
    │                                                      │
    ├── RMSNorm → K_proj ──┐                              │
    │                      ├── RoPE + L2 范数 + 归一化      │
    ├── RMSNorm → V_proj ──┘   + 随机旋转                  │
    │                      │                              │
    │          ┌───────────┘                              │
    │          ▼                                          ▼
    │    Lloyd-Max 量化 → quant_k/v_cache (UINT8)
    │          │              + scales (FP32 γ)
    │          │                  │
    │          │  Attention 反量化 ◄─────┘
    │          │  gather(codebook) → 归一化单位球 → ×scale → 逆旋转
    │          │                  │
    │          └──────────────────┘
    │                     │
    │                attn_row (BF16)
    │                     │
    ├── out_proj + residual
    ├── post RMSNorm
    ├── MLP (gate/up/SiLU/down) + residual
    ▼
   out (BF16)        quant_k/v_cache 写好供 decode 使用
```

### 5.4 内存布局与压缩比

分页压缩缓存（已验证）：

- **indices**：`UINT8`，shape `[L, max_seq_pages, H_kv, page_size, head_dim]`，每元素存 0–15（非压缩，1 字节/值）
- **scales**：`FP32`，shape `[L, max_seq_pages, H_kv, page_size, 1]`，每向量 1 个 L2 范数

粗略压缩比（忽略 scales 的 1 个 FP32/向量）：BF16 的 16 bit → 4 bit，**约 4× 压缩**。

---

## 六、已解决的关键坑（开发教训）

这些坑定义了当前代码的写法，开发时务必遵守。

### 坑 1：`pl.write` 不捕获返回值 → 被 DCE 删掉（静默写零）

```python
buf = pl.write(buf, [r, c], val)   # ✅ 正确：必须捕获返回值
pl.write(buf, [r, c], val)         # ❌ 被 dead-code-eliminate，buffer 保持全 0
```

写入 scale 时（如 `turboquant_kv.py` 里 `k_scales_buf` 的逐行写）必须捕获。

### 坑 2：`[TOK_TILE, 1]` 窄列 `pl.assemble` 只写第 0 行

`pl.reshape(row_sum, [TOK_TILE, 1])` 得到的 ColMajor 张量，`pl.assemble` 进 RowMajor buffer 时只填第 0 行。**workaround**：flatten 成 `[TOK_TILE]` 再逐行 `pl.write`。

### 坑 3（最严重）：Ascend BF16 matmul 输入 layout 不匹配

**现象**：`pl.matmul(q_padded, temp_bf16, b_trans=True)` 输出垃圾，但 Q 和 K 各自 dump 都对 CPU（cos≈1.0），离线算 `Q@K^T` 也对不上 kernel 实际输出（cos≈0）。

**根因**：`q_padded` 是 GM-slice 的 BF16（row-major 内存布局，来自 `pl.slice`），而 `temp_bf16` 是 `pl.cast(FP32→BF16)` 出来的 tile（register/cube 布局）。Ascend cube 引擎在两个输入内部 layout 不一致时会算错。

**修复**：镜像 FP prefill 的写法 —— 把反量化后的 FP32 K 拷到一个 **BF16 GM buffer**（在 Q-group scope 外创建），在**单独的 `pl.at` scope** 里 assemble，再 `pl.slice` 出来做 matmul。这样两个 matmul 输入都是 GM-slice BF16（同 layout）：

```python
k_bf16_buf = pl.create_tensor([SEQ_TILE, HEAD_DIM], dtype=pl.BF16)   # Q-group scope 外
with pl.at(level=pl.Level.CORE_GROUP, name_hint="k_to_bf16"):
    for ks in pl.range(SEQ_TILE // CMP_CHUNK):
        k_sub = pl.cast(pl.slice(temp_fp32_cache, [CMP_CHUNK, HEAD_DIM], [ks*CMP_CHUNK, 0]), pl.BF16)
        k_bf16_buf = pl.assemble(k_bf16_buf, k_sub, [ks*CMP_CHUNK, 0])
# matmul 时两边都是 GM-slice BF16
k_tile = pl.slice(k_bf16_buf, [SEQ_TILE, HEAD_DIM], [0, 0])
raw_scores = pl.matmul(q_padded, k_tile, b_trans=True, out_dtype=pl.FP32)
```

prefill 与 decode 都已应用此修复。修复后 scores 自洽性 cos 从 ≈0 → ≈1.0，`attn_out` cos 从 ≈0.85 → ≈0.998。

### 坑 4：旋转矩阵种子在 NPU/CPU 间不一致

- NPU 曾用 `torch.manual_seed(42)` 顺序生成；CPU 用 `seed + layer*1000` 独立 Generator → layer 0 外全发散。
- CPU 有 QR 列符号归一化，NPU 用裸 `qr(randn())[0]` → 即使同种子也因列翻转不同。

**修复**：两侧都改成 `seed + layer*1000` + `Q = Q * sign(diag(R))`（见 4.1.2）。修复后 prefill quant_k 跨 40 层平均 99.3% 匹配，hidden cos ≥0.9999。

### 坑 5：Decode Q RoPE 批 slice 破坏前两行

**现象**：decode 的 Q 头 0–1 attention 分数 ~−1000，头 2–4 正常；`all_q_padded` 头 0–1 cos≈0.45，其余 cos≈0.99。

**根因**：pypto 编译器在 `scatter_q_rope` scope 里把 5 个 Q head 当 `[5, 128]` 批处理，后续 `pl.slice(q_block, [5, 64], ...)` 会破坏前两行。

**修复**：逐头 `[1, HEAD_DIM]` 处理（匹配 prefill 的写法）。修复后所有 5 个头 cos→1.0。

---

## 七、验证与调试

### 7.1 Golden 测试

`qwen3_14b_prefill_tq.py` 底部的 golden 测试以标准 FP prefill（`prefill_fwd.py`）为参考，容差：

```python
golden_fn = golden_qwen3_14b_prefill_tq,
rtol = 5e-3,
atol = 5e-3,
```

运行：
```bash
python models/qwen3/14b/qwen3_14b_prefill_tq.py -p a2a3 -d 0
```

### 7.2 调试方法论（精度发散时的升级阶梯）

1. **layer 0、首步 decode**：两者输入 token embedding 相同 → 差异必在 KV cache 或 attention。dump `quant_k`、`hidden`、`attn_out`、`scores`。
2. **prefill 验证**：先确认 prefill `quant_k`、`hidden` 正确，再进 decode。
3. **K 路径分段**：dump `k_proj → k_normed → k_rope → k_rot → quant_k → k_dequant`，用 `cos(calc, actual)` 定位断点。
4. **Q 路径验证**：对比 `q_proj_norm`、`all_q_padded`，检查 RoPE assembly。
5. **scores 直接对比**：`cos(NPU_scores, CPU_scores)` 隔离 attention 计算。

### 7.3 内部值 dump

定位“算子内部某个中间值”的正确性，用 **`kernel-internal-dump`** skill（`pl.Out` 机制）。要点：

- 快照**必须**在 `with pl.at(...)` scope 内部，否则静默产出全零。
- **FP 参考只在 layer 0 / prefill 有效**（layer>0 的输入已被量化污染）；layer>0 用**自洽无 FP 测试**。
- host 侧反量化 dump **不是** kernel 输出，不能当作 kernel 正确性证据。
- attention 分解：`ctx = oi/li`，其中 `li` 只依赖 scores，所以 **li 崩塌**（FP 与 TQ 间 softmax 从尖峰变均匀）⇒ 一定是 **K/score 的 bug**，不是 V。

---

## 八、实现映射表（论文 ↔ pypto）

| 论文步骤 | Python 参考 | pypto kernel |
|---------|------------|--------------|
| L2 范数 + 归一化 | `norms = ‖x‖; x̂ = x/norms` | `k_l2_norm = sqrt(row_sum(k²)+ε); inv_norm = recip(k_l2_norm)` |
| 随机旋转 | `y = R @ x̂` | `k_rot = matmul(k_norm_bf16, rot_matrix)` |
| Lloyd-Max 量化 | `searchsorted(boundaries, y)` | 15× `pl.cmp(k_rot, b_i, cmp_type=5)` 累加 |
| 存 index + scale | `(indices, norms)` | `quant_k_temp` (UINT8) + `quant_key_norms` (FP32) |
| 反量化 | `centroids[idx] × norms` | `gather(tq_codebook, idx) → 归一化单位球 → ×scale` |
| 逆旋转 | `R^T @ ŷ` | `ctx @ rot_matrix^T`（attention context unrotate）|

---

## 附：参考实现与论文

- **论文**：*TurboQuant: Online Vector Quantization with Near-optimal Distortion*（ICLR 2026, arXiv 2504.19874）
- **参考 Python 实现**：`turboquant_plus/turboquant/`（含 `polar_quant.py`、`turboquant.py`、`rotation.py`、`codebook.py`、`kv_cache.py`、`outlier.py`）
