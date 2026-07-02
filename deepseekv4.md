# DeepSeek-V4 架构与实现笔记

> 基于 DeepSeek-V4 / V3.2 / V3 三篇论文 + vllm 官方推理实现(`vllm/models/deepseek_v4/`)整理。
> 重点:Attention(CSA+HCA)与 MoE 的**结构原理**、**V3/V3.2→V4 演进**、**论文公式↔vllm 代码映射**。
> 末尾附【置信度评估】,标注哪些是读过代码确认的、哪些是从函数名/签名推断的。

---

## 目录

- [0. 概览](#0-概览)
- [1. Attention:CSA + HCA 混合](#1-attentioncsa--hca-混合)
  - [1.1 设计哲学](#11-设计哲学)
  - [1.2 CSA 逐步数据流](#12-csa-逐步数据流)
  - [1.3 HCA:CSA 的"重度+稠密"变体](#13-hcacsa-的重度稠密变体)
  - [1.4 CSA/HCA 共用技巧](#14-csahca-共用技巧)
  - [1.5 KV cache 与复杂度](#15-kv-cache-与复杂度)
  - [1.6 Lightning Indexer 的源头 = V3.2 DSA](#16-lightning-indexer-的源头--v32-dsa)
  - [1.7 MLA vs 块压缩(压缩的"轴"不同)](#17-mla-vs-块压缩压缩的轴不同)
- [2. MoE:DeepSeekMoE](#2-moedeepseekmoe)
- [3. 其他架构组件(mHC / Muon)](#3-其他架构组件mhc--muon)
- [4. vllm 代码映射(公式 → 代码)](#4-vllm-代码映射公式--代码)
- [5. V3/V3.2 → V4 演进总表](#5-v3v32--v4-演进总表)
- [6. 置信度评估(哪些确认 / 哪些推断 / 哪些没读)](#6-置信度评估)

---

## 0. 概览

DeepSeek-V4 系列是面向**百万 token(1M)长上下文效率**的 MoE 模型,两个规格:

| 模型 | 总参数 | 激活参数 | 层数 | hidden dim |
|------|--------|----------|------|-----------|
| **DeepSeek-V4-Pro** | 1.6T | 49B | 61 | 7168 |
| **DeepSeek-V4-Flash** | 284B | 13B | 43 | 4096 |

**效率(1M 上下文,对比 V3.2)**:V4-Pro 单 token FLOPs 仅 27%、KV cache 仅 10%;V4-Flash 仅 10% / 7%。相对 BF16 GQA8(head dim 128)基线,V4 在 1M 下 KV cache ≈ 2%。

**三大升级**:
1. **混合注意力 CSA + HCA** —— 长上下文效率的核心
2. **mHC(Manifold-Constrained Hyper-Connections)** —— 升级残差连接
3. **Muon 优化器** —— 更快收敛、更稳训练

保留自 V3 的:**DeepSeekMoE** 与 **MTP**。

---

## 1. Attention:CSA + HCA 混合

### 1.1 设计哲学

vanilla attention 瓶颈是 **O(n)**:每个 query 扫全部 KV。V4 的思路 = **先用"压缩"把 KV 数量降下来,再用"稀疏"把每个 query 实际访问的数量固定住**。两种注意力**逐层交错(interleave)**:

| | **CSA**(压缩稀疏) | **HCA**(重度压缩) |
|---|---|---|
| 压缩率 | m = **4** | m′ = **128** |
| 压缩方式 | **重叠**滑窗(窗口 2m,步长 m) | 不重叠分块 |
| 选 KV | **top-k 稀疏**(Pro k=1024) | **全量稠密** |
| 核心注意力成本 | O(k)≈**常数**(与 n 无关) | O(n/m′),随 n 缓慢增长 |
| 擅长 | 远距离精准检索 | 中近距离、低成本 |

> 关键:**CSA 核心 attention 只对 top-k 个压缩块算,k 固定,跟上下文 4K 还是 1M 无关**;索引器扫描 n/m 个块是廉价小算力。HCA 用 128:1 激进压缩 + 稠密,成本 O(n/128)。交错 = 既便宜又有长程精度。

### 1.2 CSA 逐步数据流

输入 `H ∈ R^{n×d}`(n 个 KV token 隐状态)。

**① Token 级压缩器 —— 生成"原始 KV"和"压缩权重"**
```
C_a = H·W_aKV ∈ R^{n×c}      # c=512,第一组 KV 候选
C_b = H·W_bKV ∈ R^{n×c}      # 第二组(用于和上一块重叠)
Z_a = H·W_aZ  ∈ R^{n×c}      # 压缩权重(logits)
Z_b = H·W_bZ  ∈ R^{n×c}
```
> 这些 n×c 的原始 KV **不进 cache**,算完压缩即丢弃 —— 省显存根源。

**② 重叠块压缩 → `CComp ∈ R^{n/m × c}`**(eq.11-12)
```
[S_a ; S_b] = Softmax_row([ Z_a[本块]+B_a ; Z_b[前块]+B_b ])   # B_a,B_b∈R^{m×c} 位置偏置
CComp_i = Σ_j S_a_j ⊙ C_a_j  +  Σ_j S_b_j ⊙ C_b_j
```
- **重叠**:每个压缩条目看到前后共 2m 个 token;相邻条目共享一半源 token → **净压缩比仍 m:1**
- **逐维 softmax**:c=512 维各自独立决定"块内哪个 token 更重要",细粒度学习加权
- **位置偏置 B**:可学,编码"块内第几个位置通常更重要"

**③ Lightning Indexer —— 打分 + top-k 选块**(eq.13-17)
```
# 索引键做同样压缩:KIComp ∈ R^{n/m × cI}  (cI=128)
cQ_t = h_t · W_DQ                       # d→d_c 潜向量(d_c=1536),与 attention 共享
qI_t = cQ_t · W_IUQ                     # → nI_h 索引头 × cI (nI_h=64)
wI_t = h_t · W_w                        # 每头一个重要性权重(标量)
I_{t,s} = Σ_h wI_{t,h} · ReLU( <qI_{t,h}, KIComp_s> )    # 多头+ReLU+学习权重
CSprs_t = { CComp_s : I_{t,s} ∈ Top-k(I_{t,:}) }         # Pro k=1024
```
> 不是裸点积,而是"多头 + ReLU 非线性 + 学习头权重",相当于每头一个小核函数。工程上索引器 QK 用 **FP4**,index score 由 FP32→BF16,top-k 速度 2×、召回 99.7%。

**④ Shared-KV MQA 核心注意力**(eq.18-19)
```
q_t = cQ_t · W_UQ        # 从同一潜向量 cQ_t 生成,→ n_h 头 × c (n_h=128)
o_{t,i} = CoreAttn(query=q_{t,i}, key=CSprs_t, value=CSprs_t)   # 压缩条目同时当 K 和 V
```
> 核心 attention 成本 = O(k·c) = O(1024·512),**与 n 无关**。

**⑤ 分组输出投影**(降算力)
```
# c·n_h = 512·128 = 65536 太大,不能直接投回 d
每组:  o^G ∈ R^{c·n_h/g}  →  o^{G'} ∈ R^{d_g}   # g=16 组,d_g=1024
最后:  [o^{G'}_1;...;o^{G'}_16] ∈ R^{d_g·g}  →  R^d
```

### 1.3 HCA:CSA 的"重度+稠密"变体

数据流几乎一样,只改三处:
1. **单组 KV,不重叠**:只有 `C = H·W_KV`、`Z = H·W_Z`,每 m′=128 token 压成 1 个
2. **不做 top-k 稀疏**:核心 attention 扫**全部** n/m′ 个压缩条目(稠密);1M 下约 8000 个
3. 其余(共享 KV MQA、分组输出投影)与 CSA 一致

> CSA = "温和压缩(m=4)+ 稀疏",HCA = "激进压缩(m′=128)+ 稠密",逐层交错。

### 1.4 CSA/HCA 共用技巧

| 技巧 | 作用 | 做法 |
|---|---|---|
| **Q/KV RMSNorm** | 防 logit 爆炸(还让 Muon 不需 QK-Clip) | 核心注意力前对每个 query 头和唯一 KV 头各做 RMSNorm |
| **部分 RoPE + 逆 RoPE** | 注入相对位置 | 对 query/KV/**输出**最后 64 维做 RoPE;KV 兼作 value 带入绝对位置,故对输出 o_{t,i} 施位置 **−i 的逆 RoPE** |
| **滑窗支路 SWA** | 保块内因果 + 局部细粒度 | 额外保留最近 n_win=128 个**未压缩** KV,与压缩条目拼一起进核心注意力 |
| **Attention Sink** | 允许注意力总和非 1(甚至≈0) | 可学 sink logit z′_h,Exp(z′_h) 加进 softmax 分母 |

> SWA 的 128 个未压缩 KV **每层都有**,是 KV cache 里体积最大的部分(约压缩 KV 的 8 倍),故推理框架为它单独设计 state cache + 三种磁盘策略。

### 1.5 KV cache 与复杂度

cache 里只存**压缩后**产物(原始 n×c 的 C 全丢),每 `lcm(m,m′)=128` 个原始 token 产生:
- CSA 压缩条目 `128/4 = 32` 个 × c=512
- HCA 压缩条目 `128/128 = 1` 个 × c=512
- CSA 索引键 `32` 个 × cI=128

加上 **BF16(RoPE 维)+ FP8(其余维)混合存储**(省近一半)→ 1M 下 ≈ GQA8 基线 2%。

### 1.6 Lightning Indexer 的源头 = V3.2 DSA

**索引器公式 V3.2 与 V4 完全一致**:

```
V3.2 (eq.1):  I_{t,s} = Σ_j w^I_{t,j} · ReLU( q^I_{t,j} · k^I_s )        # 对每个 token 打分
V4   (eq.16): I_{t,s} = Σ_h w^I_{t,h} · ReLU( q^I_{t,h} · KIComp_s )     # 对每个压缩块打分
```
- V3.2 选 ReLU "为吞吐,头少可上 FP8";V4 进一步把 QK 压到 **FP4**
- 唯一区别:**打分粒度从 token 变成 block**(于是 k=1024 个块就能覆盖海量 token)
- **V4 CSA = "先块压缩,再把 DSA 索引器搬过来对压缩块打分"**

**DSA 两阶段训练**(正是 V4 训练流程出处):
- **① Dense Warm-up**:冻结除 indexer 外所有参数,保持稠密注意力;让索引器输出对齐主注意力分布(主注意力分数跨头求和→L1 归一化得目标 p),损失 `L_I = Σ_t D_KL(p ‖ Softmax(I))`;LR 1e-3,1000 步,2.1B token
- **② Sparse Training**:引入 top-k,优化全参数;KL 只在被选集合 S_t 上做;**detach 索引器输入**(索引器只被 L_I 训练,主模型只被 LM loss 训练);LR 7.3e-6,k=2048,15000 步,943.7B token

### 1.7 MLA vs 块压缩(压缩的"轴"不同)

V3/V3.2 用 **MLA(Multi-head Latent Attention)**,压缩的是**特征维,token 数不变**:
```
c_KV = W_DKV · h_t          # 每 token → 低秩潜向量(d→d_c)
k^C = W_UK · c_KV ; v^C = W_UV · c_KV    # 用时再升维
k_R = RoPE(W_KR · h_t)      # 解耦 RoPE 键
# cache 只存 c_KV 和 k_R(维度小,但每 token 一份)
```
V3.2 的 DSA 架在 MLA 的 MQA 模式上。**V4 彻底抛弃 MLA**,改**序列维压缩**:

| | MLA(V3/V3.2) | V4 CSA/HCA |
|---|---|---|
| 压缩的轴 | **特征维**(每 token d→d_c) | **序列维**(m token → 1 entry) |
| token 数 | 1:1(不变) | m:1 / m′:1 |
| 解耦 RoPE | 单独 k_R / q_R | 部分 RoPE + 输出逆 RoPE |
| 头结构 | 潜在多头上投影 | 共享 KV MQA + 分组输出投影 |

> **MLA 把每 token KV 压"扁"(降维),V4 把一串 token 压"短"(降数量)**。两者正交。V4 选序列维,因为长上下文瓶颈是 token 数 O(n),降维救不了 O(n),降数量才行。

---

## 2. MoE:DeepSeekMoE

### 2.1 结构 + V4 改动

每层 MoE:**1 共享专家(全开)+ routed 专家(Pro 384 / Flash 256,每 token 激活 6)**,每个专家是 SwiGLU FFN(中间维 Pro=3072 / Flash=2048)。

**V4 相对 V3 的改动**:
1. **亲和度激活:`Sigmoid → √Softplus`** —— √Softplus 更平滑、梯度更稳,缓解路由尖刺
2. **取消"路由目标节点数"约束**(V3 node-limited M=4 被删),重设计并行策略
3. **前几层用 Hash 路由**(V3 浅层是稠密 FFN;V4 改成按 `hash(token_id)` 定专家的 MoE,确定性、零路由开销、避浅层不稳)
4. 负载均衡:**auxiliary-loss-free + 轻量 sequence-wise loss**(沿用 V3,γ=0.001,α=0.0001)

### 2.2 完整门控数学(来自 V3)

FFN 输出(V3 eq.12):
```
h'_t = u_t + Σ_{共享} FFN(u_t) + Σ_{routed} g_{i,t} · FFN_i(u_t)
```
门控(V3 eq.13-15):top-K_r 内归一化
```
g_{i,t} = g'_{i,t} / Σ_j g'_{j,t}
g'_{i,t} = s_{i,t}   if s_{i,t} ∈ Topk else 0
s_{i,t} = Sigmoid( u_t^T · e_i )          # V3;V4 改 √Softplus。e_i = 专家质心向量(可学)
```

### 2.3 Auxiliary-Loss-Free(核心 trick)

给每专家一个 bias,**只参与"选谁",不参与"权重多大"**(V3 eq.16):
```
g'_{i,t} = s_{i,t}   if (s_{i,t} + b_i) ∈ Topk else 0     # 选择用 s+b
g_{i,t} = s_{i,t}/Σ s   # 乘到 FFN 输出上的门控值仍用原始 s(bias 不进梯度)
```
> bias 不进梯度 → 调均衡完全不污染模型训练,故称 "auxiliary-loss-**free**"。更新纯启发式:每步末统计负载,**过载 b_i−γ,欠载 b_i+γ**。

### 2.4 Complementary Sequence-Wise Loss

防单序列内极端不均(V3 eq.17-20),权重极小(α=0.0001):
```
L_Bal = (α/N_r) Σ_i f_i · P_i
f_i = (N_r/(K_r·T)) Σ_t 1[s_{i,t}∈Topk]        # 被选频率
P_i = (1/T) Σ_t s'_{i,t} ,  s'_{i,t}=s_{i,t}/Σ_j s_{j,t}   # 平均归一化亲和
```

### 2.5 训练稳定性(不在结构,但相关)

- **Anticipatory Routing**:第 t 步用当前 θ_t 算特征,路由索引用历史 θ_{t−Δt},解耦 backbone 与路由网络,打破 routing→outlier→spike 恶性循环;仅 spike 时触发
- **SwiGLU Clamping**:线性分量夹 [−10,10]、gate 上限 10,消 outlier

### 2.6 MTP(完全沿用 V3)

depth=1,**串行预测 + 完整因果链**(区别于 Gloeckle 并行多头):
```
第 k 个 MTP 模块:共享 embedding、共享 output head、一个 Transformer block、投影 M_k∈R^{d×2d}
h'^k_i = M_k · [ RMSNorm(h^{k-1}_i) ; RMSNorm(Emb(t_{i+k})) ]
→ TRM_k → OutHead
```

---

## 3. 其他架构组件(mHC / Muon)

### mHC(Manifold-Constrained Hyper-Connections)
升级残差连接:把残差映射矩阵 `B_l` 约束在**双随机矩阵流形(Birkhoff 多面体)**(行和=列和=1,非负)→ 谱范数 ‖B_l‖₂≤1,残差变换**非扩张**,且对矩阵乘封闭 → 深层堆叠也稳。实现用 **Sinkhorn-Knopp**(交替行列归一化,20 次)。A、C 用 Sigmoid 约束非负有界;参数"动态(依赖输入)+ 静态"分解。`n_hc=4`。

### Muon
主体模块用 Muon,embedding/预测头/RMSNorm/mHC 静态参数仍用 AdamW。Nesterov 动量(μ=0.95)、权重衰减、更新矩阵 RMS 重缩放(=0.18)。创新:**Hybrid Newton-Schulz 正交化** —— 前 8 步系数 (3.4445,−4.7750,2.0315) 快收敛,后 2 步 (2,−1.5,0.5) 把奇异值稳定到 1。因 Q/KV 已 RMSNorm,**不需 QK-Clip**。

---

## 4. vllm 代码映射(公式 → 代码)

> V4 主代码在 `vllm/models/deepseek_v4/`。分层:平台无关架构在 `attention.py` / `compressor.py` / `sparse_mla.py` / `common/`;平台相关(GEMM/kernel)在 `nvidia/`、`amd/`、`xpu/`。MoE 在各平台 `model.py`。
> 注册:`DeepseekV4ForCausalLM → vllm.models.deepseek_v4`(`registry.py:94`)。

### 4.1 Attention 总入口 `DeepseekV4Attention` (`attention.py:97`)

一次 forward 并行 launch 4 路(`attn_gemm_parallel_execute`, `attention.py:368`):

| 论文组件 | 代码位置 | 关键变量 |
|---|---|---|
| **query 压缩潜向量 cQ_t = h·W_DQ**(eq.13/18,索引器与 attention 共享) | `attention.py:199` `fused_wqa_wkv` 出 `qr`;`:207` `q_norm`;`:208` `wq_b` 升维 | `q_lora_rank`(=d_c, Pro=1536) |
| **滑窗 KV(SWA,未压缩)**(§2.3.3) | `fused_wqa_wkv` 同出 `kv`(head_dim)→ `_fused_qnorm_rope_kv_insert`(`:509`)写进 `swa_cache_layer`(`:290`, window=128) | `window_size=sliding_window` |
| **块压缩(主 KV)**(eq.9-12/20-23) | `compressor(kv_score,…)`(`:474`)→ `DeepseekCompressor` | 见 4.2 |
| **Lightning Indexer**(eq.13-17,仅 CSA) | `self.indexer(...)`(`:466`),仅 `compress_ratio==4` 创建(`:249`) | 见 4.3 |
| **MQA 核心注意力**(eq.19) | `forward_mqa(q,kv,positions,out)`(`:507`,平台子类实现;backend=`DeepseekV4FlashMLABackend`,`sparse_mla.py:37`) | topk=`index_topk` |
| **分组输出投影 + 逆 RoPE**(§2.3.1/§2.3.3) | `_o_proj(o,positions)`(`:366`)= "Inverse-RoPE + wo_a + wo_b"(`:146`);`wo_a` 带 `is_bmm=True, bmm_batch_size=n_local_groups`(`:226-227`)分组 | `n_groups=o_groups`(=g, Pro=16),`o_lora_rank`(=d_g, 1024) |
| **Attention Sink**(eq.27) | `attn_sink=Parameter(padded_heads, init -inf)`(`:194`);backend `supports_sink=True`(`sparse_mla.py:90`) | — |
| **部分 RoPE + Q/KV RMSNorm**(§2.3.3) | `rope_head_dim=qk_rope_head_dim`(64),`nope_head_dim=head_dim-64`(`:175-176`);`q_norm`/`kv_norm`(`:207,217`);RoPE `is_neox_style=False`(GPT-J 交错,`common/rope.py:35`) | 压缩块位置=`(pos//m)*m`(`compressor.py:337` 注释) |

### 4.2 块压缩器 `DeepseekCompressor` (`compressor.py:177`)

| 论文 | 代码 |
|---|---|
| CSA **重叠**(2m,coff=2)/ HCA **不重叠**(coff=1) | `self.overlap=compress_ratio==4`;`coff=1+overlap`(`:216-217`) |
| 可学位置偏置 **B_a/B_b**(eq.11 的 B) | `self.ape=Parameter((compress_ratio, coff*head_dim))`(`:220`)(APE=Additive Positional Encoding) |
| C/Z 投影 W_KV、W_Z(eq.9-10/20-21) | `fused_wkv_wgate` 出 `[C(kv), Z(score)]`,各 `coff*head_dim`(`:229`) |
| 块内 softmax 加权求和→CComp(eq.12/23)+RMSNorm+RoPE+FP8 量化+写 cache | `save_partial_states`(逐 token 存 C/Z/+APE 到 state_cache,`:318`)→ `compress_norm_rope_store_*`(融合 kernel,`:375`) |
| 未压缩尾部 token 的 state cache(§3.5.1) | `CompressorStateCache`,`sliding_window=coff*compress_ratio`(`:142`),CSA block_size=4 / HCA block_size=8(`:150-153`) |
| FP4 indexer cache(§5.2.1) | `use_fp4_cache`(仅 head_dim=128, MXFP4,`:261-262`) |

### 4.3 Lightning Indexer `DeepseekV4Indexer` (`attention.py:663`)

| 论文 | 代码 |
|---|---|
| 索引 query 从**共享** cQ_t 生成 qI=cQ_t·W_IUQ(eq.14) | `wq_b=ReplicatedLinear(q_lora_rank→head_dim*n_head)`(`:695`),输入是共享 `qr`;n_head=`index_n_heads`(64),head_dim=`index_head_dim`(128) |
| 逐头权重 wI=h·W_w(eq.15) | `weights_proj=ReplicatedLinear(hidden→n_head)`(`:702`) |
| 索引键 KIComp(对索引键再做块压缩) | `self.compressor=DeepseekCompressor(head_dim=128,…)`(`:737`) |
| 打分 I=Σ w·ReLU(q·k)+top-k(eq.16-17) | `indexer_op=SparseAttnIndexer(...)`(`:748`),实现在 `vllm/model_executor/layers/sparse_attn_indexer.py`,`skip_k_cache_insert=True` |
| 索引 Q 的 RoPE+量化融合 + FP4 | `fused_indexer_q_rope_quant(... use_fp4=...)`(`:780`);`use_fp4_kv`(`:688`) |

> HCA(compress_ratio==128)走 `sparse_mla.py` 的 C128A 分支:`build_c128a_topk_metadata`(`:303`)把 position 之前所有压缩块 slot 全列出(`num_compressed=(pos+1)//128`,`:377`)—— **HCA 对全部压缩块稠密注意,不做 top-k**。

### 4.4 MoE `DeepseekV4MoE` (`nvidia/model.py:506`) + `DeepseekV4MLP` (`:95`)

| 论文 | 代码 |
|---|---|
| **DeepSeekMoE**(共享+routed, top-K_r) | `shared_experts=DeepseekV4MLP`(`:584`);`experts=FusedMoE/DeepseekV4MegaMoEExperts`(`:667`/`:629`);`n_routed_experts`、`num_experts_per_tok`(`:531-532`) |
| **门控激活 Sigmoid→√Softplus**(§2.1) | `scoring_func=getattr(config,"scoring_func","sqrtsoftplus")`(`:536`);MegaMoE 强制(`:537`) |
| **aux-loss-free bias**(V3 eq.16) | `gate.e_score_correction_bias=Parameter(n_routed_experts)`(`:574`),`topk_method=="noaux_tc"`(`:573`);路由用 `fused_topk_bias`(import `:35`) |
| **Hash 路由(前几层)**(§2.1) | `is_hash_moe=layer_index<num_hash_layers`(`:558`);`gate.tid2eid=Parameter((vocab_size,num_experts_per_tok))` 查表(`:564`) |
| **SwiGLU Clamping**(§4.2.3) | `swiglu_limit=config.swiglu_limit`(`:534`);`act_fn=SiluAndMulWithClamp(swiglu_limit)`(`:125`) |
| **FP4 专家 + MegaMoE2 mega-kernel**(§3.1/§5.2.1) | `DeepseekV4MegaMoEExperts`→`deep_gemm.fp8_fp4_mega_moe(...)`(`:492`);`expert_dtype="fp4"`(`:541`) |
| 门控值归一化(V3 eq.13) | `renormalize=norm_topk_prob`(`:535`);`routed_scaling_factor`(`:528`) |
| EPLB / 冗余专家(推理期负载均衡) | `n_redundant_experts=eplb_config.num_redundant_experts`(`:610`,`:652`) |

### 4.5 关键 config 字段(可自己 grep)

```
compress_ratios[layer]          # 每层 4(CSA)/128(HCA)/1(SWA-only) —— 决定该层注意力类型
index_topk                      # CSA top-k(Pro=1024)
index_n_heads, index_head_dim   # 64, 128(索引器)
qk_rope_head_dim                # 64(部分 RoPE 维度)
q_lora_rank, o_lora_rank        # d_c=1536, d_g=1024
o_groups                        # g=16(分组输出投影)
sliding_window                  # 128(SWA)
scoring_func                    # "sqrtsoftplus"
swiglu_limit, num_hash_layers, n_routed_experts, num_experts_per_tok, n_shared_experts
```

---

## 5. V3/V3.2 → V4 演进总表

| 组件 | V3 / V3.2 | V4 | 性质 |
|---|---|---|---|
| 注意力主干 | **MLA**(特征维压缩) | **抛弃 MLA**,改块压缩 + MQA | 重设计 |
| 长程稀疏 | V3.2 **DSA**(对 token 打分) | **CSA**(对压缩块打分,索引器同款公式) | 粒度变 block |
| 重度压缩 | 无 | **HCA**(m′=128 稠密) | 新增 |
| 索引器精度 | FP8 | **FP4** | 升级 |
| 门控激活 | Sigmoid | **√Softplus** | 改 |
| 负载均衡 | aux-loss-free + seq-wise loss | **沿用**(γ=0.001, α=0.0001) | 不变 |
| 节点路由约束 | node-limited (M=4) | **取消** | 删 |
| 浅层 FFN | 稠密 FFN | **Hash 路由 MoE** | 改 |
| MTP | 串行 depth=1 | **完全沿用** | 不变 |
| 残差连接 | 普通 | **mHC**(Birkhoff 双随机约束) | 新增 |
| 优化器 | AdamW | **Muon**(主体)+ AdamW | 改 |

---

## 6. 置信度评估

> 诚实标注:本笔记哪些是**读过代码确认**、哪些是**从函数名/签名/注释推断**、哪些**没读**。

### ✅ 高置信(读了代码,有佐证)
- 整体架构:CSA/HCA 交错、`compress_ratios[layer]` 决定层类型、CSA 用 indexer / HCA 不用
- `compressor.py` 块压缩:重叠(`coff=2`)、APE 位置偏置、state cache、softmax-pool→RMSNorm→RoPE→量化的调用链
- `DeepseekV4Indexer` 接线:`wq_b`(共享 cQ_t)、`weights_proj`(逐头 w)、indexer 自己的 compressor、`indexer_op` 分发
- `DeepseekV4MoE` 配置:`scoring_func="sqrtsoftplus"`、`e_score_correction_bias`(aux-loss-free)、`tid2eid`(Hash)、`SiluAndMulWithClamp`(Swiglu clamp)、`fp8_fp4_mega_moe`(FP4+MegaMoE)

### ⚠️ 中置信(只读 Python 包装/调用,**没读 kernel 本体**)
- `forward_mqa` 里 SWA-KV + 压缩KV + top-k 怎么拼成 MQA —— **没读** `nvidia/flashinfer_sparse.py`/`flashmla.py` 实现
- `SparseAttnIndexer` 里 `I=Σ w·ReLU(q·k)` 的 ReLU 和 top-k —— 只 grep 过,**没确认打分公式真在那儿**(很可能在)
- `compress_norm_rope_store`、`fused_indexer_q_rope_quant`、逆 RoPE、`deep_gemm.fp8_fp4_mega_moe` 的**内部数值** —— 按名字+论文推的,没读 triton/cutedsl/deep_gemm 源码
- "fused_wqa_wkv 出的 kv 就是 SWA 未压缩 KV" —— 从数据流推的(`kv` 进了 `swa_kv_cache`)

### ❌ 基本没碰
- **mHC 代码**(Sinkhorn/Birkhoff/动态参数化)—— 只有论文,没在 vllm 里找过(不确定在不在这套推理代码里)
- `fp8_ds_mla` 的 UE8M0 **比特级布局**(584B/576B packing)
- MTP(`DeepSeekV4MTP`)、EPLB 调度、CP/EP overlap 的 vllm 实现
- Muon(训练优化器,推理代码里本就没有)

> **准确说法**:架构和模块映射讲得准;具体 kernel 的数值细节是推断,大概率对但不能打包票。
> 如需把某块从"推断"变"确认",建议按价值排序读:`SparseAttnIndexer` 打分+top-k → `forward_mqa` 实现 → mHC 代码定位。
