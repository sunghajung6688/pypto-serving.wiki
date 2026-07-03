# DeepSeek-V4 全景:从起源到演进

> 这份文档不讲"V4 是什么",而讲**"V4 为什么长成这样"**。
> 每个核心特性都按 **起源 → 演进 → V4 现状** 的脉络展开,讲清每一步改动背后的动机。
> 读完你应该能回答:"为什么 V4 用块压缩而不是 MLA?为什么 √Softplus?为什么 Muon?"
>
> 依据:DeepSeek-V4 / V3.2 / V3 三篇论文 + vllm 官方推理实现(`vllm/models/deepseek_v4/`)。

---

## 目录

- [阅读路线 & 一张总图](#阅读路线--一张总图)
- [第一章 Attention:从 O(n²) 走到百万上下文](#第一章-attention从-on²-走到百万上下文)
  - [1.1 起点:vanilla MHA](#11-起点vanilla-mha)
  - [1.2 第一步省显存:MQA / GQA](#12-第一步省显存mqa--gqa)
  - [1.3 DeepSeek-V2 的革命:MLA](#13-deepseek-v2-的革命mla)
  - [1.4 长上下文的下一道墙 + V3.2 的解法:DSA](#14-长上下文的下一道墙--v32-的解法dsa)
  - [1.5 V4 的决断:抛弃 MLA,改"序列维块压缩"(CSA / HCA)](#15-v4-的决断抛弃-mla改序列维块压缩csa--hca)
  - [1.6 位置编码的配套演进](#16-位置编码的配套演进)
  - [1.7 配套小技巧的由来](#17-配套小技巧的由来)
- [第二章 MoE:从"粗专家+辅助损失"到"FP4 细专家+无损失均衡"](#第二章-moe从粗专家辅助损失到-fp4-细专家无损失均衡)
  - [2.1 起点:GShard / Switch 风格的 vanilla MoE](#21-起点gshard--switch-风格的-vanilla-moe)
  - [2.2 DeepSeekMoE:细粒度 + 共享专家](#22-deepseekmoe细粒度--共享专家)
  - [2.3 V3 的关键一跃:Auxiliary-Loss-Free](#23-v3-的关键一跃auxiliary-loss-free)
  - [2.4 V4 的 MoE 演进](#24-v4-的-moe-演进)
  - [2.5 旁支:MTP 的演进](#25-旁支mtp-的演进)
- [第三章 残差连接:从 x+F(x) 到 mHC](#第三章-残差连接从-xfx-到-mhc)
- [第四章 优化器:从 Adam 到 Muon](#第四章-优化器从-adam-到-muon)
- [第五章 数值精度:从 BF16 到 FP4](#第五章-数值精度从-bf16-到-fp4)
- [第六章 V4 现状:一个 token 的完整旅程](#第六章-v4-现状一个-token-的完整旅程)
- [第七章 vllm 代码映射速查](#第七章-vllm-代码映射速查)
- [第八章 演进时间线总表](#第八章-演进时间线总表)

---

## 阅读路线 & 一张总图

DeepSeek 的架构演进,本质是在回答一个问题:**怎么让模型又大又长又快又稳?** 每一代都在某根轴上推进:

```
V1/V2  → MLA(省 KV 显存)+ DeepSeekMoE(省激活算力)   【效率地基】
V3     → aux-loss-free(均衡不伤性能)+ MTP(训练信号)+ FP8(精度)  【训练侧】
V3.2   → DSA(稀疏注意力,长上下文)                      【长上下文第一步】
V4     → 块压缩 CSA/HCA(百万上下文)+ mHC(深层稳定)+ Muon(收敛)+ FP4  【全面推到 1M】
```

**总图(V4 一个 Transformer block)**:

```
        ┌──────────────────────────────────────────────┐
hidden →│  mHC 残差混合 (Birkhoff 双随机约束)           │
        │     ├─ Attention 层 (CSA 或 HCA, 按 layer 交错) │
        │     │     ├─ query 压缩潜向量 cQ (与 indexer 共享)
        │     │     ├─ 块压缩器 (m=4 重叠 / m'=128)        │
        │     │     ├─ Lightning Indexer (仅 CSA, top-k)   │  ← 继承自 V3.2 DSA
        │     │     ├─ 共享 KV MQA + 分组输出 + 逆 RoPE     │
        │     │     └─ SWA 滑窗 + Attention Sink + RMSNorm │
        │     └─ MoE 层 (DeepSeekMoE)                     │
        │           ├─ 1 共享专家                          │
        │           ├─ 384 routed 专家 (√Softplus 门控, top-6)
        │           ├─ aux-loss-free bias + Hash(浅层)    │
        │           └─ FP4 权重 + MegaMoE2 融合 kernel      │
        └──────────────────────────────────────────────┘
```

---

## 第一章 Attention:从 O(n²) 走到百万上下文

> 这一章是 V4 改动最大的地方。核心故事:**先是沿"特征维"压缩(MLA),发现长上下文瓶颈其实是"token 数",于是 V4 改沿"序列维"压缩 + 稀疏化。**

### 1.1 起点:vanilla MHA

2017 年 Transformer 原始的 Multi-Head Attention:每个 head 都有自己完整的 K、V。对长度 n 的序列:

- **计算量 O(n²·d)**:每个 query 要看全部 n 个 key
- **KV cache 巨大**:`n_heads × head_dim × 2(K,V)` 每个 token 一份

短序列没事,**上下文一拉长,显存和算力都爆**。这是所有后续演进的出发点。

### 1.2 第一步省显存:MQA / GQA

**动机**:KV cache 里"头数"是大头,但不同 head 的 K/V 其实高度相似。

- **MQA(Shazeer 2019)**:所有 query head **共享同一组 K/V**(1 个 KV head)→ KV cache 砍到 1/n_heads。代价:质量略掉。
- **GQA(Ainslie 2023)**:折中——把 head 分组,组内共享 K/V。质量/显存的甜点。

> 这一步是"**减少 KV 的头数**"。但每个 token 该存的还是要存,token 数没变。→ 长上下文仍 O(n)。

### 1.3 DeepSeek-V2 的革命:MLA

**动机**:GQA/MQA 是"砍头数"换显存,伤质量。能不能**显存小、质量还不掉**?

**MLA(Multi-head Latent Attention,V2 引入)的洞察**:与其缓存所有 head 的 K/V,不如**缓存一个低秩潜向量** `c_KV`,需要时再上投影重建出 K/V:

```
c_KV = W_DKV · h_t            # 下投影:每 token → 一个低秩潜向量(d→d_c,d_c≪d_h·n_h)
k^C = W_UK · c_KV             # 上投影重建 key
v^C = W_UV · c_KV             # 上投影重建 value
# 推理时 cache 只存 c_KV(维度小),重建在算的时候现做
```

- **显存**:几乎追平 MQA(只缓存一个低秩向量),但**质量接近完整 MHA**(因为推理时还是重建出多头 K/V)
- **配套:解耦 RoPE**。RoPE 这种位置相关的旋转**没法被低秩吸收**(W_UK 会破坏 RoPE 的旋转结构),所以 MLA 把 K 拆成两部分:低秩部分 `k^C`(不带位置)+ 独立的 `k_R = RoPE(W_KR·h)`(带位置),concat 起来用。
- query 侧同理做低秩压缩(`c_Q = W_DQ·h`),省训练期激活显存。

> **关键认知**:MLA 压缩的是**特征维**(每个 token 的表示从 d 压到 d_c),**token 数量 1:1 不变**。这对"单 token 体积大"的问题极有效,但对"token 太多"的问题无能为力。

V3 完全沿用 MLA(V3 的注意力创新在 MoE/MTP,不在 attention)。

### 1.4 长上下文的下一道墙 + V3.2 的解法:DSA

**新问题**:上下文到 128K+ 后,即使 MLA 把单 token 压得很小,**token 数 n 本身**就是瓶颈——核心注意力仍是 O(n²),每个 query 还得扫全部 token。

**V3.2 的思路:让它稀疏**。不是每个 query 看全部 token,而是**先用一个轻量"索引器"挑出最相关的 k 个 token,只对这 k 个做真正注意力**。这就是 **DSA(DeepSeek Sparse Attention)**:

```
# Lightning Indexer:给 query t 和每个前序 token s 打个分
I_{t,s} = Σ_j w^I_{t,j} · ReLU( q^I_{t,j} · k^I_s )    # 多头 + ReLU + 学习权重,FP8
# 只取 top-k 个 token 做核心注意力
u_t = Attn( h_t,  {c_s : I_{t,s} ∈ Top-k} )
```

- **复杂度**:核心注意力 O(n·k),k≪n;**索引器本身仍 O(n²)**,但它头少、算 FP8,常量极小,实测很便宜
- **架在 MLA 上**:V3.2 是从 V3.1 继续训练来的,所以 DSA 直接套在 MLA 的 MQA 模式上(每个 latent KV 条目被该 token 的所有 query head 共享)
- **训练**:两阶段——先稠密 warm-up 只练索引器(用 KL 对齐主注意力分布),再上 top-k 全参数训练(索引器输入 detach,只被 KL loss 训练)

> **DSA 是 V4 注意力的直接祖先**。它的"Lightning Indexer + top-k"内核被 V4 原封不动继承,只是打分对象从 **token** 变成了 **压缩块**。详见 1.5。

### 1.5 V4 的决断:抛弃 MLA,改"序列维块压缩"(CSA / HCA)

**V4 面对的终极问题**:要原生支持 **1M token**。即使有 DSA,索引器仍在 1M 个 token 上打分(O(n²) 那一项),且 cache 里要存 1M 个 token 的 KV——**还是扛不住**。

**V4 的关键判断**:

1. **MLA 救不了长上下文**。MLA 压的是"每个 token 多大",不压"有多少 token"。1M token 的瓶颈是**数量**,必须降数量。
2. **DSA 的稀疏是对的方向,但要在更少的对象上做**。先把 token 数量大幅压下来(每 m 个压成 1 个),再稀疏,索引器就只在"块"上打分。

于是 V4 **彻底抛弃 MLA**,改用**序列维块压缩** + 两条互补注意力:

#### CSA(Compressed Sparse Attention)= "温和压缩 + DSA 稀疏"

```
① 块压缩:每 m=4 个 token 压成 1 个压缩条目(带重叠:窗口 2m、步长 m → 净压缩 4:1)
   CComp_i = Σ Softmax(Z+C B) ⊙ C        # 逐维 softmax 加权 + 可学位置偏置 B
② 把 V3.2 的 Lightning Indexer 搬过来,对【压缩块】打分,选 top-k(Pro k=1024)
   I_{t,s} = Σ_h w_h · ReLU( qI_h · KIComp_s )     # ← 和 V3.2 DSA 公式一模一样
③ 对选中的 k 个压缩块做共享 KV MQA(每块同时当 K 和 V)
```

- **核心注意力 O(k),与 n 无关**!1M 上下文下,每个 query 的核心 attention 还只算 1024 个块
- 索引器只在 n/m 个块上打分(比 DSA 的 n 个 token 少 m 倍)
- 压缩用**重叠**滑窗:每个压缩条目能看到前后共 2m 个 token,信息更丰富,但相邻条目共享一半源 token,净压缩比仍是 m:1

> **V4 CSA = "先块压缩,再把 V3.2 DSA 的索引器原样搬来对块打分"**。索引器公式逐字相同,只是粒度从 token→block,所以固定 k 个块就能覆盖海量 token。

#### HCA(Heavily Compressed Attention)= "激进压缩 + 稠密"

```
每 m'=128 个 token 压成 1 个(不重叠),不做稀疏,对全部压缩块稠密注意
```

- 1M 上下文下约 8000 个块,稠密注意也便宜
- 给中近距离提供低成本的全局视野

#### 为什么交错?

- **CSA**:温和压缩(4:1)+ 稀疏 → 远距离精准检索,但每个被选块算得细 → 贵而精
- **HCA**:激进压缩(128:1)+ 稠密 → 便宜,覆盖广 → 廉而广
- **逐层交错** = 大部分层走便宜的 HCA,关键层用 CSA 保住长程精度

#### 为什么抛弃 MLA,改用 MQA + 分组输出?

一旦做了块压缩,token 数已经大降,**MLA 那套"低秩潜向量重建多头 K/V"的复杂机制就不必要了**。V4 直接用更简单的:

- **共享 KV MQA**:所有 query head 共用一个 KV(就一个压缩条目流)
- **分组输出投影**:head_dim·n_heads 太大,分成 g 组各自低秩投影再拼回去,降输出算力

> **一句话总结 attention 演进**:
> **GQA/MQA(砍头数)→ MLA(压特征维)→ DSA(稀疏,但还在 token 上)→ V4 CSA/HCA(压序列维 + 在块上稀疏)**。
> 主线就是:**压缩的轴从"特征维"转向"序列维",稀疏的对象从"token"转向"块"**。

### 1.6 位置编码的配套演进

RoPE 的处理也跟着 attention 一起变:

| 阶段 | 做法 | 为什么 |
|---|---|---|
| vanilla / GQA | **全维 RoPE** | 标准 |
| **MLA(V2)** | **解耦 RoPE**:K 拆成低秩部分(不带位置)+ 独立 `k_R`(带位置) | RoPE 旋转没法被低秩 W_UK 吸收,只能单独拎出来 |
| **V4 CSA/HCA** | **部分 RoPE(最后 64 维)+ 输出逆 RoPE** | KV 兼作 value 会带入绝对位置,所以对核心注意力**输出**再施加位置 −i 的逆 RoPE,让贡献与 query-KV 距离挂钩(相对位置) |

V4 的逆 RoPE 是个精巧补丁:压缩块同时当 K 和 V,输出是 KV 的加权和,自然带上 KV 的绝对位置;用逆 RoPE 把它"拧"成相对位置。

### 1.7 配套小技巧的由来

| 技巧 | 演进 |
|---|---|
| **Q/KV RMSNorm** | V3 时代 QK-Clip(Muon 论文)用来防 logit 爆炸;V4 改成直接对 Q 和 KV 做 RMSNorm,**更简单且让 Muon 不再需要 QK-Clip** |
| **滑窗支路 SWA** | 压缩/稀疏会丢"块内"细粒度信息(同一压缩块内的 token 互相看不到);SWA 额外保留最近 n_win=128 个未压缩 KV 补回来。思想源自 streaming/SWA 类工作 |
| **Attention Sink** |源自 StreamingLLM(Xiao 2024):早期 token 会吸走异常高注意力;用可学 sink logit 加在 softmax 分母,允许总注意力≠1 |

---

## 第二章 MoE:从"粗专家+辅助损失"到"FP4 细专家+无损失均衡"

> MoE 的故事是 DeepSeek 的"传统强项":**让激活参数远小于总参数**。V4 在结构上改动不大,但在**门控、均衡、精度、kernel** 上持续打磨。

### 2.1 起点:GShard / Switch 风格的 vanilla MoE

- 少量**粗粒度**专家,每个 token 选 top-1 / top-2
- 用 **auxiliary loss**(辅助损失)逼负载均衡:loss 项惩罚"专家被选频率 × 平均门控"的不均
- 经常配 **token dropping**(专家满了就丢 token)

**问题**:aux loss 太小→不均衡(路由崩塌);太大→伤模型性能。token dropping 也丢信息。

### 2.2 DeepSeekMoE:细粒度 + 共享专家

**DeepSeekMoE(Dai 2024,V2 起采用)的两个改动**:

1. **细粒度专家**:把每个粗专家拆成 N 个小专家 → 同样激活参数下,可选组合指数级增多,专家更专、知识更分散
2. **隔离的共享专家**:留几个专家**永远全开**,专门吸收"通用知识"(每个 token 都要的基础计算),让 routed 专家专注特化

```
h'_t = u_t + Σ_{共享(全开)} FFN(u_t) + Σ_{routed} g_{i,t} · FFN_i(u_t)
```

V3 沿用,并补上:**sigmoid 门控**、**node-limited routing**(每 token 最多发 M=4 节点,省通信)、**不丢 token**(因为均衡做得好)。

### 2.3 V3 的关键一跃:Auxiliary-Loss-Free

**动机**:aux loss 伤性能,但不用又怕路由崩。能不能**既均衡、又不污染梯度**?

**V3 的 bias trick**(V3 eq.16,核心创新):

```
选专家用:  (s_{i,t} + b_i) ∈ Top-k        # 加偏置选谁
门控权重:  g_{i,t} = s_{i,t} / Σ s          # 但乘到 FFN 上的还是原始 s(不含 b)
```

- **bias 只影响"选谁",不影响"贡献多大"** → bias 不进梯度 → 调均衡完全不干扰模型训练 → 故称 **"auxiliary-loss-free"**
- **bias 怎么更新**:纯启发式,每步末统计负载,**过载 b_i−γ,欠载 b_i+γ**(γ=0.001)
- 再补一个**极小权重(α=0.0001)的 sequence-wise loss**,防单序列内极端不均

> 这是 V3 MoE 最聪明的一笔:**把"均衡"和"学习"解耦**。V4 完全沿用。

### 2.4 V4 的 MoE 演进

结构(DeepSeekMoE 骨架)不变,V4 在四个方向打磨:

| 改动 | 之前 | V4 | 为什么 |
|---|---|---|---|
| **门控激活** | Sigmoid | **√Softplus** | √Softplus 更平滑、梯度更稳,缓解路由尖刺(配合 SwiGLU clamp 治 outlier) |
| **浅层路由** | 稠密 FFN | **Hash 路由**(前几层,按 hash(token_id) 定专家) | 浅层学路由不稳;Hash 确定性、零开销、避 instability(源自 Roller 2021 Hash Layers) |
| **节点限制** | node-limited M=4 | **取消** | 重设计并行策略后不再需要,路由更自由 |
| **数值稳定** | — | **SwiGLU Clamping**(线性[-10,10]、gate 上限 10) | 经验发现 MoE outlier→loss spike 的根因;clamp 直接消 outlier |
| **精度** | FP8(V3) | **FP4 专家权重**(MXFP4)+ FP4 indexer QK | 省显存/带宽;FP4→FP8 反量化**无损**(FP8 E4M3 比 FP4 E2M1 多 2 个指数位,动态范围能吸收细粒度 scale) |
| **kernel** | 常规 | **MegaMoE2**(通信-计算全融合 mega-kernel) | MoE 通信与计算重叠,RL rollout/agent 这类小 batch 提升最大(详见第五章精度 + 论文 §3.1) |
| **推理均衡** | — | **EPLB**(冗余专家) | 热门专家多放副本,推理期负载均衡 |

> **MoE 演进主线**:**粗专家+aux loss → 细粒度+共享专家(DeepSeekMoE)→ 无损失 bias 均衡(V3)→ 更稳门控+更狠量化+融合 kernel(V4)**。结构骨架始终是 DeepSeekMoE,V4 的功夫全在"门控稳、精度低、kernel 融合"上。

### 2.5 旁支:MTP 的演进

MTP(Multi-Token Prediction)不是 MoE,但同属 V3 引入、V4 沿用的训练目标:

- **朴素**:只预测下一个 token
- **并行多头 MTP**(Gloeckle 2024):用 D 个独立输出头**并行**预测未来 D 个 token → 训练信号密,但丢了因果链
- **DeepSeek 串行 MTP(V3,V4 沿用)**:**串行**预测,保留**完整因果链**——第 k 个预测依赖前面所有深度。每个 MTP 模块 = 共享 embedding + 共享 output head + 一个 Transformer block + 投影 `M_k`

V4 depth=1,完全不改。

---

## 第三章 残差连接:从 x+F(x) 到 mHC

> V4 的另一个新组件。故事短:残差连接是深层网络能训起来的根本,但标准残差在超深+新结构下会数值不稳,V4 用"流形约束"治它。

**① 朴素残差(ResNet,He 2016)**:`x_{l+1} = x_l + F_l(x_l)`。简单有效,但只有一条"加法"通路。

**② Hyper-Connections(Zhu 2025)**:把残差流**扩宽**到 `n_hc×d`,引入三个动态映射 A/B/C:

```
X_{l+1} = B_l·X_l + C_l·F_l(A_l·X_l)
```

- 多了一条可学习的"残差混合"通路,表达力更强,且残差宽度与 hidden size 解耦
- **问题**:堆多层后 B_l 容易数值爆炸/塌缩,训练不稳

**③ mHC(Manifold-Constrained HC,Xie 2026,V4)**:把 B_l **约束在双随机矩阵流形(Birkhoff 多面体)**上——行和=列和=1、非负:

```
B_l ∈ M = { 行和=1, 列和=1, 非负 }     # Sinkhorn-Knopp 投影 20 步近似得到
```

- **谱范数 ‖B_l‖₂ ≤ 1** → 残差变换**非扩张**,信号不会越传越大
- **该集合对矩阵乘法封闭** → 深层堆叠也稳(B₁·B₂·… 还在流形里)
- A、C 用 Sigmoid 约束为非负有界,避免信号相消
- 参数"动态(依赖输入)+ 静态(可学偏置)"分解

> **主线**:残差从"固定加法" → "可学多通路(HC)" → "可学但被流形约束保稳(mHC)"。V4 靠 mHC 把超深模型训稳。

---

## 第四章 优化器:从 Adam 到 Muon

> V4 把大部分模块的优化器从 AdamW 换成 Muon。故事:**Adam 对矩阵参数不是最优,Muon 用矩阵正交化让更新方向更"正",收敛更快**。

**① Adam/AdamW**:对每个参数自适应学习率(一阶+二阶动量),通用、稳。但对权重矩阵这种 2D 参数,有更优结构可用。

**② Muon(Jordan 2024)**:观察到——对矩阵参数,**正交化后的梯度更新**收敛更快。做法:把动量缓冲做 **Newton-Schulz 迭代近似正交化**(往 U·Vᵀ 靠)再做更新。等效于在最速下降的 Stiefel 流形上走。

**③ "Muon is Scalable"(Liu 2025)**:把 Muon 扩到 LLM 规模,加上 weight decay、Nesterov 动量、更新 RMS 重缩放(复用 AdamW 学习率)、**QK-Clip**(防 attention logit 爆炸)。

**④ V4 的 hybrid Muon**:

- **hybrid Newton-Schulz**:前 8 步用系数 (3.4445,−4.7750,2.0315) 快速收敛,后 2 步用 (2,−1.5,0.5) 把奇异值精确钉在 1
- **不需要 QK-Clip**:因为 V4 直接对 Q/KV 做 RMSNorm,logit 不会爆
- 配套 **hybrid ZeRO**:为 Muon(需要完整梯度矩阵)定制分桶策略,MoE 梯度量化到 BF16 减半通信
- embedding/预测头/RMSNorm/mHC 静态参数仍用 AdamW

> **主线**:Adam(通用)→ Muon(矩阵正交化,快)→ 可扩展 Muon(加各种 trick)→ V4 hybrid(两段系数 + 去 QK-Clip + ZeRO 适配)。

---

## 第五章 数值精度:从 BF16 到 FP4

> DeepSeek 是低精度训练的激进推进者。V3 把 FP8 打通,V4 进一步到 FP4。

**① BF16(V2 时代)**:默认训练精度。

**② FP8(V3)**:V3 大篇幅做 FP8 训练——**细粒度分块量化**(tile-wise / block-wise scaling),FP8 GEMM,几乎砍半显存与带宽。难点是精度损失控制,V3 用精细的 scale 策略压住。

**③ FP4(V4)**:两类对象上 FP4:

- **MoE 专家权重**(MXFP4):专家权重占显存大头,FP4 收益最大
- **CSA indexer 的 QK 路径**:长上下文下 indexer 算量大,QK 全程 FP4 加速打分
- **无损 FP4→FP8 反量化**:FP8(E4M3)比 FP4(E2M1)多 2 个指数位,动态范围足够吸收 FP4 的细粒度 scale → 反量化不丢信息 → 可直接复用 V3 的 FP8 训练框架
- 训练时用 **QAT(量化感知训练)** 让模型适应量化;rollout/推理直接用原生 FP4 权重

> **主线**:BF16 → FP8(打通训练)→ FP4(专家 + indexer,无损反量化复用 FP8 栈)。

---

## 第六章 V4 现状:一个 token 的完整旅程

把上面所有演进汇成一个 token 走过 V4 一个 block 的全流程(V4-Pro 配置):

```
hidden h_t (d=7168)
   │
   ├─ mHC 残差混合 ── (Birkhoff 双随机 B + Sigmoid A/C + 动静态参数分解)
   │
   ├──► 【Attention 层】(按 layer 是 CSA 或 HCA 交错)
   │      │
   │      ├─ query 压缩:qr = h·W_DQ  (→ d_c=1536 潜向量,与 indexer 共享)
   │      │             q  = W_UQ · RMSNorm(qr)  (→ 128 头 × c=512)
   │      │
   │      ├─ [CSA 层] 块压缩(m=4,重叠):每 4 token → 1 个压缩条目 (c=512)
   │      │            + APE 位置偏置 + 逐维 softmax
   │      ├─ [HCA 层] 块压缩(m'=128,不重叠):每 128 token → 1 个
   │      │
   │      ├─ [仅 CSA] Lightning Indexer:从共享 qr 生成索引 query (64 头 × 128)
   │      │            I = Σ w·ReLU(q·k)  (FP4)  → top-k=1024 选块
   │      │
   │      ├─ 滑窗 SWA:额外 128 个未压缩 KV (每层都有)
   │      ├─ Attention Sink:可学 sink logit 加进 softmax 分母
   │      ├─ Q/KV RMSNorm(防 logit 爆炸)
   │      │
   │      └─ 共享 KV MQA → 分组输出投影(g=16 组)→ 逆 RoPE → attention 输出
   │
   ├──► 【MoE 层】(DeepSeekMoE)
   │      ├─ 1 共享专家(全开)
   │      ├─ 门控:√Softplus(h·e_i) → top-6 选 384 个 routed 专家
   │      │         + aux-loss-free bias(选谁用 s+b,权重用 s)+ Hash 路由(前 3 层)
   │      ├─ SwiGLU + clamp([-10,10])  (FP4 专家权重, MegaMoE2 融合 kernel)
   │      └─ 加回
   │
   └─ 输出 hidden (送下一 block)
```

---

## 第七章 vllm 代码映射速查

> V4 推理实现:`vllm/models/deepseek_v4/`(平台无关在 `attention.py`/`compressor.py`/`sparse_mla.py`/`common/`;平台相关在 `nvidia/`/`amd/`/`xpu/`;MoE 在各平台 `model.py`)。

**Attention 入口 `DeepseekV4Attention` (`attention.py:97`)**

| 演进概念 | 代码 |
|---|---|
| query 压缩潜向量 cQ(MLA 遗产的"低秩 query",V4 用来共享给 indexer) | `fused_wqa_wkv` 出 `qr`(`:199`)→ `q_norm`(`:207`)→ `wq_b` 升维(`:208`) |
| 滑窗 SWA(补块内细粒度) | `fused_wqa_wkv` 同出 `kv` → `_fused_qnorm_rope_kv_insert`(`:509`)写 `swa_cache_layer`(`:290`) |
| 块压缩(序列维压缩,V4 核心) | `compressor(...)`(`:474`)→ `DeepseekCompressor`(`compressor.py:177`):`overlap=compress_ratio==4`(`:216`)、`ape` 位置偏置(`:220`)、`fused_wkv_wgate`(`:229`)、`compress_norm_rope_store` 融合(`:375`) |
| Lightning Indexer(继承自 V3.2 DSA) | `self.indexer` 仅 `compress_ratio==4`(`:249`)→ `DeepseekV4Indexer`(`:663`):`wq_b`(共享 qr,`:695`)、`weights_proj`(逐头 w,`:702`)、indexer compressor(`:737`)、`indexer_op=SparseAttnIndexer`(`:748`)、FP4 cache(`:688`) |
| 共享 KV MQA + top-k | `forward_mqa(...)`(`:507`);HCA 走 C128A 全块稠密(`sparse_mla.py:303`) |
| 分组输出 + 逆 RoPE | `_o_proj`(`:366`)= inverse-RoPE + `wo_a`(bmm 分组,`:226`)+ `wo_b`(`:228`) |
| Attention Sink | `attn_sink` 参数(`:194`) |
| 部分 RoPE | `rope_head_dim=64`,`is_neox_style=False`(`common/rope.py:35`) |

**MoE `DeepseekV4MoE` (`nvidia/model.py:506`)**

| 演进概念 | 代码 |
|---|---|
| DeepSeekMoE(共享+routed) | `shared_experts`(`:584`)+ `FusedMoE/MegaMoE`(`:667`/`:629`) |
| √Softplus 门控(V4 改) | `scoring_func="sqrtsoftplus"`(`:536`) |
| aux-loss-free(V3 bias trick) | `e_score_correction_bias`(`:574`),`noaux_tc`(`:573`) |
| Hash 路由(浅层) | `is_hash_moe`(`:558`)、`tid2eid` 查表(`:564`) |
| SwiGLU Clamp | `SiluAndMulWithClamp(swiglu_limit)`(`:125`) |
| FP4 + MegaMoE2 | `deep_gemm.fp8_fp4_mega_moe`(`:492`) |
| EPLB 冗余专家 | `n_redundant_experts`(`:610`) |

**决定每层类型的 config**:`compress_ratios[layer]` = 4(CSA)/ 128(HCA)/ 1(SWA-only)。

---

## 第八章 演进时间线总表

| 特性 | 起源 | V2 | V3 | V3.2 | **V4** |
|---|---|---|---|---|---|
| **Attention** | vanilla MHA | **MLA**(低秩潜向量压特征维) | 沿用 MLA | **DSA**(稀疏,token 级 top-k) | **CSA/HCA**(序列维块压缩 + 块级 top-k + MQA) |
| **位置编码** | 全维 RoPE | MLA 解耦 RoPE(k_R) | 同 | 同 | **部分 RoPE + 输出逆 RoPE** |
| **MoE 结构** | GShard 粗专家 | **DeepSeekMoE**(细粒度+共享) | 同 | 同 | 同(结构不变) |
| **MoE 均衡** | aux loss | aux loss | **aux-loss-free**(bias)+ seq-wise loss | 同 | 同 + EPLB |
| **MoE 门控** | softmax | sigmoid | sigmoid | sigmoid | **√Softplus** |
| **浅层** | 稠密 FFN | 稠密 FFN | 稠密 FFN | 稠密 FFN | **Hash 路由 MoE** |
| **残差** | x+F(x) | x+F(x) | x+F(x) | x+F(x) | **mHC**(Birkhoff 约束) |
| **优化器** | Adam | Adam | AdamW | AdamW | **Muon**(hybrid NS)+ AdamW(部分) |
| **精度** | BF16 | BF16 | **FP8** | FP8 | **FP4**(专家+indexer)+ FP8 |
| **MTP** | — | — | **串行 MTP**(depth=1) | 同 | 同(完全沿用) |
| **长上下文** | 短 | 中 | 128K(扩展) | 128K+DSA | **1M 原生** |

**两条贯穿始终的主线**:

1. **Attention** 一直在解决"长上下文效率":砍头数 → 压特征维(MLA)→ 稀疏(DSA)→ 压序列维+块稀疏(CSA/HCA)。**压缩的轴从特征维转向序列维。**
2. **MoE/训练** 一直在解决"又大又稳又快":细专家(DeepSeekMoE)→ 无损均衡(aux-loss-free)→ 更稳门控(√Softplus)+ 更低精度(FP4)+ 更融合 kernel(MegaMoE2)。**在 DeepSeekMoE 骨架上持续打磨门控、均衡、精度、kernel。**

---

*本笔记的架构与代码映射部分已读 vllm 源码确认;kernel 内部数值细节未下钻。如需对某一特性(如 MLA→CSA 的具体数学、或 Muon 的 Newton-Schulz)单开一篇深挖,可继续展开。*
