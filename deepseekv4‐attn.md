# DeepSeek-V4 Attention 数学深挖:从 MLA 到 CSA/HCA

> 接续《DeepSeek-V4 全景》第一章。这篇只做一件事:**把 attention 的数学从头推到底**——
> vanilla MHA → MLA(V2)→ DSA(V3.2)→ CSA/HCA(V4),每一步都给出公式、维度、复杂度,以及"为什么必须这么改"。
> 最后代入 V4-Pro 真实配置,把一个 token 走完一层的张量形状全程列出来。
>
> 依据:V4 / V3.2 / V3 三篇论文 + vllm 实现(`vllm/models/deepseek_v4/`)。

---

## 0. 符号表

| 符号 | 含义 | V4-Pro 值 |
|---|---|---|
| `d` | hidden size | 7168 |
| `n` | 序列长度(token 数) | 最长 1M |
| `c` | 压缩 KV 条目维度(head_dim) | 512 |
| `cI` | indexer key 维度 | 128 |
| `n_h` | query 头数 | 128 |
| `nI_h` | indexer 头数 | 64 |
| `d_c` | query 压缩潜向量维度(q_lora_rank) | 1536 |
| `m` | CSA 压缩率 | 4 |
| `m′` | HCA 压缩率 | 128 |
| `k` | CSA top-k(选多少压缩块) | 1024 |
| `g` | 输出投影分组数(o_groups) | 16 |
| `d_g` | 每组中间维度(o_lora_rank) | 1024 |
| `n_win` | 滑窗大小 | 128 |
| `d_R` | RoPE 维度(qk_rope_head_dim) | 64 |

> 记法:`H ∈ R^{n×d}` 是 n 个 token 的隐状态;`⊙` 是逐元素积;`Softmax_row` 是沿指定轴归一化。

---

## 1. 第零层:vanilla MHA(基准)

`n_h` 个头,每头 head_dim `d_h`,每个 token 各头都有独立 K、V:

```
注意力:  o_t = Σ_{j≤t} Softmax( q_t · k_j / √d_h ) · v_j
KV cache(每 token): n_h × d_h × 2(K,V)         ← 与头数成正比
复杂度(每 query):  O(n · d_h)                    ← 与序列长度的 1 次方成正比
整层(每 token):    O(n² · d_h)                   ← 二次瓶颈
```

**两个痛点**:① KV cache 随头数线性涨;② 算力随序列长度二次涨。后续所有演进都在打这两点。

---

## 2. 第一层:MLA(V2)——低秩潜空间压缩

> **MLA 打的是痛点①**:KV cache 里"每 token 体积"太大。思路:**别缓存所有头的 K/V,缓存一个低秩潜向量,用的时候再重建。**

### 2.1 KV 联合低秩压缩

把所有头的 K、V **联合**下投影成一个低秩潜向量 `c_KV`:

```
c_KV = W_DKV · h_t        ∈ R^{d_c}          (d_c ≪ n_h·d_h)
k^C  = W_UK · c_KV        ∈ R^{n_h·d_h}      (用时上投影重建 key)
v^C  = W_UV · c_KV        ∈ R^{n_h·d_h}      (用时上投影重建 value)
```

**推理时只 cache `c_KV`(维度 d_c)**,重建 K/V 在算的时候现做。于是 cache 从 `n_h·d_h·2` 降到 `d_c`,质量却接近完整 MHA(因为重建出了多头)。

### 2.2 吸收技巧(MLA 真正的效率魔法)

decode 时其实**不用显式重建 K**。把 `W_UK` 吸收进 query:

```
q·k = q·(W_UK · c_KV) = (q·W_UK) · c_KV      ← 把 W_UK 折进 q,直接拿 c_KV 算
```

所以 decode 期间:cache 只存 `c_KV`,attention 是 `q'·c_KV`(`q' = q·W_UK` 预算好)。**K/V 都不显式存在 cache 里**。这是 MLA 又小又快还不掉质量的精髓。

### 2.3 为什么必须"解耦 RoPE"

RoPE 是位置相关的旋转,**没法被低秩 `W_UK` 吸收**——`q·W_UK` 折叠后,RoPE 的旋转结构会被破坏。所以 MLA 把 key 拆两段:

```
k_t = [ k^C_t  ;  k_R_t ]
       ↑低秩部分   ↑解耦的 RoPE 键
k_R_t = RoPE(W_KR · h_t)        ← 独立算、独立存,不进低秩
```

query 同理拆 `[q^C ; q_R]`。attention 时 RoPE 段走正常相对位置,低秩段走吸收技巧。**这就是"解耦 RoPE"的由来:低秩和 RoPE 不兼容,只能分两条通路。**

### 2.4 query 侧也做低秩压缩

```
c_Q = W_DQ · h_t   ∈ R^{d_c}     ← query 压缩潜向量
q^C = W_UQ · c_Q                 ← 上投影出多头 query
```

> **这一行是 V4 的遗产**:V4 虽然抛弃了 MLA 的 KV 低秩压缩,但**保留了 query 低秩压缩 `c_Q = W_DQ·h`**(vllm 里的 `q_lora_rank`),并且**让 attention 的 query 和 indexer 的 query 共享同一个 `c_Q`**。这就是 V4 `fused_wqa_wkv` 出 `qr` 的来历。

### 2.5 MLA 的复杂度:还是 O(n²),只是常数小

MLA 把"每 token 体积"压小了(cache 从 `n_h·d_h·2` → `d_c`),但 **token 数 n 没变,核心注意力仍 O(n²)**。

> **这是 MLA 的天花板**:它解决"单 token 太大",解决不了"token 太多"。长上下文一到 128K+,O(n²) 仍是墙。→ 催生 DSA。

---

## 3. 第二层:DSA(V3.2)——稀疏化

> **DSA 打的是痛点②**:O(n²) 算力。思路:**别让每个 query 看全部 token,先用轻量索引器挑最相关的 k 个,只对这 k 个做真注意力。**

### 3.1 Lightning Indexer 的打分公式

对 query `h_t` 和每个前序 token `h_s`,索引器打分:

```
I_{t,s} = Σ_{j=1..H_I}  w^I_{t,j} · ReLU( q^I_{t,j} · k^I_s )
```

- `q^I_{t,j} ∈ R^{d_I}`、`w^I_{t,j} ∈ R`(逐头权重)由 query 生成;`k^I_s ∈ R^{d_I}` 由前序 token 生成
- **为什么用 ReLU 而非线性 softmax/点积**:① ReLU 无指数,头少时可上 **FP8/FP4**,常量极小;② 它是个"正部核函数",比裸点积更有表达力

### 3.2 top-k 选择 + 核心注意力

```
取 k 个最高分:   S_t = { s : I_{t,s} ∈ Top-k(I_{t,:}) }
核心注意力:      u_t = Attn( h_t, {c_s : s ∈ S_t} )      ← 只对 k 个 token 算
```

### 3.3 复杂度

```
核心注意力:  O(n · k)         k≪n,大头降下来了
索引器本身:  O(n²)            ← 仍是二次!但头少 + FP8,常量极小,实测便宜
```

> DSA **没有渐近地击败 O(n²)**(索引器仍是二次),靠的是"常量小"赢实战。它架在 MLA 的 MQA 模式上(每个 latent KV 条目被该 token 所有 query 头共享)。

### 3.4 训练:对齐主注意力分布

索引器要"学会挑哪些 token",但不能直接拿到监督。DSA 用主注意力的真实分布当软目标:

```
p_{t,:} = L1norm( Σ_heads 主注意力分数 )              ← 主注意力跨头求和再归一化
稠密 warm-up:  L_I = Σ_t D_KL( p_{t,:} ‖ Softmax(I_{t,:}) )      ← 只练索引器,冻结其余
稀疏训练:      L_I = Σ_t D_KL( p_{t,S_t} ‖ Softmax(I_{t,S_t}) )  ← 只在被选集合上对齐
              + detach 索引器输入(索引器只被 L_I 训,主模型只被 LM loss 训)
```

> **这套训练范式被 V4 原样继承**(V4 训练流程里的"先 warm-up indexer 再上 sparse")。

---

## 4. 第三层:CSA(V4)——块压缩 + 块级稀疏

> **V4 的决断**:1M token 下,DSA 的索引器在 n 个 token 上打分(O(n²))还是扛不住,cache 里还得存 n 个 token。
> 解法:**先把 token 数大幅压下来(每 m 个压成 1 个),再稀疏**。索引器从"对 token 打分"升级为"对压缩块打分"。

### 4.1 Token 级压缩器(生成 C 和 Z)

对每个 token,投影出两组 KV 候选 `C_a,C_b` 和对应压缩权重 `Z_a,Z_b`(都是 `n×c`):

```
C_a = H·W_aKV ,  C_b = H·W_bKV       ∈ R^{n×c}
Z_a = H·W_aZ  ,  Z_b = H·W_bZ         ∈ R^{n×c}
```

> 两组(C_a/C_b)是为"重叠压缩"准备的。HCA 不重叠,只用一组。

### 4.2 重叠块压缩(核心数学)

把每 m 个 token 压成 1 个。对第 i 个压缩条目 `CComp_i ∈ R^c`:

```
[S_a ; S_b] = Softmax_row([ Z_a[本块 m 个] + B_a ;  Z_b[前块 m 个] + B_b ])    # 对 2m 个 logits 归一化
CComp_i = Σ_{j∈本块} S_a_j ⊙ C_a_j   +   Σ_{j∈前块} S_b_j ⊙ C_b_j
```

- `B_a, B_b ∈ R^{m×c}`:可学位置偏置(代码里叫 **APE**,Additive Positional Encoding),编码"块内第几个位置更重要"
- **逐维 softmax**:c=512 维各自独立决定块内 token 权重 → 细粒度学习加权,不是简单平均
- i=0 时 Z_b 补 −∞(没有前块)→ CComp_0 只用本块

#### 为什么"看 2m 个 token,净压缩却是 m:1"?(关键推导)

`CComp_i` 的 C_a 取本块 `[m·i, m·(i+1)−1]`,C_b 取**前块** `[m·(i−1), m·i−1]`。所以 `CComp_i` 实际聚合的是 `[m·(i−1), m·(i+1)−1]` 这 **2m** 个 token。

而 `CComp_{i+1}` 的 C_b 取 `[m·i, m·(i+1)−1]` —— **正好是 `CComp_i` 的 C_a 那一段**。这就是重叠:每个 token 块同时参与"自己块"(`CComp_i` 的 C_a)和"下一块"(`CComp_{i+1}` 的 C_b)两个压缩条目。

类比:**stride=m、kernel=2m 的可学习卷积/池化**。窗口 2m 但步长 m,相邻窗口重叠 m → 输出数 = n/m。于是净压缩比仍是 **m:1**,但每个条目能看到前后 2m 的上下文,信息更丰富。

```
token:      [0 1 2 3][4 5 6 7][8 9 10 11] ...        (m=4)
CComp_0:    ← C_a: 0..3 →                            (无前块)
CComp_1:    ← C_b: 0..3 (前块) | C_a: 4..7 (本块) →
CComp_2:                 ← C_b: 4..7 | C_a: 8..11 →
            (每块 token 参与两个 CComp;输出数 = n/4)
```

### 4.3 压缩 Indexer Keys

索引键走**另一套**压缩(独立参数,head_dim=cI=128):

```
KIComp ∈ R^{n/m × cI}        # 同样的重叠块压缩,只是维度 128
```

> 代码里 indexer 有**自己的** `DeepseekCompressor`(head_dim=128),和主 KV 的 compressor(head_dim=512)是两个独立模块。

### 4.4 Lightning Indexer(= DSA 公式,作用于块 + FP4)

索引 query 从**共享的 query 潜向量 `cQ_t`** 生成(V4 的效率改进:复用 MLA 遗留的 query 低秩):

```
cQ_t = h_t · W_DQ            ∈ R^{d_c}      ← 与 attention query 共享! (V4 新增的共享)
qI_t = cQ_t · W_IUQ          ∈ R^{nI_h × cI}
wI_t = h_t · W_w             ∈ R^{nI_h}     ← 逐头权重
I_{t,s} = Σ_h wI_{t,h} · ReLU( qI_{t,h} · KIComp_s )    ← 与 V3.2 DSA 逐字相同,只是 KIComp 是"块"而非"token"
CSprs_t = { CComp_s : I_{t,s} ∈ Top-k(I_{t,:}) }        ← Pro: k=1024
```

- **QK 乘法用 FP4**(MXFP4),index score 由 FP32 量化到 BF16 → top-k 提速 2×、召回 99.7%

> **V4 CSA = "块压缩 + DSA 索引器"**。索引器内核没动,只是粒度 token→block。

### 4.5 共享 KV MQA

从同一个 `cQ_t` 生成 attention query,然后对选中的 k 个压缩块做 MQA(每块**同时当 K 和 V**):

```
q_t = RMSNorm(cQ_t) · W_UQ   ∈ R^{n_h × c}       ← 多头 query
o_{t,i} = CoreAttn( query=q_{t,i},  key=CSprs_t,  value=CSprs_t )    ← i 是头;CSprs_t 是选中的 k 个块
```

### 4.6 分组输出投影(降算力)

`o_t ∈ R^{n_h·c} = R^{128·512=65536}`,直接投回 d=7168 太贵。**分组 + 低秩**:

```
分 g=16 组(每组 8 头,8×512=4096):
  每组:  o^G ∈ R^{4096}  →  wo_a  →  o^{G'} ∈ R^{d_g=1024}     ← 低秩瓶颈(1024 < 4096)
拼接:   [o^{G'}_1; ...; o^{G'}_16] ∈ R^{16·1024=16384}
输出:   →  wo_b  →  R^{d=7168}
```

**FLOPs 对比(每 token 输出投影)**:

| 方案 | 计算 | FLOPs |
|---|---|---|
| 直接投 | 65536 × 7168 | ≈ 470M |
| 分组低秩 | 16×(4096×1024) + 16384×7168 = 67M + 117M | ≈ 184M |

→ **约 2.5× 省算力**。代码里 `wo_a` 用 `is_bmm=True`(批量矩阵乘,按组并行)。

### 4.7 CSA 复杂度:**核心 O(k),与 n 无关!**

```
索引器:    O( (n/m)² )     ← 在 n/m 个块上打分(比 DSA 的 n² 小 m 倍)
核心注意力: O( k · c )      ← 只对 k=1024 个块算,与 n 完全无关!
压缩:      O( n·c )         ← 一次性,线性
```

> 这是 CSA 的杀手锏:**上下文从 4K 涨到 1M,每个 query 的核心 attention 算力不变(永远是 k=1024 个块)**。索引器虽是 (n/m)²,但常量小(FP4、头少),实战可控。

---

## 5. 第四层:HCA(V4)——激进压缩 + 稠密

HCA 是 CSA 的"重口"变体,三处不同:

```
① 单组 KV,不重叠:   C = H·W_KV,  Z = H·W_Z     (没有 C_b/Z_b)
② 压缩率 m′=128:     每 128 token → 1 个块       (≫ CSA 的 m=4)
③ 不稀疏,稠密:       对全部 n/m′ 个块做注意力
```

复杂度:`O(n · n/m′)`(每 query 扫全部 n/m′ 块)。1M 下约 8000 块,稠密也便宜。

> CSA = "温和压缩 + 稀疏"(贵而精,管远距离检索);HCA = "激进压缩 + 稠密"(廉而广,管中近距离)。**逐层交错**。

---

## 6. CSA vs HCA:1M 上下文实算对比

设 n = 1M token,V4-Pro 配置(m=4, m′=128, k=1024, c=512):

| 量 | CSA | HCA |
|---|---|---|
| 压缩后块数 | n/m = 250K 块 | n/m′ = 7812 块 |
| 核心 attention 每 query 扫多少块 | **k = 1024**(固定) | **7812**(全部) |
| 核心 attention 每 query FLOPs(粗略) | 1024 × 512 × 128 头 | 7812 × 512 × 128 头 |
| 索引器扫描 | 250K 块(打分) | 无 |
| 每 128 原始 token 产生的 cache 条目 | 32(CSA) + 1(HCA,同层交错时) | 1 |

对比 vanilla MHA 每 query 扫 1M token:CSA 核心是 **1M/1024 ≈ 1000 倍**的算力节省(核心部分),且**不随 n 增长**。

---

## 7. 位置编码深挖:部分 RoPE + 输出逆 RoPE

> 这块最容易看晕,单独讲清。**核心矛盾:压缩块兼作 value,会把绝对位置"污染"进输出;V4 用逆 RoPE 把它拧成相对位置。**

### 7.1 部分RoPE

每个 query / 压缩块的向量(维度 c=512)只对**最后 64 维**施加 RoPE,前 448 维不带位置(NoPE):

```
向量 = [ 448 维 NoPE  ;  64 维 RoPE ]
```

压缩块的位置 = **块起始位置** `(pos // m) · m`(同一块内所有 token 共享块起始位置,见 `compressor.py:337`)。

### 7.2 矛盾:value 路径带入绝对位置

核心 attention:`o_t = Σ_s α_{ts} · v_s`,其中 `v_s` 就是压缩块本身(含它那 64 维 RoPE(pos_s))。于是:

```
o_t 的 RoPE 段 = Σ_s α_{ts} · RoPE(pos_s)·(v_s 的 RoPE 段)
                ↑ 这是"按 attention 权重加和的、各自带不同绝对位置旋转的向量"
                  —— 绝对位置污染,且是不同旋转的混合,不干净
```

(query·key 那一路没问题:`q_t·k_s` 的 RoPE 段给出 `cos((pos_t−pos_s)ω)`,本就是相对位置,attention 权重 α 是对的。问题只在 value→output 这一路。)

### 7.3 逆 RoPE 修正

对输出 `o_t` 的 RoPE 段施加 **query 位置取负** 的旋转 `RoPE(−pos_t)`。利用 RoPE 旋转可加(`RoPE(a)·RoPE(b) = RoPE(a+b)`):

```
RoPE(−pos_t) · o_t 的 RoPE 段
= Σ_s α_{ts} · RoPE(pos_s − pos_t)·(v_s 的 RoPE 段)
                    ↑ 现在每个 value 贡献都按"相对 query 的距离"旋转 → 相对位置
```

**输出于是携带相对位置信息**(每个 KV 块的贡献与它和 query 的距离挂钩)。NoPE 的 448 维不受影响(本来就没位置)。

> **论文符号澄清**:V4 论文写"apply RoPE with position −i on o_{t,i}",这里的 `i` 在论文 eq.27 约定里其实是 **query token 的位置**(论文里 i=query、j=前序 token),而 `o_{t,i}` 的下标 i 又被复用成"头"——符号有歧义。**代码是真相**:`_o_proj(o, positions)`(`attention.py:366`)传入的是 token 的真实 `positions`,做的是 `RoPE(−query_position)`。所以正确理解是"**按 query token 位置取负做逆 RoPE**",不是按头索引。

### 7.4 为什么 MLA 用解耦、V4 用逆 RoPE?(对照)

- **MLA**:低秩 `c_KV` 不能吸收 RoPE → 把 RoPE 单独拎出来存 `k_R`(解耦)
- **V4**:压缩块同时当 K 和 V,RoPE 段会顺着 value 进输出 → 用逆 RoPE 把绝对拧成相对

两者都是"RoPE 与某种机制不兼容"的补丁,只是不兼容的来源不同。

---

## 8. 混合精度 KV cache 的比特布局(584B)

V4 的 KV cache 不是单一精度,而是 **BF16(RoPE 维)+ FP8(NoPE 维)+ scale** 混合(论文 §2.3.4):

```
每 token 的压缩 KV(c=512 = 448 NoPE + 64 RoPE):
  448 维 NoPE × 1 字节(FP8)  = 448 B
   64 维 RoPE × 2 字节(BF16) = 128 B      ← RoPE 要保留更高精度(位置敏感)
   1 个 FP8 scale             =   8 B
   ─────────────────────────────────────
   合计                        = 584 B / token
```

> 这就是 vllm 里 `fp8_ds_mla` 布局 `584` 的来历(`sparse_mla.py:106-108`)。RoPE 维用 BF16 是因为位置编码对精度更敏感;NoPE 维 FP8 够用。这是 V4 把 cache 压到 GQA8 基线 ~2% 的关键之一。

---

## 9. 代入 V4-Pro:一个 query 走完 CSA 层的张量全程

设单 token query `h_t ∈ R^{7168}` 在一个 CSA 层(compress_ratio=4):

```
h_t  ∈ R^{7168}
 │
 │  W_DQ ∈ R^{7168×1536}
 ▼
cQ_t ∈ R^{1536}                         ← query 压缩潜向量(MLA 遗产,共享给 attention+indexer)
 │
 ├──► attention query 分支
 │    RMSNorm(cQ_t) → W_UQ ∈ R^{1536×(128·512)}
 │    q_t ∈ R^{128×512}                  ← 多头 query
 │
 ├──► indexer query 分支(共享 cQ_t)
 │    W_IUQ ∈ R^{1536×(64·128)}
 │    qI_t ∈ R^{64×128}                  ← 64 头索引 query
 │    wI_t = h_t·W_w ∈ R^{64}            ← 逐头权重
 │
 ├──► 主 KV 压缩分支(compressor, head_dim=512, coff=2 重叠)
 │    C_a,C_b ∈ R^{512} ; Z_a,Z_b ∈ R^{512}   (每 token)
 │    → 重叠块压缩(m=4) → CComp ∈ R^{512} 每个 block,共 n/4 个
 │
 └──► indexer key 压缩分支(indexer.compressor, head_dim=128, coff=2 重叠)
      C,Z ∈ R^{128} (每 token) → KIComp ∈ R^{128} 每个 block,共 n/4 个

【打分 & 选块】
 I_{t,s} = Σ_h wI_{t,h}·ReLU(qI_{t,h}·KIComp_s)   (FP4)
 → Top-k=1024 选块 → CSprs_t ∈ R^{1024×512}

【滑窗 SWA】
 额外 128 个未压缩 KV(每层都有)→ R^{128×512}

【核心 MQA】
 o_t ∈ R^{128×512}  =  Attn( q_t,  key=value= CSprs_t ∪ SWA )
 (+ Attention Sink: Exp(z′_h) 加进 softmax 分母)
 (+ Q/KV RMSNorm 在 attention 前)

【分组输出 + 逆 RoPE】
 o_t → RoPE(−pos_t) 作用于 RoPE 段(逆 RoPE)
 → 分 16 组,每组 R^{4096} →wo_a→ R^{1024}
 → 拼 R^{16384} →wo_b→ R^{7168}                 ← attention 输出,加回残差
```

---

## 10. 代码对应速查

| 本篇数学 | vllm 代码 |
|---|---|
| `cQ_t = h·W_DQ`(query 低秩,MLA 遗产) | `fused_wqa_wkv` 出 `qr`(`attention.py:199`) |
| attention query 上投影 `q = W_UQ·cQ` | `q_norm`(`:207`)+ `wq_b`(`:208`) |
| 重叠块压缩(C_a/C_b、Z、APE、softmax-pool) | `DeepseekCompressor`(`compressor.py:177`):`overlap`(`:216`)、`ape`(`:220`)、`fused_wkv_wgate`(`:229`)、`compress_norm_rope_store`(`:375`) |
| indexer query 从共享 cQ 生成 | `DeepseekV4Indexer.wq_b`(`:695`),输入 `qr` |
| 逐头权重 `wI = h·W_w` | `weights_proj`(`:702`) |
| indexer key 压缩(独立 compressor, head=128) | `indexer.compressor`(`:737`) |
| `I=Σ w·ReLU(q·k)` + top-k + FP4 | `indexer_op = SparseAttnIndexer`(`:748`);`use_fp4_kv`(`:688`) |
| 共享 KV MQA + top-k | `forward_mqa`(`:507`);HCA 走 C128A 稠密(`sparse_mla.py:303`) |
| 分组输出投影(批量矩阵乘) | `wo_a`(`is_bmm=True`,`:226`)+ `wo_b`(`:228`) |
| 逆 RoPE(按 query 位置取负) | `_o_proj(o, positions)`(`:366`) |
| Attention Sink | `attn_sink` 参数(`:194`) |
| 滑窗 SWA(未压缩 KV) | `swa_cache_layer`(`:290`) |
| 压缩块位置 = `(pos//m)·m` | `compressor.py:337` 注释 |
| 混合精度 cache 584B | `sparse_mla.py:106-108`(fp8_ds_mla) |

---

## 11. 一页纸总结

```
演化主线(压缩的轴 + 稀疏的对象):

  vanilla MHA        O(n²),  cache ∝ 头数
      │  砍头数
  MQA / GQA          cache ∝ 1(或组数)
      │  压"特征维"
  MLA (V2)           cache = d_c(低秩潜向量);吸收技巧;解耦 RoPE
      │  但仍 O(n²) → 压不动"token 数"
      │  稀疏化(对 token 打分)
  DSA (V3.2)         核心 O(n·k);索引器 O(n²) 但常量小
      │  压"序列维" + 稀疏对象升格为"块"
  CSA/HCA (V4)       核心 O(k) 与 n 无关!cache = n/m 或 n/m′
                    + 共享 KV MQA + 分组输出 + 部分/逆 RoPE
                    + SWA + Sink + Q/KV RMSNorm + 混合精度 cache
```

**三个一句话**:
1. **MLA 压特征维,救不了 token 数;V4 改压序列维(块压缩),才打下 O(n)。
2. **CSA = 块压缩 + 把 DSA 的 Lightning Indexer 搬到块上打分 + 共享 KV MQA**;核心 attention 与 n 无关。
3. **逆 RoPE 是补丁**:压缩块兼作 value 会带入绝对位置,按 query 位置取负旋转,拧成相对位置。
