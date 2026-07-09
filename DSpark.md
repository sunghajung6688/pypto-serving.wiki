# DSpark 详细笔记:置信度调度的半自回归投机解码

> DSpark 是 DeepSeek 为 **DeepSeek-V4 服务系统**设计的投机解码(speculative decoding)框架,
> 已在生产中替换 V4 的 MTP-1 基线。它解决两大痛点:① 并行 drafter 的后缀接受率衰减;② 高并发下无脑验证浪费 batch 容量。
>
> 本文按 **背景 → 两大机制 → 训练 → 分析 → V4 生产部署 → 与 V4 架构的连接 → DeepSpec 代码映射** 展开,讲清每个设计的动机与数学。
> 依据:DSpark 论文(arXiv:2607.05147)+ DeepSeek-V4 架构。

---

## 目录

- [0. 一句话定位](#0-一句话定位)
- [1. 背景:投机解码与 drafter 架构](#1-背景投机解码与-drafter-架构)
  - [1.1 投机解码基本盘](#11-投机解码基本盘)
  - [1.2 自回归 drafter vs 并行 drafter](#12-自回归-drafter-vs-并行-drafter)
  - [1.3 DFlash:DSpark 的并行 backbone](#13-dflashdspark-的并行-backbone)
- [2. 机制一:半自回归生成](#2-机制一半自回归生成)
  - [2.1 核心矛盾](#21-核心矛盾)
  - [2.2 两阶段结构](#22-两阶段结构)
  - [2.3 Markov head](#23-markov-head)
  - [2.4 RNN head](#24-rnn-head)
- [3. 机制二:置信度调度验证](#3-机制二置信度调度验证)
  - [3.1 为什么要调度](#31-为什么要调度)
  - [3.2 Confidence head](#32-confidence-head)
  - [3.3 STS 校准](#33-sts-校准)
  - [3.4 Hardware-Aware Prefix Scheduler(算法 1)](#34-hardware-aware-prefix-scheduler算法-1)
  - [3.5 无损性保证](#35-无损性保证)
- [4. 训练](#4-训练)
- [5. 离线实验与关键分析](#5-离线实验与关键分析)
  - [5.1 主结果](#51-主结果)
  - [5.2 为什么并行能赢自回归(灵魂分析)](#52-为什么并行能赢自回归灵魂分析)
  - [5.3 深度、块长、延迟](#53-深度块长延迟)
  - [5.4 置信度头与校准](#54-置信度头与校准)
- [6. V4 生产部署](#6-v4-生产部署)
  - [6.1 Draft 模型配置](#61-draft-模型配置)
  - [6.2 训练系统工程](#62-训练系统工程)
  - [6.3 调度器落地:异步因果屏障](#63-调度器落地异步因果屏障)
  - [6.4 变长执行:与 V4 kernel 的接口](#64-变长执行与-v4-kernel-的接口)
  - [6.5 生产指标](#65-生产指标)
- [7. 与 V4 架构的连接](#7-与-v4-架构的连接)
- [8. 代码映射:DeepSpec 实现详解](#8-代码映射deepspec-实现详解)
  - [8.1 仓库结构速览](#81-仓库结构速览)
  - [8.2 draft 模型组装](#82-draft-模型组装)
  - [8.3 Markov / RNN head](#83-markov--rnn-head)
  - [8.4 三损失](#84-三损失)
  - [8.5 confidence head + 评估 + 投机验证](#85-confidence-head--评估--投机验证)
  - [8.6 哪些论文组件不在 DeepSpec](#86-哪些论文组件不在-deepspec)
- [9. 相关工作区分](#9-相关工作区分)
- [10. 一页纸总结](#10-一页纸总结)

---

## 0. 一句话定位

> **DSpark = "并行 backbone(高容量首 token)+ 轻量串行头(治后缀衰减)" 的半自回归 drafter,配上"置信度头 + STS 校准 + 硬件感知贪心调度器"的按需验证。**
> 它把并行模型的高首 token 容量和自回归模型的后缀连贯性结合起来,再用负载感知调度把验证算力只花在值得的 token 上,在 V4 生产环境把"吞吐-交互性"Pareto 前界整体外推。

---

## 1. 背景:投机解码与 drafter 架构

### 1.1 投机解码基本盘

LLM 自回归生成:每 token 一次完整 forward,延迟正比于输出长度。**投机解码**用轻量 draft 模型 `M_d` 加速目标模型 `M_t`:

- 每个解码周期,draft 提出 γ 个候选 token `x_1..x_γ`
- 目标模型一次 forward 验证全部,按拒绝采样接受最长一致前缀,并补一个 bonus token
- 位 k 接受概率:`min(1, p_t_k(x_k) / p_d_k(x_k))`;左到右,首位拒绝则丢弃后续全部

**每 token 平均延迟**:

```
L = (T_draft + T_verify) / τ        (τ = 每轮接受数)
```

三个加速杠杆:**降 T_draft(草稿更快)、提 τ(草稿更准)、降有效 T_verify(验证更聪明)**。验证是并行的且接受规则精确保持目标分布 → **无损加速**。

### 1.2 自回归 drafter vs 并行 drafter

drafter 设计决定 `T_draft` 与 `τ` 的权衡:

| | **自回归 drafter**(Eagle3) | **并行 drafter**(DFlash/Medusa) |
|---|---|---|
| 生成方式 | 顺序,每位依赖前面已采样 token | 一次 forward 出全部 γ 个 |
| `T_draft` | ∝ γ(线性,随块长增长) | ≈ O(1)(与块长几乎无关) |
| 块长/深度 | 被迫用**短块 + 浅网络** | 可用**长块 + 深网络** |
| 块内依赖 | 有(显式条件) → τ 高 | **无**(各位独立预测)→ 后缀 τ 衰减 |
| 典型补救 | tree verification(多路径,但验证 token 多伤吞吐) | — |

**并行 drafter 的致命伤——多峰碰撞**:每位独立预测,当上下文有多种合理续写(如 "of course" 和 "no problem"),它会输出**不一致的组合**("of problem" / "no course"),因为每位是对"所有可能前驱"边缘化,而不是条件于实际采样的那个 → 接受率沿块快速衰减。

### 1.3 DFlash:DSpark 的并行 backbone

DSpark 的并行阶段基于 DFlash(state-of-the-art 并行 drafter),其核心是 **KV 注入**:

```
# 预fill 时,从目标模型若干层抽 hidden state,拼接投影成上下文特征
H_ctx = RMSNorm( W_c · [H^(l1); ...; H^(lm)] )        # W_c ∈ R^{d×md}

# 注入 draft 每一层的 K/V(沿序列维拼接)
K_i = [ W_K_i · H_ctx ;  W_K_i · H_d ]
V_i = [ W_V_i · H_ctx ;  W_V_i · H_d ]
```

- 块内所有位**双向**互相 attend,并 attend 注入的目标上下文
- draft 共享目标模型的 embedding 和 LM head(都冻结)
- 输入:一个 anchor token + γ 个 mask token → 一次 forward 出所有 mask 位的 logits

> 因为草稿只需一次 forward(无论块长),DFlash 在同等延迟预算下能用**更深网络 + 更大块**。这为 DSpark 的"高容量首 token"打下基础。

---

## 2. 机制一:半自回归生成

### 2.1 核心矛盾

并行 drafter 的优势(O(1) 延迟、深网络、长块)和劣势(块内无依赖、后缀衰减)同源:**独立预测**。要治后缀衰减,必须引入块内依赖;但加依赖又不能牺牲并行速度。

### 2.2 两阶段结构

DSpark 把草稿生成拆两段:**重并行 backbone + 轻串行头**。

```
并行阶段:backbone(基于 DFlash)一次 forward
         → hidden h_1..h_γ  和  基础 logits U_1..U_γ

串行阶段:给每位加一个"依赖块内前缀"的转移偏置 B_k(x_0, x_<k, x_k),
         用自回归分解诱导块内的因果分布:
         P(X | x_0) = Π_{k=1..γ} p_k(x_k | x_0, x_<k)
         p_k(v) = exp( U_k(v) + B_k(x_0, x_<k, v) )
                  / Σ_{u∈V} exp( U_k(u) + B_k(x_0, x_<k, u) )
```

- `x_0` = 上一轮验证产生的 anchor/bonus token
- `U_k` = 并行 backbone 在位 k 的基础 logit
- 推理时按 `p_k(·|x_0, x_<k)` **从左到右采样**
- 串行段必须很轻(`T_sequential ≪ T_parallel`),保证总 draft 延迟仍由并行阶段主导

> **对 DFlash 的小改动**:原本"anchor + γ 个 mask,只预测 mask 位";DSpark 把 anchor 也当第一个预测位 → γ 个输入(anchor + γ−1 mask)产出 γ 个 draft logits,**省一次预测**。

串行头有两种实例:

### 2.3 Markov head

最简形式,`B_k` 只依赖上一个 token,退化为一阶转移 `B(x_{k-1}, x_k)`。理论上是个 `V×V` 矩阵,用**低秩分解**近似:

```
B = W1 · W2 ,   W1 ∈ R^{V×r} ,  W2 ∈ R^{r×V}      (默认 r=256)
B(x_{k-1}, ·) = W1[x_{k-1}] · W2  ∈ R^V            # W1 当 embedding 查表,W2 当 logit 投影
```

- 存储和每步计算都小,大词表下串行循环也高效
- **直觉**:位 1 采样出 "of" 后,Markov head 在位 2 抬升 "course"、压低 "problem" → 治多峰碰撞

### 2.4 RNN head

Markov head 只记一步。RNN head 维护递归状态 `s_k` 累积块内**全部前缀**:

```
输入向量:z_k = [ s_{k-1} ; W1[x_{k-1}] ; h_k ]  ∈ R^{2r+d}     # 状态 + 上token embedding + backbone hidden
门控更新:s_k = σ(W_g z_k) ⊙ s_{k-1} + (1−σ(W_g z_k)) ⊙ tanh(W_c z_k)
转移偏置:B_k(x_<k, ·) = W2^T · tanh(W_o z_k)
```

- `W_g, W_c, W_o ∈ R^{r×(2r+d)}` 由单个线性投影切分成 gate/candidate/output
- `s_0 = 0`
- 实验上**相对 Markov 只小幅提升**(主要在更长块),但实现复杂、部署性差 → **Markov 是默认**

---

## 3. 机制二:置信度调度验证

### 3.1 为什么要调度

半自回归让 DSpark 能高效产生大块。但"产生更多 draft token"≠"端到端更快"。无脑验证整块在高并发下**反而降吞吐**。两个交织因素:

- **数据侧**:接受率随域变化大。结构化文本(代码)接受率高,开放式 chat 低
- **系统侧**:验证一个额外 token 的代价随负载变。轻载时被拒也几乎免费;**重载时每个不必要的验证都占用本可服务别的请求的 batch 容量**

理想验证长度因**域(数据)**和**负载(系统)**两轴而变。DSpark 需要:**把目标模型算力只路由到期望回报最高的 token**。

### 3.2 Confidence head

给每个 draft 位输出标量 `c_k ∈ (0,1)` = "**前缀都被接受的前提下,本位被目标验证接受的条件概率**":

```
c_k = σ( w^T · [ h_k ; W1[x_{k-1}] ] )            # 轻量线性投影 + sigmoid
       ↑ backbone hidden   ↑ 上一个 draft token 的 Markov embedding

监督信号(解析接受率):
c*_k = 1 − ½ · ‖ p_d_k − p_t_k ‖₁                 # 草稿/目标分布的 TV 距离 = 接受率
```

> 用 TV 距离当软标签很巧妙:投机解码的每步接受概率正好是 `1 − ½TV`(Leviathan 2023),所以 `c*_k` 就是真实接受率的解析形式。

### 3.3 STS 校准

**问题**:基于阈值的启发式(以前的工作)只需 confidence 能**正确排序**;但 DSpark 的硬件感知调度**需要累积接受概率的绝对量级**(用来算期望接受长度 τ)。神经置信度通常**过度自信**(ECE 3–8%),直接用会扭曲吞吐估计 → 调度次优。

**Sequential Temperature Scaling(STS)**:

- 由链式法则,位 k 的 prefix 接受 = 累积乘积 `Π_{i≤k} c_i`
- 在 held-out 验证集上,**从左到右逐位**校准这个累积乘积
- 每位 k 做 1D 网格搜索,找使**累积乘积 ECE 最小**的温度标量,**已校准的前面各位保持固定**
- 温度缩放是**保序变换**:只修正概率幅度去匹配经验接受率,不破坏 confidence head 学到的排序

效果:平均 ECE 从 3–8% 降到 ~1%。

### 3.4 Hardware-Aware Prefix Scheduler(算法 1)

把"每个请求验证多长"建模成**全局吞吐最大化**。

设一批 R 个活跃请求,请求 r 的逐位置信度 `c_{r,1..γ}`,验证长度 `ℓ_r ∈ {0..γ}`:

```
前缀存活概率:   a_{r,j} = Π_{i≤j} c_{r,i}           # 单调不增
batch 大小:     B = Σ_r (1 + ℓ_r)                   # 送目标模型的 token 总数
期望接受数:     τ = Σ_r ( 1 + Σ_{j=1..ℓ_r} a_{r,j} )
引擎吞吐曲线:   SPS(B) = 引擎在 batch B 下的步/秒    # 初始化时 profile 一次,存成 cost table
目标:          maximize  Θ = τ · SPS(B)
```

**贪心求解**(Algorithm 1):

```
1. 每个请求算前缀存活 a_{r,j}
2. 构候选空间 E = {(r,j) | a_{r,j} > 0},按 a_{r,j} 全局降序排
3. 初始化 ℓ_r=0, B=R, τ*=R, Θ_best = R·SPS(R)
4. for 每个 (r,j) ∈ E(按序):
       ℓ_r = j;  B += 1;  τ* += a_{r,j}
       Θ = τ* · SPS(B)
       if Θ > Θ_best:  更新最优 ℓ*
       else:           break                      # early-stop
5. return 达到 Θ_best 的 (ℓ*_1..ℓ*_R)
```

**为什么贪心有效**:`a_{r,j}` 对 j 单调不增 → 把请求 r 的验证长度从 j−1 扩到 j 的边际增益正好是 `a_{r,j}`。单调性保证"按 a_{r,j} 全局排序选 token"**自然尊重块内前缀依赖**(不会先选后位再选前位)。若 B 固定,最优分配就是从全局池里贪心选存活概率最高的 draft token。

**动态定 B**:沿这条贪心 admission 路径逐个 admit token,每次查 SPS 表更新 Θ,找使 Θ 最大的截止点。

### 3.5 无损性保证

**无损投机解码严格要求"非预期性(non-anticipating)":admission 决策不能依赖未来候选 token**(否则引入选择偏差,破坏目标分布精确恢复)。

- DSpark 的 confidence head 用了"上一个采样 token"的 Markov 特征 → 算下一个存活概率 `a_{r,k+1}` 需要实际候选 `x_{r,k}`
- 若做**回顾式全局搜索**,会把 `x_{r,k}` 泄漏进位 k 的 admission 决策 → 违反无损(论文附录 A 有具体反例)

**解法:early-stop**。当 Θ 一跌就立即 break → 截断决策只依赖"到当前步为止"的前缀,与未来 token 隔离 → 精确恢复目标分布。

> 注意:这种逐步 early-stop **当且仅当 Θ 单峰时**给全局最大吞吐,这隐含假设 SPS 曲线平滑衰减。真实硬件的非平滑特性在第 6.3 节工程化处理。

---

## 4. 训练

- 冻结目标模型;draft 共享目标模型的 embedding 和 LM head(冻结),只训 **backbone + 串行头 + confidence head**
- 训练时从每个目标序列随机采多个 anchor 位置,组成 γ-token 块
- **逐位加权** `w_k = exp(−(k−1)/γ)`:强调块内前位(前缀验证下前位杠杆最高)

三个损失加权组合(默认 `α_ce=0.1, α_tv=0.9, α_conf=1.0`):

```
L_ce  = −Σ_k w_k · log p_d_k(x*_k)                 # 交叉熵:预测正确 token
L_tv  =  Σ_k w_k · ‖ p_d_k − p_t_k ‖₁              # TV 分布匹配:直接最大化接受率
                                                     #  (每步接受率 = 1 − ½TV)
L_conf = −Σ_k w_k · ( c*_k log c_k + (1−c*_k) log(1−c_k) )   # confidence head 的 BCE

L = α_ce·L_ce + α_tv·L_tv + α_conf·L_conf
```

> `L_tv` 直接对齐接受率(因为接受率 = 1−½TV),`α_tv=0.9` 远大于 `α_ce=0.1`,说明训练**重在"草稿分布贴近目标分布"而非硬预测正确 token**——这对投机解码的接受率更关键。

---

## 5. 离线实验与关键分析

### 5.1 主结果

设置:块长 γ=7,DSpark/DFlash 5 层,Eagle3 1 层(TTT horizon 7),同一框架同一数据重训,温度 1.0,non-thinking 模式。离线评估**关掉调度器**(固定块长),纯粹比 draft 质量。

| 目标模型 | vs Eagle3 | vs DFlash |
|---|---|---|
| Qwen3-4B | macro 均接受长度 **+30.9%** | **+16.3%** |
| Qwen3-8B | **+26.7%** | **+18.4%** |
| Qwen3-14B | **+30.0%** | **+18.3%** |
| Gemma4-12B | 跨家族一致增益 | — |

**域效应**:结构化任务(Math ~5.57、Code ~5.12)接受长度天然高于开放 chat(~3.49)→ 静态验证长度必然在 chat 尾部浪费算力 → 直接动机置信度调度。

### 5.2 为什么并行能赢自回归(灵魂分析)

这节是全文最精彩的洞察,用**逐位条件接受率**(Figure 2)解释反直觉现象:并行 drafter 总体能赢自回归。

指标定义:对位 k,分母只统计"前 1..k−1 位都被目标接受"的实例,算其中位 k 也被接受的比例 → **剥离前面拒绝的惩罚,揭示位 k 本身的预测质量**。

**① 首位的容量优势**:
- 位 1 两种架构都只基于目标上下文预测下一个 token,差异纯来自**架构容量**
- 自回归(Eagle3)受 `O(γ)` 延迟所限只能**浅网络**;并行(DFlash)`O(1)` 延迟能用**深网络**
- → 位 1 并行显著更高(Math 0.88 vs 0.81;Chat 0.72 vs 0.53)
- **投机解码是严格前缀生存,首位一拒整块作废** → 首位杠杆最高 → 这个初始优势被**不成比例放大**到最终接受长度
- 这解释了"为什么并行尽管后位衰减,总体仍赢自回归"

**② 后位的独立性局限**:
- 位 2–7:前 token 锁定语义路径后,后续 token 更可预测
- 自回归利用这种条件确定性,条件接受率**维持甚至上升**(Chat 0.53→0.74)
- 并行因为每位"对所有可能前驱边缘化",频繁提出不一致后缀(多峰碰撞)→ **快速衰减**(Code 0.87→0.78;Chat 0.72→0.63)

**③ DSpark 的解**:
- 继承并行 backbone 的高首位(Math 起始 0.93)
- 轻量串行头治住后缀衰减
- → **全程高位平稳的条件接受率**

> **设计目标由此清晰**:并行 backbone 出高位首 token + 自回归式依赖建模保后缀连贯 = DSpark。

### 5.3 深度、块长、延迟

- **深度(Figure 3)**:DSpark 层数 1→5 性能单调升,1→2 增益最大。**2 层 DSpark > 5 层 DFlash**(全域)→ 串行建模的参数效率极高,比堆深并行层更划算
- **块长(Figure 4)**:固定 5 层,γ∈{4,8,12,16}。DSpark 全程优于 DFlash,**优势随 γ 扩大**(γ=7:Math +16%、Code +15%、Chat +18%;γ=15:+30%、+26%、+22%)——因为纯并行衰减使长块边际效用递减,DSpark 治住衰减后增益放大
- **延迟开销**:串行采样循环在 batch=128 下仅加 0.2%–1.3% 全轮延迟(目标验证主导),却换最多 30% 接受长度提升
- **RNN vs Markov**:RNN 仅在更长块小幅胜出 → Markov 默认

### 5.4 置信度头与校准

- **阈值扫描(Figure 5)**:抬阈值裁掉本会被拒的 token,总接受率上升。Chat 最明显(45.7%→95.7%),Math(76.9%→92.5%)、Code(67.6%→92.0%)较温和——chat 高熵,定长验证最浪费
- **可靠性图(Figure 6)**:原始 confidence 判别力强(AUC 0.81–0.90)但过度自信(ECE 3–8%);STS 校准后 ECE ~1%,prefix 存活估计可靠

---

## 6. V4 生产部署

DSpark 与 DeepSeek-V4-Flash / V4-Pro(preview)协同部署,替换 MTP-1。

### 6.1 Draft 模型配置

- 并行 backbone:**3 层 MoE + mHC + 滑窗注意力 128**(直接复用 V4 的组件!)
- 最大块长 γ=5
- 串行头:Markov head
- confidence head 端到端训练后用 STS 校准

### 6.2 训练系统工程

训练 draft 需要目标模型的输出分布做监督。在全文档上下文上同时跑两个模型,显存和通信开销巨大。两个优化(HAI-LLM 框架):

- **Hidden state 通信**:跨 worker 传目标模型全词表 logits(V≈10⁵)是带宽瓶颈。改为**临时缓存目标模型前向激活,只传 LM head 前的 hidden state**,LM head 投影只在 draft worker 上对采样的目标位置本地执行 → 每 token 通信降到 `O(d)`
- **Anchor-bounded 序列打包**:为把 draft 计算成本与目标上下文长度解耦,从训练序列采样固定数量 draft anchor,把这些孤立预测块打成稠密 batch。用 **token 级 attention index** 而非标准 2D mask 管理,保持跨多序列/多 anchor 的精确因果 mask,避免标准 padding 的计算/显存开销

### 6.3 调度器落地:异步因果屏障

Algorithm 1 理论上无损,但直接上生产暴露**两个与真实基础设施的冲突**:

**冲突 1:SPS(B) 不平滑**。真实硬件吞吐曲线是**阶梯状、离散**的(有 cliff),不是平滑单峰。early-stop 会陷局部最优。

**冲突 2:与 ZOS/CUDA graph 冲突**。ZOS(Zero-Overhead Scheduling)要求**下一步的 batch 大小在本步结束前就确定**;同步调度(每步动态定验证长度)会卡 GPU 流水线,也破坏连续 CUDA graph replay。

**解法——异步 + 两步延迟的"因果屏障"**:

- 用**两步前**的 confidence head 输出**近似**即将到来的验证容量,只用来确定**动态截断长度 K**(batch 容量上限)
- 当前步的候选 token **仍严格按最新、实时的累积置信度排序**
- 整体变成"动态 top-K 选择":K 来自两步前,排序来自当前

**为什么这样能保无损?**

- 若用回顾式全局搜索(为绕开硬件 cliff 去掉 early-stop),正常会泄漏未来 token → 违反无损
- 但这里的"全局搜索只评估两步前的历史预测",admission 决策与当前 token `x_{r,k}` 的实现**隔离**
- → 截断长度只依赖两步前的信息,**两步延迟天然形成因果屏障**,既绕开硬件 cliff 最大化物理吞吐,又保住目标分布精确恢复

这个设计很精妙:**用时间延迟换因果隔离**,把"理论要求前向因果"和"工程需要回顾搜索"统一了。

### 6.4 变长执行:与 V4 kernel 的接口

动态调度让一个 batch 内 query 长度可变。标准 decode kernel 为定长 query 优化,朴素处理变长会因 padding 严重欠利用 GPU。

**解法:物理执行与逻辑序列追踪解耦**:

- 计算 kernel 里,所有请求的所有 token **拍平成独立元素**同等处理
- 复杂的序列内依赖通过 sparse attention 实现里的一个 **marker tensor** 表达
- **具体到 V4 架构,只需改 `index-attention` 和 `compress` 两个 kernel** 就能支持变长路由,动态调度器无缝运行无低层开销

> 这两个 kernel 正是 **V4 CSA 的 Lightning Indexer 和块压缩器**!DSpark 的变长验证直接复用并修改了 V4 注意力的核心 kernel。这是 DSpark 与 V4 架构最直接的工程接口。

### 6.5 生产指标

对比 MTP-1(前生产基线,单 token;多 token 静态 drafter 在高并发下因验证开销过大而弃用)。散点是真实流量遥测,实线是拟合前界。

**吞吐-交互性 Pareto 前界(Figure 7)**:

| 引擎 | 中等 SLA | 严 SLA(基线崩溃区) | 同等吞吐下 per-user 加速 |
|---|---|---|---|
| **V4-Flash** | 80 TPS 下吞吐 **+51%** | 120 TPS 下 MTP-1 只能小 batch,DSpark 名义 **+661%** 吞吐 | **+60%~85%** |
| **V4-Pro** | 35 TPS 下吞吐 **+52%** | 50 TPS 下名义 **+406%** | **+57%~78%** |

> 严 SLA 点应解读为"DSpark 扩展了可行交互前界",而非代表性倍数加速。**核心价值:把吞吐-交互性前界外推,解锁 MTP-1 达不到的严格交互档。**

**负载自适应(Figure 8)**:
- 中等并发(<200 Flash / <150 Pro):调度器借可用目标算力,把每请求验证预算从 MTP-1 的静态 2 token 扩到 **4–6 token** → 每次前向接受更多 → 吞吐涨
- 并发升高、目标容量饱和:调度器**平滑收紧**预算,在被消耗关键 batch 容量前裁掉低置信 draft token → 轻载榨干空闲算力,重载保住 batch 容量

**局限**:即使 prefix scheduler 最小化目标验证浪费,DSpark 仍需付固定 draft 侧成本产生初始 γ-block;对内在低接受的复杂查询,这笔开销不可回收。未来方向:draft 模型内 difficulty-aware early exit。

---

## 7. 与 V4 架构的连接

DSpark 不是孤立工作,它和 V4 深度咬合:

| 连接点 | 说明 |
|---|---|
| **Draft 模型复用 V4 组件** | backbone = 3 层 MoE + **mHC** + 滑窗注意力 128。mHC 是 V4 的流形约束残差连接 |
| **变长验证改 V4 kernel** | 只需改 CSA 的 **Lightning Indexer(index-attention)** 和**块压缩器(compress)** 两个 kernel |
| **替换 V4 的 MTP-1** | MTP-1 是 V4 论文里"完全沿用 V3"的 depth=1 MTP;DSpark 在 V4-preview 发布两周后取代之 |
| **服务 V4 的长上下文** | V4 的 1M 上下文 + CSA/HCA 使 decode 算力结构变化,DSpark 的变长验证正是为此优化 |

> 简言之:**DSpark 是 V4 推理服务层的投机解码,它既复用 V4 的模型组件(mHC/MoE),又适配 V4 的注意力 kernel(CSA 的 indexer/compress)来实现变长调度。**

---

## 8. 代码映射:DeepSpec 实现详解

> DeepSpec 是 DSpark 论文配套的开源**训练 + 评估**代码库,含 Eagle3 / DFlash / DSpark 三种 drafter。本节把论文概念逐处对应到实现(`file:line`),并诚实标注哪些论文组件**不在这个仓库**。
> 仓库结构:`deepspec/modeling/{dspark,eagle3}/`(draft 模型)、`deepspec/trainer/`、`deepspec/eval/`、`config/<algo>/`;入口 `train.py` / `eval.py`。下面以 Qwen3 目标为例(文件在 `deepspec/modeling/dspark/qwen3/`)。

### 8.1 仓库结构速览

| 目录 / 文件 | 职责 |
|---|---|
| `modeling/dspark/qwen3/modeling.py` | DSpark draft 模型(并行 backbone + Markov head + confidence head) |
| `modeling/dspark/markov_head.py` | VanillaMarkov / GatedMarkovHead / RNNHead |
| `modeling/dspark/loss.py` | 三损失(CE + TV + confidence BCE)+ 概率 τ 监控 |
| `modeling/dspark/common.py` | AcceptRatePredictor、anchor 采样、block mask、DSparkForwardOutput |
| `eval/dspark/draft_ops.py` | 推理期:生成 draft 块 + confidence logits + 静态阈值截断 |
| `eval/dspark/evaluator.py` | DSpark 评估器(propose→verify 接入) |
| `eval/base_evaluator.py` | 投机解码主循环 + 拒绝采样验证 |
| `eval/dspark/confidence_head.py` | 置信度评估侧(ECE / AUC / Brier 可靠性图 = Figure 6) |
| `config/dspark/dspark_qwen3_4b.py` | Table 1 的 Qwen3-4B 配置 |

### 8.2 draft 模型组装(`modeling/dspark/qwen3/modeling.py`)

| 论文概念 | 代码位置 |
|---|---|
| **DFlash 并行 backbone + KV 注入** `H_ctx = RMSNorm(W_c·[H^(l1);...])`(eq.2) | `:240-244` `self.fc`=W_c、`:245` `hidden_norm`=RMSNorm、`:373` 算 H_ctx |
| **每层 K/V 注入** `K=[W_K·H_ctx; W_K·H_d]`(eq.3) | `:103-112` `k_ctx/k_noise`、`v_ctx/v_noise` → `torch.cat([k_ctx,k_noise],dim=1)` |
| 注入用的目标层 `{l1,...,lm}` | `:225` `target_layer_ids`;Qwen3-4B 配 `[1,9,17,25,33]`(`config/...4b.py:14`) |
| **共享 + 冻结**目标的 embedding / LM head | `:270-283` `initialize_embeddings_and_head`(拷贝)、`:285-287` `set_embedding_head_trainable(False)` |
| **半自回归**:base logits + Markov 偏置 | `:482-487` `compute_logits` 出 base;`:488-493` `markov_head.apply_block_logits` 加偏置 |
| **推理期串行采样** | `:309-333` `sample_draft_tokens` → `markov_head.sample_block_tokens`(`:328-333`) |
| forward 返回 | `:518-525` `DSparkForwardOutput`(draft_logits / target_ids / eval_mask / confidence_pred / aligned_target_logits) |

> 块内双向 attend 由 `create_dspark_attention_mask`(`common.py:78-106`)实现:同一 anchor 块内双向、跨块隔离、context 段因果。这对应 DFlash"所有位互相 attend + attend 注入上下文"。

### 8.3 Markov / RNN head(`modeling/dspark/markov_head.py`)

| 论文公式 | 代码 |
|---|---|
| **Markov 低秩** `B = W1·W2`,`B(x_{k-1},·)=W1[x_{k-1}]·W2`(eq.5,r=256) | `:8-90` `VanillaMarkov`:`markov_w1=nn.Embedding(V,r)`(W1)、`markov_w2=nn.Linear(r,V)`(W2);`sample_block_tokens`(`:55-90`)是左到右采样循环 |
| **RNN head** `s_k=σ(W_g z)⊙s_{k-1}+(1−σ)⊙tanh(W_c z)`,`B_k=W2ᵀtanh(W_o z)`(eq.6) | `:125-284` `RNNHead`:`joint_proj=nn.Linear(2r+d,3r)`(`:145-147`,单投影切 gate/candidate/output);`_rnn_step`(`:149-173`);`s_0=0`(`:211`) |
| (论文未提的变体)Gated Markov | `:93-123` `GatedMarkovHead`:门 `σ(W·[h;W1[x]])`(`:105-113`)调制 prev embedding |
| 按 config 分发 | `:287-311` `build_markov_head(config)` 读 `markov_head_type` |

> Qwen3-4B 配置用 `markov_head_type='vanilla'`(即论文默认的 Markov head)。

### 8.4 三损失(`modeling/dspark/loss.py`)

| 论文 | 代码 |
|---|---|
| 位置加权 `w_k = exp(−(k−1)/γ)`(§3.3) | `:25-37` `_build_loss_weight_mask`:`exp(−pos/loss_decay_gamma)`。**注**:代码 `loss_decay_gamma=4.0` 是**独立超参**,**≠ block_size=7**(论文 γ 一处指块长、一处指衰减常数,符号复用易混) |
| `L_ce`(eq.9,α=0.1) | `:112-114` `F.cross_entropy` |
| `L_tv = ‖p_d−p_t‖₁`(eq.10,α=0.9) | `:73-87` `_compute_local_l1_term`(代码叫 l1,实为 TV 的 2 倍) |
| 接受率标签 `c*_k = 1−½‖p_d−p_t‖₁`(eq.8) | `:60-70` `_compute_accept_rate_3d` |
| `L_conf` BCE(eq.11,α=1.0) | `:157-163` `binary_cross_entropy_with_logits(confidence_pred, accept_rate_3d.detach())` |
| 合成 `L = α_ce·L_ce + α_tv·L_tv + α_conf·L_conf` | `:248-252`;分布式下 `×world_size`(`:288-292`) |
| (调度器要的)概率 τ 估计 `Σ(1+cumprod(accept))` | `:54-55` `tau_probabilistic`(训练期监控指标) |

> 训练用 `aligned_target_logits`(目标 LM head 前的 hidden 现算)做 TV 和 confidence 监督——正是论文 §5.1 的"hidden state 通信"优化:只传 hidden 不传全词表 logits。

### 8.5 confidence head + 评估 + 投机验证

| 论文概念 | 代码位置 |
|---|---|
| **confidence head** `c_k = σ(w·[h_k; W1[x_{k-1}]])`(eq.7) | 模块 `common.py:43-49` `AcceptRatePredictor`(单层 Linear→logit);input_dim=hidden+markov_rank(`modeling.py:262-267`);特征拼接 `[output_hidden; prev_embeddings]`(`modeling.py:506-513`,当 `confidence_head_with_markov=True`);逐位预测 `predict_confidence_step`(`modeling.py:292-307`) |
| **置信度评估侧**(ECE/AUC/Brier,Figure 6) | `eval/dspark/confidence_head.py:30-172` `PerPositionConfidenceMetrics`;`observe`(`:345-375`)用 `cumprod(sigmoid(conf_logits))` 对比真实 `accept_prefix_mask` |
| **投机验证 / 拒绝采样** `min(1, p_t/p_d)` + 前缀 cumprod | `eval/base_evaluator.py:243-258` `verify_draft_tokens`(`accept_prob=min(1,p_t/p_d)` → Bernoulli → `cumprod` 得前缀);`VerificationResult`(`:174-184`) |
| **投机解码主循环** propose→verify→commit | `eval/base_evaluator.py:307-441` `generate_decoding_sample`;DSpark propose 入口 `eval/dspark/evaluator.py:99-132` `_propose` → `eval/dspark/draft_ops.py:96-153` `build_dspark_proposal` |
| 推理期置信度截断(静态阈值 early-stop) | `draft_ops.py:82-93` `_confident_prefix_length`;`evaluator.py` 读 `args.confidence_threshold`(见 8.6) |

### 8.6 哪些论文组件**不在** DeepSpec(诚实标注)

全仓库 grep(`temperature_scaling / calibrat / sts / scheduler / SPS / prefix_sched / hardware`)确认:

- **STS(Sequential Temperature Scaling)校准(§3.2.1)**:**仓库内无**实现。仅 `eval.py:40` 一句注释"calibration metrics collected when threshold=0.0"。校准靠 8.5 的可靠性数据离线做 / 留在生产侧。
- **Hardware-Aware Prefix Scheduler(§3.2.2,Algorithm 1)**:**仓库内无** `SPS(·)` cost table、无全局贪心调度。评估只用**静态 `confidence_threshold`**(默认 0.0 = 不截断 = 定长验证)。
- **异步因果屏障、变长 V4 kernel(index-attention / compress)改造(§5.2-5.3)**:也都不在(属 V4 生产服务系统)。

> **结论**:DeepSpec 是**训练 + 离线评估**库——drafter 架构、三损失、confidence head 训练、拒绝采样验证、可靠性测量都在;论文的"服务侧"组件(STS、硬件调度、异步因果屏障、V4 kernel 变长改造)都不在其中。论文离线 Table 1(关掉调度器、定长验证)正好对应这个仓库能复现的部分。

### 配置数值(Table 1 的 Qwen3-4B,`config/dspark/dspark_qwen3_4b.py`)

`block_size=7`(γ)、`num_draft_layers=5`、`target_layer_ids=[1,9,17,25,33]`、`num_anchors=512`、`markov_rank=256`(r)、`markov_head_type='vanilla'`、`confidence_head_alpha=1.0`、`confidence_head_with_markov=True`、`loss_decay_gamma=4.0`、`ce_loss_alpha=0.1`、`l1_loss_alpha=0.9`;训练 `lr=6e-4`、`bf16`、10 epoch、global_batch=512、`torch_compile=True`。与论文 §4.1 一致(γ=7、5 层、r=256、α={0.1,0.9,1.0})。

---

## 9. 相关工作区分

DSpark 的"并行 hidden 上加串行头"并非首创,但关键区别在**能否提供精确的逐 token 概率**(投机解码拒绝采样所需):

| 方法 | 问题 |
|---|---|
| **CRF-NAT** | 也在并行 hidden 上放串行模块,但**全局归一化的配分函数**导致无法算精确逐 token 概率 |
| **CTC-drafter** | 把 CTC 输出层适配并行投机解码,但 alignment 路径的隐边际化使其**只能贪婪验证** |
| **Domino(CausalEncoder)** | 与 DSpark 的 RNN head 概念相似(并发工作) |
| **DFlare** | 用逐层融合解决条件瓶颈(并发工作) |

**DSpark 的解**:用**自回归分解**(局部 softmax 归一化,而非全局),既引入块内依赖,又能精确算出每位概率 → 满足无损拒绝采样。

---

## 10. 一页纸总结

```
问题:投机解码里,并行 drafter 快但后缀衰减;无脑验证整块在高并发浪费 batch 容量

DSpark 两招:

  ① 半自回归生成(治后缀衰减)
     并行 backbone(DFlash,深网络,高容量首 token)
       + 轻量串行头(Markov 默认 / RNN)注入块内依赖
       → p_k(v) = softmax( U_k(v) + B_k(前缀) )
     = 并行的首位容量 × 自回归的后缀连贯

  ② 置信度调度验证(治验证浪费)
     confidence head: c_k = P(本位存活 | 前缀接受),监督 c*_k = 1−½TV
       + STS 校准:逐位温度缩放,保序地修正累积乘积幅度(ECE→~1%)
       + Hardware-Aware Scheduler:最大化 Θ = τ·SPS(B)
         贪心按前缀存活 a_{r,j}=Πc 排序 admit + early-stop 保无损

训练:L = 0.1·L_ce + 0.9·L_tv + 1.0·L_conf,逐位加权偏前位

V4 生产:
  draft = 3 层 MoE + mHC + SWA128, γ=5, Markov
  调度异步化:两步前 confidence 定截断 K + 当前实时排序 = 动态 top-K
             两步延迟形成"因果屏障"→ 绕开硬件 cliff 同时保无损
  变长执行:flatten + marker tensor,只需改 V4 的 index-attention + compress kernel
  结果:V4-Flash 同等吞吐 per-user +60~85%;V4-Pro +57~78%;外推 Pareto 前界

关键洞见(逐位条件接受):
  位1 并行 > 自回归(O(1)延迟→深网络→高容量;首位杠杆最高→放大)
  位2-7 自回归 > 并行(条件确定性 vs 独立性→多峰碰撞衰减)
  DSpark = 并行高首位 + 串行治衰减 = 全程平稳
```

**三个一句话**:
1. **半自回归 = 并行 backbone 出高容量首 token,轻量串行头注入块内依赖治后缀衰减**;Markov 头(低秩 V×V)就够,RNN 只小幅胜出。
2. **置信度调度 = confidence head 预测前缀存活 + STS 校准绝对量级 + 硬件感知贪心调度器**最大化 `τ·SPS(B)`,early-stop 保无损。
3. **生产化靠"异步因果屏障"**:用两步前的 confidence 定截断、当前实时排序,既绕开阶梯状硬件曲线,又用时间延迟隔离出因果性保住无损;在 V4 上只需改 CSA 的 indexer/compress 两个 kernel 支持变长。

---

*本文基于 DSpark 论文(arXiv:2607.05147)。架构与算法部分已对照论文确认;第 8 节的 DeepSpec 代码映射已对照源码逐行核对(`modeling.py` / `markov_head.py` / `loss.py` / `eval/*` / 配置),并确认 STS 校准与硬件感知调度器不在此开源仓库(属生产侧)。V4 kernel 修改细节(index-attention/compress 的变长改造)仍停留在论文描述层面,未下钻到 vllm 实现。*
