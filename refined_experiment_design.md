# 扩散推荐可控生成与可解释性增强实验设计方案
控制过程，只对比diffusion recmodel，motivation，具体问题，challenge。控制必要※，naive method不足。

## 0. 实验结果摘要 (Preliminary Results)

### 0.1 数据集统计

| Dataset | #Users | #Items | #Interactions | Avg.Len | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baby | 15,301 | 5,824 | 124,436 | 5.67 | 99.86% |
| Beauty | 15,603 | 8,693 | 139,559 | 8.42 | 99.90% |
| Clothing | 22,552 | 13,885 | 154,902 | 3.77 | 99.95% |
| Toys | 15,528 | 9,696 | 133,837 | 8.03 | 99.91% |

> **注**: 数据集来源于 Amazon Review 数据集，经过 5-core 过滤。Avg.Len 为平均序列长度。

---

### 0.2 主实验结果

以下展示了 **DiffuRec、DiQDiff、DreamRec** 三个 Backbone 在四个数据集 (Baby, Beauty, Clothing, Toys) 上，使用不同 Embedding Type 的 NDCG@20 与 HR@20 实验结果。

> **注**: 表中 <u>下划线</u> 表示次优结果，**加粗** 表示最优结果。"-" 表示实验未完成或未运行。

---

#### (1) Backbone: DiffuRec

| Dataset | | Baby | | Beauty | | Clothing | | Toys | |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Embedding** | | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 |
| ID (Base) | | 0.0274 | 0.0581 | 0.0615 | 0.1191 | 0.0156 | 0.0302 | 0.0544 | 0.1001 |
| MoRec | | - | - | 0.0697 | 0.1588 | 0.0296 | 0.0746 | - | - |
| UniSRec | | **0.0381** | **0.0880** | 0.0730 | 0.1649 | 0.0311 | 0.0776 | **0.0682** | **0.1613** |
| WhitenRec | | - | - | 0.0680 | 0.1511 | 0.0270 | 0.0684 | 0.0625 | 0.1426 |
| RLMRec | | 0.0292 | 0.0678 | - | - | 0.0177 | 0.0373 | 0.0572 | 0.1098 |
| LLMInit | | <u>0.0367</u> | <u>0.0823</u> | **0.0774** | **0.1671** | 0.0318 | 0.0802 | <u>0.0678</u> | <u>0.1548</u> |
| LLM-ESR | | 0.0135 | 0.0367 | <u>0.0759</u> | <u>0.1627</u> | <u>0.0319</u> | <u>0.0792</u> | 0.0660 | 0.1491 |
| AlphaFuse | | 0.0359 | 0.0801 | 0.0753 | 0.1656 | **0.0320** | **0.0792** | 0.0676 | 0.1538 |
| *AlphaFuse Impr. (vs ID)* | | *+31.0%* | *+37.9%* | *+22.4%* | *+39.0%* | *+105.1%* | *+162.3%* | *+24.3%* | *+53.6%* |

---

#### (2) Backbone: DiQDiff

| Dataset | | Baby | | Beauty | | Clothing | | Toys | |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Embedding** | | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 |
| ID (Base) | | 0.0277 | 0.0581 | 0.0621 | 0.1199 | 0.0164 | 0.0311 | 0.0558 | 0.1029 |
| MoRec | | 0.0345 | 0.0803 | 0.0687 | 0.1546 | 0.0281 | 0.0712 | 0.0617 | 0.1492 |
| UniSRec | | **0.0370** | **0.0872** | 0.0734 | 0.1641 | 0.0312 | 0.0783 | 0.0563 | 0.1086 |
| WhitenRec | | 0.0263 | 0.0623 | 0.0665 | 0.1539 | 0.0249 | 0.0627 | 0.0598 | 0.1371 |
| RLMRec | | 0.0246 | 0.0545 | 0.0610 | 0.1210 | 0.0180 | 0.0380 | - | - |
| LLMInit | | <u>0.0353</u> | <u>0.0804</u> | **0.0749** | **0.1622** | **0.0322** | **0.0804** | - | - |
| LLM-ESR | | 0.0350 | 0.0789 | 0.0741 | 0.1589 | - | - | <u>0.0656</u> | <u>0.1463</u> |
| AlphaFuse | | 0.0352 | 0.0776 | <u>0.0748</u> | <u>0.1610</u> | <u>0.0317</u> | <u>0.0788</u> | **0.0670** | **0.1551** |

> **注**: 表中 "-" 表示对应配置未运行或未完成。

---

#### (3) Backbone: DreamRec

| Dataset | | Baby | | Beauty | | Clothing | | Toys | |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Embedding** | | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 | NDCG@20 | HR@20 |
| ID (Base) | | 0.0015 | 0.0044 | 0.0013 | 0.0040 | **0.0009** | **0.0028** | 0.0016 | 0.0044 |
| MoRec | | 0.0021 | 0.0042 | 0.0013 | 0.0042 | 0.0005 | 0.0014 | 0.0013 | 0.0027 |
| UniSRec | | 0.0012 | 0.0035 | - | - | 0.0005 | 0.0012 | 0.0012 | 0.0037 |
| WhitenRec | | **0.0051** | **0.0139** | **0.0027** | **0.0072** | 0.0008 | 0.0024 | <u>0.0017</u> | <u>0.0052</u> |
| RLMRec | | - | - | 0.0006 | 0.0017 | 0.0005 | 0.0013 | 0.0007 | 0.0015 |
| LLMInit | | - | - | <u>0.0014</u> | <u>0.0026</u> | - | - | 0.0009 | 0.0028 |
| LLM-ESR | | - | - | 0.0007 | 0.0017 | 0.0006 | 0.0015 | **0.0018** | **0.0044** |
| AlphaFuse | | <u>0.0023</u> | <u>0.0059</u> | 0.0011 | 0.0031 | <u>0.0009</u> | <u>0.0027</u> | 0.0013 | 0.0034 |

> **注**: DreamRec 在所有配置下表现均较差，整体显著低于 DiffuRec 与 DiQDiff。

---

### 0.3 关键发现

1. **Semantic Embedding 普遍优于 ID Embedding**：在 DiffuRec 上，所有语义嵌入方法在大多数数据集上都显著超过 ID baseline。

2. **DiffuRec 上的提升最为显著（以 AlphaFuse 相对 ID 为例）**：
   - Clothing 数据集：NDCG@20 提升 **+105.1%**，HR@20 提升 **+162.3%**
   - Baby 数据集：NDCG@20 提升 **+31.0%**，HR@20 提升 **+37.9%**
   - Beauty 数据集：NDCG@20 提升 **+22.4%**，HR@20 提升 **+39.0%**
   - Toys 数据集：NDCG@20 提升 **+24.3%**，HR@20 提升 **+53.6%**

3. **不同 Embedding 方法表现差异较大**：
   - **DiffuRec**：**UniSRec** 在 Baby/Toys 最优；**LLMInit** 在 Beauty 最优；**AlphaFuse** 在 Clothing 最优
   - **DiQDiff**：**UniSRec** 在 Baby 最优；**LLMInit** 在 Beauty/Clothing 最优；**AlphaFuse** 在 Toys 最优
   - **LLM-ESR** 和 **RLMRec** 在某些设置下甚至不如 Base

4. **DiQDiff 结果概览**：Baby/Beauty/Clothing/Toys 的最优 NDCG@20 分别为 **0.0370 / 0.0749 / 0.0322 / 0.0670**。

5. **DreamRec 表现较差**：无论使用哪种 embedding，DreamRec 的效果都远低于 DiffuRec 和 DiQDiff，可能由于模型架构不适合当前数据集。

---

## 0.4 Problem Formulation & Unified Abstraction (问题定义与统一抽象)

本研究旨在将 AIGC 的可控生成范式（如 ControlNet, BrushNet）迁移至推荐系统，在**不改变 DiffuRec/DreamRec 主网络结构**的前提下，通过轻量级插件注入控制信号。

### 0.4.1 基础定义与数据准备
设用户历史交互序列长度为 $L$。

**物品 Aspect 提取**:
我们采用大语言模型 (LLM) 从物品元数据中提取 11 个核心维度的属性特征。
1.  **Schema 定义**: 预定义 11 个推荐系统通用的评价维度（如：价格、质量、外观、功能、服务、物流、耐用性、适用性、品牌、情感、趋势）。
2.  **提取过程**: 对每个物品 $v$，构建 Prompt 输入其 Title/Description/Categories，让 LLM 输出该物品在上述 11 个维度上的强度评分（归一化至 [0,1]）。
3.  **表示**: 得到物品 $i$ 的属性向量 $\mathbf{a}_i \in \mathbb{R}^{11 \times d_a}$。

**Review 特征**: 
对应交互的评论文本特征 $\mathbf{r}_i \in \mathbb{R}^{d_r}$。


### **统一的数据输入定义**

*   **Item Aspect Embeddings**: $\mathbf{A} \in \mathbb{R}^{L \times 11 \times R_a}$。
    *   $L$: 序列长度。
    *   $11$: 预定义的评价维度数量。
    *   $R_a$: 每个维度的文本特征维度（例如来自BERT/Sentence-BERT）。
*   **User Review Embeddings**: $\mathbf{R} \in \mathbb{R}^{L \times R_r}$。
    *   $R_r$: 评论特征维度。
*   **Item Sequence**: $\mathbf{X} \in \mathbb{R}^{L \times D_{model}}$ (DiffuRec/DreamRec 主干中的物品ID embedding序列，通常冻结)。
*   **Timestep**: $t$ (扩散时间步)。

---

### **方案 1: Local-Global 双适配器 (Uni-ControlNet 风格) [增强版]**

**核心思路**：将控制信号解耦为“针对每个物品的细粒度对齐”和“针对用户整体的风格偏好”。

**模型结构设计**：

1.  **Local Adapter (细粒度语义对齐)**
    *   **维度降维 & 融合**:
        *   对 $\mathbf{A}$ 进行变换：$\mathbf{A}' = \text{MLP}_{asp}(\mathbf{A}) \in \mathbb{R}^{L \times 11 \times D_{ctrl}}$。
        *   对 $\mathbf{R}$ 进行变换：$\mathbf{R}' = \text{MLP}_{rev}(\mathbf{R}) \in \mathbb{R}^{L \times D_{ctrl}}$。
    *   **Review-Guided Aspect Attention**:
        *   利用 Review 作为 Query，寻找该物品哪个 Aspect 最重要。
        *   $Q = \mathbf{R}' \in \mathbb{R}^{L \times 1 \times D_{ctrl}}$。
        *   $K, V = \mathbf{A}' \in \mathbb{R}^{L \times 11 \times D_{ctrl}}$。
        *   $\text{Attn\_Score} = \text{Softmax}(QK^T / \sqrt{d}) \in \mathbb{R}^{L \times 1 \times 11}$。
        *   $\mathbf{H}_{local} = \text{MatMul}(\text{Attn\_Score}, V) \in \mathbb{R}^{L \times D_{ctrl}}$。
        *   *物理意义*：每个时间步提取出用户最关心的那个 Aspect 特征。
    *   **序列编码**: 通过一个轻量级 Transformer Layer 或 Bi-LSTM 处理 $\mathbf{H}_{local}$，得到上下文相关的局部控制序列 $\mathbf{C}_{local} \in \mathbb{R}^{L \times D_{model}}$。

2.  **Global Adapter (全局风格捕捉)**
    *   **Review Aggregation**:
        *   输入所有历史 Review $\mathbf{R}$。
        *   使用 Self-Attention Pooling 或 Mean Pooling：$\mathbf{g} = \text{Pool}(\mathbf{R}) \in \mathbb{R}^{R_r}$。
    *   **Global Mapping**:
        *   $\mathbf{C}_{global} = \text{MLP}_{global}(\mathbf{g}) \in \mathbb{R}^{1 \times D_{model}}$。
        *   将 $\mathbf{C}_{global}$ 广播 (Broadcast) 到 $L$ 长度：$\mathbf{C}_{global\_seq} \in \mathbb{R}^{L \times D_{model}}$。

3.  **注入主干**:
    *   $\mathbf{C}_{final} = \mathbf{C}_{local} + \mathbf{C}_{global\_seq}$。
    *   使用 **Zero-Conv** 注入到 DiffuRec 的 Transformer Block 输入或输出处。

---

### **方案 3: Condition-Branch LoRA (EasyControl 风格)**

**核心思路**：主干完全冻结，控制信号通过一个旁路网络处理，仅在 Attention 计算时通过 LoRA 秩矩阵影响主干。

**模型结构设计**：

1.  **Condition Branch (控制分支网络)**
    *   **Aspect Fusion**: 首先将 $11 \times R_a$ 的特征压缩。可以使用简单的 Average Pooling 或 Learnable Weighted Sum (权重由 Review 决定，类似方案1的Local Adapter)。
        *   $\mathbf{A}_{fused} = \text{Fusion}(\mathbf{A}, \mathbf{R}) \in \mathbb{R}^{L \times D_{cond}}$。
    *   **Condition Encoder**: 一个微型的 Transformer Encoder（层数很少，如1-2层），专门处理 $\mathbf{A}_{fused}$，捕捉控制信号的序列依赖。
        *   $\mathbf{Z}_{cond} = \text{Encoder}_{cond}(\mathbf{A}_{fused}) \in \mathbb{R}^{L \times D_{model}}$。

2.  **LoRA Injection (注入机制)**
    *   在 DiffuRec 主干的每个 Self-Attention 层 $l$：
    *   原始计算：$Q = X W_q, K = X W_k, V = X W_v$。
    *   **LoRA 注入**: 引入针对 Condition 的低秩矩阵 $A_c \in \mathbb{R}^{D_{model} \times r}, B_c \in \mathbb{R}^{r \times D_{model}}$。
    *   修改后的 $Q/K/V$ (仅修改其中之一或全部，通常修改 $K, V$ 效果显著)：
        *   $K_{new} = K + \lambda \cdot \mathbf{Z}_{cond} A_c B_c$
        *   $V_{new} = V + \lambda \cdot \mathbf{Z}_{cond} A'_c B'_c$
    *   **关键点**：LoRA 的输入是 $\mathbf{Z}_{cond}$ (控制信号)，而不是 $X$ (主干特征)。这意味着控制信号直接“偏移”了主干的注意力键值对。

---

### **方案 4: 解耦双路 Cross-Attn (InstantID 风格)**

**核心思路**：保留主干的 Self-Attention 不变，额外增加 Cross-Attention 层来专门“看”控制信号。

**模型结构设计**：

1.  **Control Signal Preparation**:
    *   将 $\mathbf{A} \in \mathbb{R}^{L \times 11 \times R_a}$ 展平并映射，或者保持结构。
    *   为了更强的语义控制，我们可以将 Aspect 视为 Key-Value Memory。
    *   构建 KV 序列：将每个 item 的 11 个 aspect 视为 11 个 token。
        *   $K_{ctrl} = \text{Reshape}(\mathbf{A}) \in \mathbb{R}^{(L \times 11) \times D_{model}}$。
        *   或者先做 Review-Guided Fusion 得到 $\mathbf{C} \in \mathbb{R}^{L \times D_{model}}$，作为 $K_{ctrl}$。这里推荐后者以减少计算量。

2.  **Dual-Attention Layer (双注意力层)**
    *   在主干的每个 Transformer Block 中，标准的 Self-Attention (SA) 之后，插入一个 Cross-Attention (CA) 层。
    *   **Self-Attention**: $H_{sa} = \text{SA}(X_{in}, X_{in}, X_{in})$ (处理序列物品关联)。
    *   **Cross-Attention**:
        *   Query: $H_{sa}$ (主干的当前特征)。
        *   Key/Value: $\mathbf{C}$ (处理好的 Aspect/Review 融合特征)。
        *   $H_{ca} = \text{CA}(H_{sa}, \mathbf{C}, \mathbf{C})$。
    *   **Fusion**:
        *   $H_{out} = H_{sa} + \lambda \cdot H_{ca}$。
        *   $\lambda$ 是一个可学习的标量或超参数，控制语义介入的强度。

3.  **Zero-Init**: CA 层的输出最后经过一个 Zero-Linear 层，确保初始训练不受影响。

---

### **方案 6: 隐式偏好轨迹 + Memory Bank (HunyuanPortrait 思路)**

**核心思路**：不显式地计算 Aspect 权重，而是建立一个记忆库，让模型在去噪过程中自己去检索相关的历史 Review/Aspect 模式。

**模型结构设计**：

1.  **Review-Aspect Memory Bank**:
    *   对于用户 $u$，构建一个记忆库 $M_u$。
    *   Memory Slots: 每个 Slot 存储一个历史交互的综合特征。
    *   Slot Feature: $m_i = \text{Concat}(\text{MLP}(\mathbf{A}_i), \text{MLP}(\mathbf{R}_i)) \in \mathbb{R}^{D_{mem}}$。
    *   为了利用 $11$ 维度结构，可以将 $m_i$ 设计为 $11 \times D_{sub\_mem}$ 的矩阵。

2.  **Dynamic Retrieval (动态检索)**:
    *   在 DiffuRec 的去噪步 $t$，当前噪声向量 $x_t \in \mathbb{R}^{L \times D_{model}}$。
    *   以 $x_t$ (通过一个投影层) 作为 Query。
    *   以 $M_u$ 作为 Key/Value。
    *   **Multi-Head Attention Retrieval**:
        *   $\text{Context}_t = \text{Attention}(Q=x_t, K=M_u, V=M_u)$。
        *   这允许模型根据当前的生成的“雏形”，去历史记忆中寻找“应该参考哪一次购买体验”或“参考哪个 Aspect”。

3.  **Adaptive Injection**:
    *   将检索到的 $\text{Context}_t$ 与 $x_t$ 拼接或相加，输入到下一个网络层。
    *   这种方式非常适合捕捉**动态偏好**（比如最近几次购买偏好发生漂移）。

---

### **方案 7: 极简 OminiControl 式 Token 拼接**

**核心思路**：将复杂的 Aspect 信息高度压缩为几个 Token，作为“前缀”或“后缀”拼接到序列中。

**模型结构设计**：

1.  **Semantic Compression (语义压缩)**:
    *   输入：整个序列的 Aspect $\mathbf{A} \in \mathbb{R}^{L \times 11 \times R_a}$ 和 Review $\mathbf{R}$。
    *   **Per-Item Fusion**: 先用 Review 聚合 Item 内的 11 个 Aspect，得到 $L$ 个特征向量。
    *   **Sequence Pooling**: 使用 Max Pooling 或 Transformer Pooling 将 $L$ 个向量压缩为 $K$ 个全局控制 Token (例如 $K=4$)。
        *   $\mathbf{T}_{ctrl} \in \mathbb{R}^{K \times D_{model}}$。

2.  **Prefix Concatenation**:
    *   原始 DiffuRec 输入序列：$X_{seq} \in \mathbb{R}^{L \times D_{model}}$。
    *   新输入：$X_{new} = \text{Concat}([\mathbf{T}_{ctrl}, X_{seq}], \text{dim}=0)$。
    *   序列长度变为 $L+K$。

3.  **Attention Masking**:
    *   修改 Attention Mask，确保：
        *   $X_{seq}$ 可以看到 $\mathbf{T}_{ctrl}$ (推荐物品受控制信号影响)。
        *   $\mathbf{T}_{ctrl}$ 之间可以看到彼此。
        *   (可选) $\mathbf{T}_{ctrl}$ 只能看到历史，不能看到未来（如果做的是单向生成）。

4.  **Training**:
    *   只训练 Semantic Compression 网络和 $X_{new}$ 输入部分的 Embedding 适配层。主干冻结。

---

### **方案 8: 采样期能量引导 (FreeControl 风格)**

**核心思路**：完全不训练新参数，只在推理（Sampling）阶段，利用梯度下降修改噪声，强迫生成结果满足语义约束。

**模型结构设计**：

1.  **Energy Function Definition (能量函数定义)**:
    *   我们需要定义一个函数 $E(x_t, \mathbf{C})$，衡量当前生成的 $x_t$ 是否符合目标 Aspect $\mathbf{C}$。
    *   由于 DiffuRec 生成的是 Item Embedding，我们需要一个预训练的 **Classifier** 或 **Similarity Metric**。
    *   **Pre-trained Aspect Predictor**:
        *   训练一个简单的 MLP: $f(e_{item}) \rightarrow \hat{a} \in \mathbb{R}^{11}$ (预测物品的 Aspect 分数)。
        *   这可以在预处理阶段训练好，推理时冻结。

2.  **Guidance Process (引导过程)**:
    *   在推理的每一步 $t$ (从 $T$ 到 0)：
    *   模型预测出 $\hat{x}_0$ (对最终物品 Embedding 的估计)。
    *   计算 Loss: $\mathcal{L}_{guide} = || f(\hat{x}_0) - \mathbf{A}_{target} ||^2$。
        *   这里 $\mathbf{A}_{target}$ 是用户期望的 Aspect 特征 (可以是历史 Aspect 的加权平均)。
    *   计算梯度: $g = \nabla_{x_t} \mathcal{L}_{guide}$。
    *   修改噪声预测: $\hat{\epsilon} \leftarrow \hat{\epsilon} - s \cdot g$ ($s$ 是引导尺度 guidance scale)。

3.  **无需训练**: 这个方案不需要任何训练代码，只需要写推理循环的逻辑。

---

## **论文题目 (Tentative Title)**
**Aspect-Guided Diffusion: Controllable and Explainable Sequential Recommendation via Lightweight Plug-and-Play Adapters**
(基于语义引导的扩散模型：通过轻量级即插即用适配器实现可控且可解释的序列推荐)

---

## **核心创新点 (Key Contributions)**

### **创新点 1: 解耦的“语义-ID”控制架构 (Decoupled Semantic-ID Control Architecture)**
*   **痛点**: 现有推荐模型（尤其是扩散推荐）通常将物品 ID、文本和属性特征混杂在一起进行端到端训练，导致模型难以区分“推荐内容（What）”和“推荐理由（Why）”，且微调成本高昂。
*   **创新**: 提出一种**冻结主干 + 语义插件**的架构。
    *   利用 DiffuRec/DreamRec 作为强大的 User-Item 匹配底座（冻结），仅处理 ID 序列。
    *   设计 **Aspect-Review Controller (ARC)** 插件，专门处理 $11$ 维细粒度 Aspect 和 Review 文本特征。
    *   **Local-Global 双适配器机制**：首次将控制信号分解为“Local Fine-grained Control”（针对单品属性对齐）和“Global Preference Control”（针对用户长期风格），实现了对推荐结果的精准语义引导。

### **创新点 2: 时空自适应门控注入机制 (Spatiotemporal Adaptive Gating Injection)**
*   **痛点**: 扩散模型的生成过程是分阶段的（从高噪到低噪，从轮廓到细节），但传统的条件注入（如 Concat 或简单 Cross-Attn）在所有时间步施加相同的控制强度，忽略了生成过程的动态性，可能导致过控制或欠控制。
*   **创新**: 提出 **Time-Aware Gating (TAG)** 机制。
    *   引入时间步 $t$ 感知的门控网络，动态调节 Local 和 Global 控制信号的权重 $\beta_{loc}(t)$ 和 $\beta_{glo}(t)$。
    *   允许模型自适应地学习：在生成初期（高噪）侧重全局偏好引导，在生成后期（精修）侧重细粒度属性对齐。
    *   结合 **Zero-Init Residual** 策略，确保插件在训练初期零侵入，随训练进程平滑介入，极大提升了训练稳定性。

### **创新点 3: 内在一致的可解释性对齐 (Intrinsic Explainability Alignment)**
*   **痛点**: 传统推荐系统的可解释性往往是“事后解释”（Post-hoc），即用另一个模型去解释推荐结果，二者可能不一致。
*   **创新**: 提出 **Aspect-Alignment Loss**，实现了“所见即所得”的内在可解释性。
    *   利用 LLM 构建 Ground Truth，强监督训练 Local Adapter 的注意力权重 $\alpha_i$。
    *   确保模型推荐某物品的**真实原因**（即权重最高的 Aspect）与用户历史评论中的**关注点**高度一致。
    *   这使得推荐结果的生成过程本身就是可解释的，无需额外的解释模型。

---
