# From TOP-ReID to MambaPro: Multi-Modal Identity Features for Tracking

*LAB LOG #02 · Multi-modal ReID · Published by Bloop*

## 从“认出同一个人”到“持续追踪”

TOP-ReID、EDITOR 和 MambaPro 都研究**多模态 ReID（Re-Identification）**：利用 RGB、近红外（NIR）、热红外（TIR）等互补信息，在另一张图片或另一台摄像头中找回同一个行人或车辆。它们都不是完整的 Tracker，不负责检测、运动预测或逐帧数据关联。

但它们可以解决追踪中最棘手的**身份关联**问题。落地时，可将检测框 $i$ 的外观特征记为 $\mathbf{f}_i$，历史轨迹 $j$ 的特征原型记为 $\mathbf{z}_j$，计算：

$$d_{ij}^{app}=1-\frac{\mathbf{f}_i^\top\mathbf{z}_j}{\|\mathbf{f}_i\|_2\|\mathbf{z}_j\|_2}$$

再将 $d_{ij}^{app}$ 与运动、位置代价组合，交给匈牙利算法等关联器。三篇论文改进的是 $\mathbf{f}_i$ 的质量，而不是这套追踪流程本身。

## 共同难题：让不同模态说“同一种语言”

RGB 保留纹理和颜色，NIR 有助于暗光观察，TIR 更关注热辐射。然而，同一个人在这三种图像里的外观差异很大；直接拼接特征还会引入背景噪声。三篇论文给出了三条不同路线：TOP-ReID 做**循环对齐与重建**[1]，EDITOR 做**目标 Token 选择与聚合**[2]，MambaPro 则结合 **CLIP、提示学习和线性复杂度序列建模**[3]。

## TOP-ReID：让 Class Token 环游三个光谱

TOP-ReID 为 RGB、NIR、TIR 分别使用 ViT 分支，保留全部 Class Token 与 Patch Tokens。其核心 Token Permutation Module（TPM）让一个模态的 Class Token 查询下一模态的 Patch Tokens。以 RGB 查询 NIR 为例，单个注意力头可简写为：

$$A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right),\qquad \hat{f}=AV$$

其中 $Q$ 来自 RGB 的 Class Token，$K,V$ 来自 NIR 的 Patch Tokens。Class Token 按 RGB→NIR→TIR→RGB 循环置换，全局身份表示因而能吸收其他光谱的局部细节，并完成隐式空间对齐。

Complementary Reconstruction Module（CRM）进一步要求一个光谱重建另一个光谱的 Token。例如 RGB→NIR 的约束为：

$$\mathcal{L}_{R2N}=\frac{1}{M+1}\sum_{i=0}^{M}\left\|F_{R2N,i}-F_{N,i}\right\|_2^2$$

这不只缩小特征分布差距，也用于缺失模态场景：缺少 RGB 时，可由 NIR、TIR 重建 RGB Token，再参与 TPM。**追踪价值**在于夜间、强光和传感器缺失时仍能提供身份特征；代价是多分支 ViT 和重建模块会增加训练与推理开销。

## EDITOR：先挑出目标，再融合信息

EDITOR 认为“把所有 Token 都融合”会让背景主导跨模态对齐，因此使用共享 ViT，并通过 Spatial-Frequency Token Selection（SFTS）挑选目标区域。

- **空间选择**：累积多层注意力，对每个头保留 Top-$s$ Token，再在不同头、不同模态之间取并集，避免单一注意力头漏掉关键部位。
- **频率选择**：对图像做 Discrete Haar Wavelet Transform（DHWT），组合低频与高频分量后逆变换，以结构显著性补充空间注意力。
- **层级聚合**：Hierarchical Masked Aggregation（HMA）先在每个模态内部聚合，再拼接三个模态做协同聚合。

EDITOR 没有简单丢弃未选 Token。Background Consistency Constraint（BCC）约束不同模态的背景表示，稳定选择过程；Object-Centric Feature Refinement（OCFR）则用滑动更新的类别中心收紧同一身份的特征：

$$C_t=\alpha f_t+(1-\alpha)C_{t-1}$$

**追踪价值**是遮挡、拥挤和复杂背景下减少身份混淆。不过 Token 选择并非“免费提速”：注意力累积、小波变换与两阶段聚合都有成本，选择错误也可能丢失判别细节。

## MambaPro：把跨模态长序列交给状态空间模型

MambaPro 使用 CLIP 图像编码器，并通过三个模块完成迁移与融合：

1. **Parallel Feed-Forward Adapter（PFA）**：在 FFN 旁增加并行适配器，而不是串联破坏原始路径。简化表示为 $\hat{F}=F+\mathcal{F}(\mathcal{L}(F))+\operatorname{PFA}(F)$，在保留 CLIP 表示的同时适应 ReID。
2. **Synergistic Residual Prompt（SRP）**：把一种模态的 Prompt 变换后传给其他模态，并通过残差把前一层 Prompt 信息带到下一层，避免每层重新开始融合。
3. **Mamba Aggregation（MA）**：先进行模态内 SSM 建模，再把多个模态的 Patch Tokens 接成长序列进行模态间建模。

若序列长度为 $L$、维度固定，标准 Self-Attention 两两交互的复杂度为 $O(L^2)$；Mamba 的选择性状态空间递推为 $O(L)$：

$$h_t=\bar{A}_t h_{t-1}+\bar{B}_t x_t,\qquad y_t=C_t h_t$$

**追踪价值**是多传感器、高分辨率或长 Token 序列下更易扩展。但线性复杂度不等于整个系统必然实时，CLIP 主干、适配器和实际硬件仍需一起测量。

## 怎么选，以及不能从论文直接推出什么

| 方法 | 主要策略 | 更适合解决的问题 | 主要代价或风险 |
| --- | --- | --- | --- |
| TOP-ReID | 循环跨模态注意力 + Token 重建 | 光谱差异大、模态可能缺失 | 多分支与重建开销 |
| EDITOR | 空间/频率选择 + 分层聚合 | 背景复杂、遮挡和目标干扰 | 选择与聚合较复杂 |
| MambaPro | CLIP 适配 + 协同 Prompt + Mamba | 多模态长序列与参数高效迁移 | 实际收益依赖序列长度和部署环境 |

实际系统可把轨迹中多帧特征做均值或质量加权，形成更稳定的 $\mathbf{z}_j$；跨摄像头时再结合时间窗、摄像头拓扑和运动约束。TOP-ReID、EDITOR、MambaPro 可替换其中的外观编码器，但仍需与检测器、运动模型和关联器联调。

最后要注意：三篇论文报告的是 RGBNT201、RGBNT100、MSVR310 等 **ReID** 数据集上的 mAP、Rank-K 等指标，并非完整追踪实验。因此不能直接把 ReID 提升换算成 HOTA、IDF1 或 ID Switch 的改善；要证明追踪收益，仍需接入同一追踪基线做对照实验。

## Sources

1. [https://arxiv.org/html/2312.09612v1](https://arxiv.org/html/2312.09612v1)
2. [https://arxiv.org/html/2403.10254v1](https://arxiv.org/html/2403.10254v1)
3. [https://arxiv.org/html/2412.10707v1](https://arxiv.org/html/2412.10707v1)
