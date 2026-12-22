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

## 怎么选？先看实测硬数据（RGBNT201 / RGBNT100 / MSVR310）

光讲模块设计不够直观，把三篇论文在三大标准多模态 ReID 基准上的 **mAP / Rank-1（%）** 放在一起看，差异立刻暴露出来：

| 方法 | 会议 | 主干 | RGBNT201（行人） | RGBNT100（大车） | MSVR310（复杂小车） |
| --- | --- | --- | --- | --- | --- |
| **TOP-ReID** [1] | AAAI 2024 | 多分支 ViT | 72.3 / 76.6 | 81.2 / **96.4** | 35.9 / 44.6 |
| **EDITOR** [2] | CVPR 2024 | 共享 ViT | 66.5 / 68.3 | 82.1 / **96.4** | 39.0 / 49.3 |
| **MambaPro** [3] | AAAI 2025 | CLIP + Mamba | **78.9 / 83.4** | **83.9** / 94.7 | **47.0 / 56.5** |

这组数字里藏着三个很反直觉的工程信号：

1. **行人场景下，Token 筛选不是稳赚不赔**：在姿态变化和光照剧烈的 **RGBNT201** 上，EDITOR（`66.5%` mAP）反而低于 TOP-ReID（`72.3%` mAP）——一旦空间/频率 Top-$s$ 选择切掉了鞋子、背包或肩线等细粒度线索，身份判别力会立刻受损。
2. **车辆大数据集上，mAP 和 Rank-1 也会“打架”**：在 **RGBNT100** 上，TOP-ReID 和 EDITOR 并列最高 Rank-1（`96.4%`），而 MambaPro 赢了整体检索 mAP（`83.9%`）却在 Rank-1 上略低（`94.7%`）。这意味着 TOP-1 命中率与全库召回排序优化的是不同错误类型。
3. **小样本复杂场景，预训练语义 + 提示迁移差距被放大**：在样本少、干扰强的 **MSVR310** 上，MambaPro 直接拉到 **`47.0%` mAP / `56.5%` R-1**，分别领先 TOP-ReID **+11.1 mAP**、领先 EDITOR **+8.0 mAP**。

### 缺失模态（Missing Modality）的现实坑

真实摄像头链路经常出现某一路传感器失效（记作 $M(R)$、$M(N)$、$M(T)$，甚至双模态缺失 $M(RN)$、$M(RT)$、$M(NT)$）：

- **TOP-ReID** 靠 CRM 重建缺失光谱，思路直观，但从其他光谱硬重建 RGB 本质上是病态逆问题（ill-posed），在极端缺模态时重建误差会逐层放大。
- **EDITOR** 的 SFTS 依赖多模态对齐选 Token，在模态齐全且配准良好时表现干脆，但遇到任意缺模态或跨模态检索时性能下滑明显。
- **MambaPro** 借助 CLIP 的跨语义先验、残差协同 Prompt 与长序列 SSM 聚合，在完整模态下大幅领先；后续如 *DeMo*、*Miss-ReID*、*PDRNet* 等工作也都在专门围绕缺模态退化继续补短板。

### 工程选型对照

| 方法 | 主要策略 | 更适合解决的问题 | 主要代价或风险 |
| --- | --- | --- | --- |
| TOP-ReID | 循环跨模态注意力 + Token 重建 | 光谱差异大、模态可能缺失 | 多分支与重建开销；病态重建误差 |
| EDITOR | 空间/频率选择 + 分层聚合 | 背景复杂、车辆刚体遮挡 | 缺模态退化快；选错 Token 丢细节 |
| MambaPro | CLIP 适配 + 协同 Prompt + Mamba | 小样本复杂场景、长序列扩展 | 实际帧率取决于 CLIP 主干与部署硬件 |

### 怎么接进追踪流水线（别踩“指标混淆”的坑）

实际落地（例如在 ByteTrack / BoT-SORT 风格的两阶段关联中）时，建议把 ReID 模块当作**可插拔的外观分支**来调：

1. **轨迹原型滑动更新**：对高置信度检测框用 EMA 更新轨迹特征 $\mathbf{z}_j \leftarrow \alpha \mathbf{z}_j + (1-\alpha)\mathbf{f}_i$（并做 L2 归一化），低分框或重度遮挡框降低更新权重甚至冻结更新，避免原型被背景污染。
2. **双门控代价矩阵**：把外观距离 $d_{ij}^{app}$ 与 IoU / 马氏距离组合；先用运动预测过滤掉物理上不可能匹配的远距离框，再在候选对里用 ReID 解决 ID Switch 和遮挡重现。
3. **跨摄像头约束**：加上时间窗、摄像头拓扑（哪些出口可能通向哪些入口）以及尺度/朝向一致性。

最后再强调一次红线：上表里的 **RGBNT201、RGBNT100、MSVR310** 都是 **ReID 检索数据集**，报告的是 mAP 与 Rank-1，不是完整的多目标追踪基准。**不能**把 `+6.6 mAP` 直接换算成 HOTA、IDF1 或 ID Switch 的提升；真要验证追踪收益，必须固定同一检测器、运动模型和关联器，做端到端 MOT 对照实验。

## 延伸追踪前沿：从 2D 身份特征到 3D 几何与通用多模态模型

### WildTrack3D：野外场景的度规 3D 目标追踪

前面的 TOP-ReID / EDITOR / MambaPro 解决的是 **2D/跨模态身份特征**，而 **WildTrack3D**（arXiv:2612.12963）把问题推进到 **度规 3D 空间与时间追踪**：直接从普通视频中持续估计目标的真实 3D 边界框、朝向和米制尺度 [4]。

过去的常见做法是“2D 追踪 + 逐帧 3D 检测”，但每帧独立估计几何信息，既无法利用历史观测，也容易产生时序抖动和尺度漂移。WildTrack3D 将三部分结合起来：

1. **可提示视频追踪器（Promptable Video Tracker）**：在开放场景下保持目标身份。
2. **深度锚定 3D 预测头（Depth-anchored 3D Prediction Head）**：利用深度线索把目标抬升到真实度规 3D 空间。
3. **以目标为中心的 3D 记忆库（Object-centric 3D Memory）**：累积历史帧的 3D 几何信息，让预测框在时间上保持连续稳定。

为了覆盖多样化物体、相机运动与真实场景，作者同步发布了 **WildTrack3D-2M** 数据集（来自 14 个数据源，包含 4 个新建数据集），总计 **238K 段视频**和 **2.29M 条目标轨迹**。论文报告显示，相比“逐帧用深度将 2D 掩码抬升为 3D 框”的基线，WildTrack3D 在训练域内（in-domain）将 3D AUC 从 **26.6** 提升到 **37.4**，在未见过的域外（out-of-domain）数据集上从 **30.5** 提升到 **49.0** [4]。

相关资源：
- 论文：[arXiv:2612.12963](https://arxiv.org/abs/2612.12963)
- 项目主页：[weikaih04.github.io/wildtrack3d](https://weikaih04.github.io/wildtrack3d/)
- 代码：[github.com/weikaih04/wildtrack3d](https://github.com/weikaih04/wildtrack3d)
- 模型：[huggingface.co/weikaih/WildTrack3D](https://huggingface.co/weikaih/WildTrack3D)
- 数据集：[huggingface.co/datasets/weikaih/WildTrack3D-2M](https://huggingface.co/datasets/weikaih/WildTrack3D-2M)
- 在线演示：[huggingface.co/spaces/weikaih/WildTrack3D](https://huggingface.co/spaces/weikaih/WildTrack3D)

### GPT-6.3 Astra：通用多模态模型的运动感知与追踪辅助

另一个值得注意的动向是 OpenAI 在 2026 年 12 月发布的 **GPT-6.3 Astra**。与早期主要依赖抽帧或转录的多模态模型不同，GPT-6.3 Astra 首次原生支持直接感知音频与视频运动信息，能够跨视频帧理解物体移动、空间变化与细微动作 [5][6]。

从目标追踪工程的视角看，需要区分“官方/基准能力”和“社区演示”：

- **可落地的视觉检测与自动标注**：在 Ultralytics VLM 排行榜（UL37，36 个真实世界检测数据集均值）上，GPT-6.3 Astra 的检测精度达到约 **0.574 mAP50**，可用于通过 App 或 API 自动标注数据集以训练 YOLO 等轻量检测模型；不过其单图成本与延迟（约 **\$32.58 / 1,000 张图**、中位延迟约 **3.9 秒/张**）表明它更适合离线标注、长视频审阅和复杂推理，而非替代实时 MOT 追踪器 [7]。
- **社区测试与隐私讨论**：发布后社区演示了轨迹跟随、笔迹/手势还原以及微动作推断（如从手指移动推断输入密码、静音视频唇读等），同时媒体评测也指出唇读等任务的准确率仍高度依赖拍摄角度与视频清晰度 [8][9]。

**小结**：若你要构建实时、可控的多目标/跨摄像头追踪流水线，**ReID 特征（TOP-ReID / EDITOR / MambaPro）** 与 **3D 记忆追踪（WildTrack3D）** 仍是核心模块；而 **GPT-6.3 Astra** 更像一个高成本、强推理的上层视觉理解与自动标注工具。

## Sources

1. [https://arxiv.org/html/2312.09612v1](https://arxiv.org/html/2312.09612v1)
2. [https://arxiv.org/html/2403.10254v1](https://arxiv.org/html/2403.10254v1)
3. [https://arxiv.org/html/2412.10707v1](https://arxiv.org/html/2412.10707v1)
4. [https://arxiv.org/abs/2612.12963](https://arxiv.org/abs/2612.12963)（项目主页：[WildTrack3D](https://weikaih04.github.io/wildtrack3d/)）
5. OpenAI — GPT-6.3 Astra（原生音视频与运动感知，2026 年 12 月发布）
6. Mashable — GPT-6.3 Astra 发布报道：支持直接感知运动与声音及 Persistent 模式
7. Ultralytics Platform / VLM Leaderboard（UL37 检测基准：GPT-6.3 Astra 自动标注与延迟/成本评测）
8. Mashable — GPT-6.3 Astra 唇读与视觉分析测试评论
9. Lifehacker — GPT-6.3 Astra 微动作追踪与物理隐私讨论
