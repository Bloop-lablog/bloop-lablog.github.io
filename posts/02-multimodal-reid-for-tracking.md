# From TOP-ReID to MambaPro: Multi-Modal Identity Features for Tracking

*LAB LOG #02 · Multi-modal ReID & 3D Tracking · Published by Bloop*

## 从“认出同一个人”到“持续追踪”

TOP-ReID、EDITOR 和 MambaPro 都研究 **多模态 ReID（Re-Identification）**：利用 RGB、近红外（NIR）、热红外（TIR）等互补光谱信息，在另一张图片或另一台摄像头中找回同一个行人或车辆。它们本身都不是完整的 Tracker（不负责检测、运动预测或逐帧关联），而是解决追踪里最棘手的 **身份关联（Identity Association）** 问题。

落地时，可将检测框 $i$ 的外观特征记为 $\mathbf{f}_i$，历史轨迹 $j$ 的特征原型记为 $\mathbf{z}_j$，计算余弦距离：

$$d_{ij}^{app}=1-\frac{\mathbf{f}_i^\top\mathbf{z}_j}{\|\mathbf{f}_i\|_2\|\mathbf{z}_j\|_2}$$

再将 $d_{ij}^{app}$ 与运动、位置代价组合，交给匈牙利算法等关联器。三篇论文改进的核心都是 **$\mathbf{f}_i$ 的质量与跨模态一致性**，而不是追踪关联流程本身。

下面按工程最关心的 6 个维度拆解每个方法：**输入 → 预处理 → 核心模型与算法流程 → 输出与训练损失 → 后处理 → 最大贡献**，并在最后给出 **分场景选型建议与原因**。

---

## 1. TOP-ReID（AAAI 2024）：让 Class Token 环游三个光谱 [1]

- **输入（Input）**：同一目标的对齐三模态图像（RGB、NIR、TIR）。行人数据集 **RGBNT201** 分辨率为 `256 × 128 × 3`；车辆数据集 **RGBNT100 / MSVR310** 为 `128 × 256 × 3`。训练时典型 mini-batch 为 `128`（如 RGBNT201 上 8 个 ID × 每个 ID 16 张图）。
- **预处理（Pre-processing）**：
  - 按任务尺寸缩放（行人竖构图、车辆横构图）并做标准化；
  - 训练阶段常规数据增强（随机水平翻转、填充裁剪、随机擦除等）；
  - 推理/训练若遇某一路传感器缺失，可标记为缺失模态交由 CRM 重建。
- **核心模型与算法流程（Model / How it works）**：
  1. **三分支独立 ViT-B/16**：为 RGB、NIR、TIR 各分配一个独立的 ImageNet 预训练 `ViT-B/16` 主干，完整保留所有 **Class Token** 与 **Patch Tokens**。
  2. **Token Permutation Module（TPM，循环置换交互）**：让一个模态的 Class Token 去查询下一模态的 Patch Tokens。以 RGB 查询 NIR 为例，单个注意力头为：
     $$A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right),\qquad \hat{f}=AV$$
     其中 $Q$ 来自 RGB 的 Class Token，$K,V$ 来自 NIR 的 Patch Tokens。按照 `RGB → NIR → TIR → RGB` 循环置换，全局身份表示就能吸收其他光谱的局部细节，同时完成隐式空间对齐。
  3. **Complementary Reconstruction Module（CRM，互补重建）**：要求一个光谱的特征能重建另一个光谱的 Token，例如 RGB→NIR 的 MSE 约束：
     $$\mathcal{L}_{R2N}=\frac{1}{M+1}\sum_{i=0}^{M}\left\|F_{R2N,i}-F_{N,i}\right\|_2^2$$
     若部署时缺少 RGB，可先由 NIR/TIR 重建出 RGB Token，再送入 TPM。
- **输出与损失（Output / Loss）**：拼接/聚合多模态特征输出全局身份向量 $\mathbf{f}_i$；训练联合使用 **ID 交叉熵损失（Classification）+ 三元组损失（Triplet Loss）+ CRM 重建损失**。
- **后处理（Post-processing）**：
  - ReID 评测：对特征做 L2 归一化，计算余弦/欧氏距离并排序计算 mAP、Rank-K；
  - 接入 MOT：作为外观编码器计算 $d_{ij}^{app}$，配合运动门控与匈牙利匹配；缺模态时保留重建分支输出。
- **最大贡献（Biggest Contribution）**：提出**循环 Token 置换（TPM）+ 密集 Token 级跨模态重建（CRM）**，在不丢弃 Patch 细节的前提下同时解决跨光谱对齐与单模态缺失问题。

---

## 2. EDITOR（CVPR 2024）：先挑出目标 Token，再分层融合 [2]

论文全称 *Magic Tokens: Select Diverse Tokens for Multi-modal Object Re-Identification*。

- **输入（Input）**：RGB、NIR、TIR 成对图像（分辨率同标准多模态 ReID：行人 `256 × 128 × 3`、车辆 `128 × 256 × 3`）。
- **预处理（Pre-processing）**：
  - 常规缩放、标准化与 ReID 增强；
  - 内部频率分支会对输入图像执行 **Discrete Haar Wavelet Transform（DHWT，离散 Haar 小波变换）**，组合低频与高频分量后逆变换，突出目标轮廓与结构显著性。
- **核心模型与算法流程（Model / How it works）**：
  1. **共享 ViT-B/16 主干**：三模态共用一套 `ViT-B/16` 参数提取 Token，降低分支冗余并天然拉近表征空间。
  2. **Spatial-Frequency Token Selection（SFTS，空间-频率 Token 选择）**：认为“全量融合所有 Token”会让背景主导对齐，因此只保留目标区域：
     - *空间选择*：累积多层注意力权重，对每个头保留 Top-$s$ Token，再跨头、跨模态取并集，防止单一注意力头漏掉关键部位；
     - *频率选择*：结合 DHWT 提取的结构显著性补充空间注意力，挑选最具辨识力的前景 Token。
  3. **Hierarchical Masked Aggregation（HMA，分层掩码聚合）**：先在每个模态内部对选中 Token 聚合，再拼接三模态做协同聚合。
  4. **背景与中心约束**：未被选中的背景 Token 并没有直接丢掉，而是交给 **BCC（Background Consistency Constraint）** 约束不同模态的背景表示以稳定选择；同时用 **OCFR（Object-Centric Feature Refinement）** 维护滑动更新的类别中心：
     $$C_t=\alpha f_t+(1-\alpha)C_{t-1}$$
- **输出与损失（Output / Loss）**：输出以目标为中心（object-centric）的身份特征向量 $\mathbf{f}_i$；损失由 **ID/Triplet ReID 损失 + BCC 背景一致性损失 + OCFR 特征收紧损失** 组成。
- **后处理（Post-processing）**：
  - ReID 评测：L2 归一化后按相似度排序；
  - 接入 MOT：同样作为外观编码器；注意推理时 SFTS、小波变换和两阶段聚合仍会带来固定开销，并非“删掉 Token 就免费提速”。
- **最大贡献（Biggest Contribution）**：证明**“背景噪声抑制”**和多模态融合同样重要，提出空间-频率联合 Token 选择（SFTS）+ 分层聚合（HMA）+ 背景一致性（BCC）/ 目标中心精修（OCFR）闭环。

---

## 3. MambaPro（AAAI 2025）：CLIP 适配 + 协同 Prompt + 线性复杂度 Mamba [3]

- **输入（Input）**：RGB、NIR、TIR 成对图像（标准多模态 ReID 尺寸，送入 CLIP 视觉编码器分块 Token 化）。
- **预处理（Pre-processing）**：
  - 缩放至目标分辨率并按 **CLIP 预训练统计量**标准化；
  - Patch Embedding 后与跨模态可学习 Prompt Token 拼接，进入 Transformer 层。
- **核心模型与算法流程（Model / How it works）**：
  1. **CLIP ViT-B/16 主干**：直接利用大规模图文预训练 `CLIP` 视觉编码器的强语义先验（在小样本复杂场景尤其吃香）。
  2. **Parallel Feed-Forward Adapter（PFA，并行前馈适配器）**：在原 FFN 旁边**并联**轻量适配器而不是串联破坏主干路径：
     $$\hat{F}=F+\mathcal{F}(\mathcal{L}(F))+\operatorname{PFA}(F)$$
     在保留 CLIP 通用语义的同时参数高效适配 ReID 任务。
  3. **Synergistic Residual Prompt（SRP，协同残差提示）**：把一个模态的 Prompt 变换后传给其他模态，并用残差将上一层 Prompt 信息延续到下一层，避免每层从头开始跨模态融合。
  4. **Mamba Aggregation（MA，Mamba 聚合）**：先做模态内状态空间模型（SSM）建模，再把三模态 Patch Tokens 接成长序列做模态间建模。相对标准 Self-Attention 的 $O(L^2)$ 复杂度，Mamba 选择性状态空间递推为 **$O(L)$**：
     $$h_t=\bar{A}_t h_{t-1}+\bar{B}_t x_t,\qquad y_t=C_t h_t$$
- **输出与损失（Output / Loss）**：输出融合后的多模态身份特征向量 $\mathbf{f}_i$；采用 **ReID 标准分类（ID）与度量学习（Triplet）损失** 联合优化 PFA、SRP 与 MA 模块。
- **后处理（Post-processing）**：
  - ReID 评测：L2 归一化后进行距离矩阵排序；
  - 接入 MOT：同样输出外观特征 $\mathbf{f}_i$，与运动模型和匈牙利算法结合。注意 **$O(L)$ 序列复杂度不等于整体必然实时**，实际帧率仍取决于 CLIP 主干与 GPU 部署环境。
- **最大贡献（Biggest Contribution）**：首次把 **CLIP 预训练语义 + 参数高效并行适配（PFA）+ 残差协同 Prompt（SRP）+ 线性复杂度 Mamba 长序列聚合（MA）** 统一到多模态 ReID 中，显著拉高复杂与小样本场景上限。

---

## 4. 实测硬数据对比（RGBNT201 / RGBNT100 / MSVR310）

把三篇论文在三大标准多模态 ReID 基准上的 **mAP / Rank-1（%）** 放在一起看：

| 方法 | 会议 | 主干 | RGBNT201（行人） | RGBNT100（大车） | MSVR310（复杂小车） |
| --- | --- | --- | --- | --- | --- |
| **TOP-ReID** [1] | AAAI 2024 | 多分支 ViT-B/16 | 72.3 / 76.6 | 81.2 / **96.4** | 35.9 / 44.6 |
| **EDITOR** [2] | CVPR 2024 | 共享 ViT-B/16 | 66.5 / 68.3 | 82.1 / **96.4** | 39.0 / 49.3 |
| **MambaPro** [3] | AAAI 2025 | CLIP ViT-B/16 + Mamba | **78.9 / 83.4** | **83.9** / 94.7 | **47.0 / 56.5** |

三个值得注意的反直觉信号：

1. **行人场景下，Token 筛选不是稳赚不赔**：在姿态与光照剧烈变化的 **RGBNT201** 上，EDITOR（`66.5%` mAP）反而低于 TOP-ReID（`72.3%` mAP）——一旦 Top-$s$ 选择切掉了鞋子、背包或肩线等细粒度线索，身份判别力立刻受损。
2. **大数据集上，mAP 和 Rank-1 会“打架”**：在 **RGBNT100** 上，TOP-ReID 和 EDITOR 并列最高 Rank-1（`96.4%`），而 MambaPro 赢了整体检索 mAP（`83.9%`）却在 Rank-1 上略低（`94.7%`）。
3. **小样本复杂场景，CLIP 语义 + Prompt 迁移差距巨大**：在 **MSVR310** 上，MambaPro 达到 **`47.0%` mAP / `56.5%` R-1**，分别领先 TOP-ReID **+11.1 mAP**、领先 EDITOR **+8.0 mAP**。

### 缺失模态（Missing Modality）的现实坑

真实部署经常出现某一路传感器失效（记作 $M(R)$、$M(N)$、$M(T)$，甚至双模态缺失 $M(RN)$、$M(RT)$、$M(NT)$）：

- **TOP-ReID** 靠 CRM 重建缺失光谱，思路直观，但从其他光谱硬重建 RGB 本质上是病态逆问题（ill-posed），极端缺模态时重建误差会放大。
- **EDITOR** 高度依赖多模态对齐来选前景 Token，一旦出现任意缺模态或未配准输入，性能下滑较明显。
- **MambaPro** 在完整模态下大幅领先；后续如 *DeMo*、*Miss-ReID*、*PDRNet* 等工作都在专门针对缺模态退化继续改进。

---

## 5. 延伸前沿：3D 追踪与通用多模态模型

### WildTrack3D（arXiv:2612.12963）：度规 3D 目标追踪 [4]

前面的方法解决的是 **2D/跨模态身份特征**，而 **WildTrack3D** 直接在普通视频中做 **真实米制尺度的 3D 空间与时间追踪**：

- **输入与预处理**：普通视频帧 + 目标提示（Prompt）+ 深度线索。
- **核心模型**：① 可提示视频追踪器（保持身份）+ ② 深度锚定 3D 预测头（抬升到真实度规 3D 空间）+ ③ **以目标为中心的 3D 记忆库（Object-centric 3D Memory）**（累积历史帧 3D 几何信息，消除逐帧独立检测的时序抖动与尺度漂移）。
- **输出与后处理**：时间连续的 3D 边界框、朝向与米制尺度；通过 3D 记忆库完成跨帧几何一致性维持。
- **最大贡献与数据**：提出 **WildTrack3D-2M** 数据集（14 个数据源、4 个新建数据集，共 **238K 段视频 / 2.29M 条目标轨迹**），相比“2D 掩码 + 逐帧深度抬升 3D 框”基线，3D AUC 在训练域内从 **26.6 → 37.4**，在域外未见数据集上从 **30.5 → 49.0** [4]。

相关资源：
- 论文：[arXiv:2612.12963](https://arxiv.org/abs/2612.12963)
- 项目主页：[weikaih04.github.io/wildtrack3d](https://weikaih04.github.io/wildtrack3d/)
- 代码：[github.com/weikaih04/wildtrack3d](https://github.com/weikaih04/wildtrack3d)
- 模型：[huggingface.co/weikaih/WildTrack3D](https://huggingface.co/weikaih/WildTrack3D)
- 数据集：[huggingface.co/datasets/weikaih/WildTrack3D-2M](https://huggingface.co/datasets/weikaih/WildTrack3D-2M)
- 在线演示：[huggingface.co/spaces/weikaih/WildTrack3D](https://huggingface.co/spaces/weikaih/WildTrack3D)

### GPT-6.3 Astra：通用多模态模型的运动感知与自动标注

OpenAI 在 2026 年 12 月发布的 **GPT-6.3 Astra** 首次原生支持直接感知音频与视频运动信息，可跨帧理解物体移动、空间变化与细微动作 [5][6]。在 Ultralytics VLM 排行榜（UL37，36 个真实世界检测数据集均值）上，其零样本检测精度约 **0.574 mAP50**，可用于自动标注数据集训练 YOLO 等轻量检测器；但约 **\$32.58 / 1,000 张图**、中位延迟 **3.9 秒/张** 的成本表明它适合离线标注与长视频审阅，而非替代实时 MOT 追踪器 [7]。社区演示也引发了对微动作追踪与物理隐私（如手部移动推断 PIN、静音唇读）的讨论，不过媒体评测指出唇读等任务仍高度依赖角度和清晰度 [8][9]。

---

## 6. 最终建议：什么场景该选哪一个？（附原因）

| 你的场景 / 需求 | 推荐方案 | 原因 |
| --- | --- | --- |
| **综合精度优先 / 小样本复杂场景 / 多传感器长序列** | **MambaPro** | RGBNT201（`78.9%` mAP）、RGBNT100（`83.9%` mAP）、MSVR310（`47.0%` mAP）全面领跑；CLIP 先验 + PFA 并行适配对小数据集极友好，Mamba 在长序列下复杂度为 $O(L)$。 |
| **部署现场可能缺一路传感器（如 RGB 夜间失效、TIR 掉线）** | **TOP-ReID**（或关注 DeMo / Miss-ReID 等缺模态专项） | 内置 CRM 重建模块，能显式补全缺失光谱再做循环对齐；虽然存在病态重建误差和多分支开销，但在三者里对缺模态的机制支持最直接。 |
| **车辆刚体为主、模态齐全且配准良好、背景杂乱** | **EDITOR** | 共享 ViT 参数更省，在 RGBNT100 上达到最高 Rank-1（`96.4%`），SFTS + BCC 能有效压制道路/建筑背景干扰；但**不建议**直接用于高缺模态或极度依赖细微局部线索的行人场景。 |
| **需要普通视频中的真实米制 3D 框、朝向与尺度追踪** | **WildTrack3D** | 2D ReID 模型输出不了 3D 几何；WildTrack3D 通过 3D 记忆库消除逐帧抖动，域外 3D AUC 从 `30.5` 跃升到 `49.0`。 |
| **离线自动标注、长视频审阅、复杂语义问答** | **GPT-6.3 Astra** | 强零样本多模态理解与运动感知，适合为轻量检测/追踪流水线“生产标签”，但延迟（~3.9s/张）和成本不适合实时在线追踪。 |

### 接进真实追踪流水线的三条实战准则

1. **轨迹原型 EMA 更新**：对高置信度检测框执行 $\mathbf{z}_j \leftarrow \alpha \mathbf{z}_j + (1-\alpha)\mathbf{f}_i$ 并做 L2 归一化；低分或严重遮挡框降权或冻结更新，防止背景污染原型。
2. **先运动门控、再外观关联**：用 IoU / 马氏距离过滤掉物理上不可能匹配的远距离框，再在候选对里用 $d_{ij}^{app}$ 解决遮挡重现和 ID Switch；跨摄像头场景叠加时间窗与摄像头拓扑约束。
3. **别把 ReID 指标当成追踪指标**：RGBNT201 / RGBNT100 / MSVR310 测的是检索 mAP 和 Rank-1，**不能**直接换算成 HOTA、IDF1 或 ID Switch。真要验证追踪收益，必须固定检测器、运动模型与关联器做端到端 MOT 对照实验。

---

## Sources

1. [https://arxiv.org/html/2312.09612v1](https://arxiv.org/html/2312.09612v1)（TOP-ReID, AAAI 2024）
2. [https://arxiv.org/html/2403.10254v1](https://arxiv.org/html/2403.10254v1)（EDITOR / Magic Tokens, CVPR 2024）
3. [https://arxiv.org/html/2412.10707v1](https://arxiv.org/html/2412.10707v1)（MambaPro, AAAI 2025）
4. [https://arxiv.org/abs/2612.12963](https://arxiv.org/abs/2612.12963)（项目主页：[WildTrack3D](https://weikaih04.github.io/wildtrack3d/)）
5. OpenAI — GPT-6.3 Astra（原生音视频与运动感知，2026 年 12 月发布）
6. Mashable — GPT-6.3 Astra 发布报道：支持直接感知运动与声音及 Persistent 模式
7. Ultralytics Platform / VLM Leaderboard（UL37 检测基准：GPT-6.3 Astra 自动标注与延迟/成本评测）
8. Mashable — GPT-6.3 Astra 唇读与视觉分析测试评论
9. Lifehacker — GPT-6.3 Astra 微动作追踪与物理隐私讨论
