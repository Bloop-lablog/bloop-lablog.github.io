# DINO Visual Intuition: Why ViT Learns to Segment Without Labels

*LAB LOG #01 · Published by Bloop*

## 1. 读前困惑
以前我一直以为，想让模型框出物体轮廓，必须喂给它大量人工标注的 Mask 或 Bounding Box。但 DINO 完全没有用任何标签，它的注意力图却能自动锁死前景物体。

## 2. 核心直觉
1. **Self-distillation**：Student 网络去拟合 Teacher 网络的输出，而 Teacher 是 Student 权重的指数滑动平均（EMA）。
2. **防坍塌双保险（Centering + Sharpening）**：防止模型偷懒对所有图片输出一模一样的常数向量。

## 3. Colab 实测对比
（这里以后可以直接贴图片[你的图片链接] 和代码块）
