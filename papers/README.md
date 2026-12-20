# 眼底 MAE 课题论文阅读包

按建议顺序阅读。当前目录已保存 4 篇开放获取论文 PDF；DRIVE 数据集说明保留为官方网页链接。

## 1. 必读：MAE 方法

**He et al., 2022. “Masked Autoencoders Are Scalable Vision Learners.” CVPR.**

- 本地 PDF：[MAE_CVPR2022.pdf](MAE_CVPR2022.pdf)\n- [CVF 官方论文 PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf)
- [arXiv 页面](https://arxiv.org/abs/2111.06377)
- 阅读重点：高比例随机掩码、只对可见 patch 编码的非对称结构、仅在被遮挡 patch 上计算重建损失。

## 2. 必读：眼底基础模型

**Zhou et al., 2023. “A foundation model for generalizable disease detection from retinal images.” Nature.**

- 本地 PDF：[RETFound_Nature2023.pdf](RETFound_Nature2023.pdf)\n- [Nature 论文页面（开放获取）](https://www.nature.com/articles/s41586-023-06555-x)
- [论文 PDF](https://www.nature.com/articles/s41586-023-06555-x.pdf)
- 阅读重点：RETFound 的无标签眼底预训练流程、数据规模、迁移任务及评估方式。把它作为领域背景和实验参考，不必将复现它作为起步目标。

## 3. 选读：掩码自编码器综述

**Zhang et al., 2022. “A Survey on Masked Autoencoder for Self-supervised Learning in Vision and Beyond.”**

- 本地 PDF：[MAE_Survey_2022.pdf](MAE_Survey_2022.pdf)\n- [arXiv 页面及 PDF](https://arxiv.org/abs/2208.00173)
- 阅读重点：了解 MAE 常见变体和掩码策略。遇到术语时查阅即可，不需要从头精读。

## 4. 选读：眼科图像 MAE 相关工作（模态不同）

**Pissas et al., 2024. “Masked Image Modelling for retinal OCT understanding.”**

- 本地 PDF：[Retinal_OCT_MAE_2024.pdf](Retinal_OCT_MAE_2024.pdf)\n- [arXiv 页面及 PDF](https://arxiv.org/abs/2405.14788)
- 阅读重点：学习医学眼科影像中如何设计预训练和下游评估。论文主要研究 OCT，不是彩色眼底照，引用时要说明模态差异。

## 5. 数据集背景：DRIVE

**Staal et al., 2004. “Ridge-based vessel segmentation in color images of the retina.”**

- [论文 DOI 页面](https://doi.org/10.1109/TMI.2004.825627)
- [DRIVE 官方数据集与评测说明](https://drive.grand-challenge.org/DRIVE/)
- 阅读重点：数据划分、人工血管标注、视野区域 mask 和评测约定。DRIVE 测试集标签不公开，正式比较时不要把测试集当验证集。

## 推荐阅读顺序

1. 先读 MAE 原论文的摘要、方法图和实验设置。
2. 再读 RETFound 的方法和下游评估，记录它与自己的小规模课题有哪些差异。
3. 阅读 DRIVE 官方说明，确定数据划分和可用标注。
4. 最后按需查综述和 OCT 论文，寻找可以形成自己改进点的掩码设计。

## 每篇论文记录这几项

```text
论文：
研究问题：
预训练数据与规模：
掩码/预训练方法：
下游任务与划分：
评价指标：
我能复用的设置：
和本课题的差异/可尝试点：
```
