# 眼底图像 MAE 学习资料

## Knowledge

- 第 1 周可用中文教材对照索引、切片和形状变换。 [《动手学深度学习》数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html)
- 第 1 周跟着 FashionMNIST 学习从加载数据到训练、验证、保存权重的完整过程。 [PyTorch 官方入门](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- 若列表、循环、函数或 `import` 让你读不动训练示例，先查 Python 教程第 3–5 章和第 6 章开头。 [Python 官方中文教程](https://docs.python.org/zh-cn/3/tutorial/)
- 第 2 周先读位置编码的直觉，再看 ViT 如何把一张图变成图像块序列。 [中文自注意力与位置编码](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html) · [教材 ViT 章节](https://d2l.ai/chapter_attention-mechanisms-and-transformers/vision-transformer.html)
- 第 3 周先读 MAE 论文图 1 和第 3 节，再按分块、掩码、解码、损失的顺序看官方实现。可先用官方演示检查重建输出。 [MAE 论文](https://openaccess.thecvf.com/content/CVPR2022/papers/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.pdf) · [官方实现](https://github.com/facebookresearch/mae/blob/main/models_mae.py) · [官方演示](https://colab.research.google.com/github/facebookresearch/mae/blob/main/demo/mae_visualize.ipynb)
- 第 3 周跑通数据管线后，可用 EyePACS 彩照小样本练预训练。 [EyePACS 数据入口](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data)
- 第 4 周看血管标注示例和数据目录，确认原图、标注和划分如何对应。 [FIVES 数据论文](https://www.nature.com/articles/s41597-022-01564-3) · [FIVES 数据下载](https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169)
- 跑通基线后读 RETFound 的方法与迁移实验，再看 DR-MAE 已经如何使用解剖信息指导掩码。 [RETFound 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550819/) · [DR-MAE 论文](https://link.springer.com/article/10.1007/s44443-025-00159-3)

## Wisdom (Communities)

- 张量维度或训练代码卡住时，可以带最小复现和实际张量形状来请教。 [PyTorch 官方论坛](https://discuss.pytorch.org/)
