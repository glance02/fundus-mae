# 项目协作说明

本仓库用于完成毕业设计「基于自监督掩码学习的眼底图像基础模型研究与实现」。以根目录的 [课题说明.md](课题说明.md) 为准。

## 目录约定

- `code/` 存放为课题编写的代码。
- `code/third_party/<仓库名>/` 集中存放从论文作者或其他上游仓库获取的参考实现。
- `doc/` 默认存放为课题新写的文档，例如调研笔记、实验记录、使用说明和论文草稿。
- `learn/` 存放个人学习资料和练习，日常处理课题任务时一般无需查看。
- `papers/` 存放需要阅读的论文。
- `data/` 可用于存放本地下载的数据集，已有 `.gitignore` 规则将其排除。

## AutoDL 服务器协作

- 在本地修改代码和文档，检查变更后执行 `git commit` 和 `git push`。不要通过 SSH、SCP 或 SFTP 直接上传项目文件。用 `.gitignore` 排除 Python 字节码、工具缓存、数据集和实验日志。
- 在现有 tmux 会话 `fundus` 中，训练相关任务默认使用第 1 窗口。Git 同步和其他操作共用一个辅助窗口，优先复用空闲的 `git-sync`，需要时再新建。不要打断正在运行的任务。
- 在服务器项目目录 `/root/autodl-tmp/fundus-mae` 检查工作区，再执行 `git pull --ff-only`。若拉取因网络问题失败或速度过慢，在同一窗口执行 `clashctl on` 后重试。遇到本地改动或分支分叉时保留现场，不强制覆盖。
- 拉取后核对本地、远端和服务器的提交号，确认版本一致后再运行实验。
- 耗时较长的任务可在确认启动正常后暂停观察。告知用户窗口名、查看进度的方法和完成标志，用户通知完成后再核对输出与日志。

## 课题实施

1. 用眼底彩照跑通随机掩码 MAE 的分块、编码和重建流程，建立可复现的基线。
2. 实现至少一种改进掩码策略，在相同数据划分和训练设置下与基线比较。
3. 将预训练编码器迁移到至少一个分割或分类任务，记录对比、消融和可视化结果。当前方案是用 EyePACS 彩照做预训练，在 FIVES 上做血管分割。
4. 记录正式实验的数据划分、训练配置、随机种子和评价指标。测试集用于最终评估，验证集用于调参。

## 代码撰写

- 编写或修改 Python 函数时，必须在函数体开头用简短的中文文档字符串（docstring）说明函数的用途。有返回值时，简要说明返回内容和多个返回值的顺序。
- 编写或修改代码时，必须在关键逻辑和不易理解的细节处添加中文注释，重点解释设计意图、处理依据或边界情况，避免逐行复述代码。

### 中文注释示例

以下函数摘自 [code/data.py](code/data.py)。

```python
def image_files(root):
    """递归收集目录下支持的图像文件，返回按路径排序的列表。"""
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def pretrain_split(root, fraction, seed, limit=None):
    """按患者分组划分预训练数据，依次返回训练集和验证集的图像路径列表。"""
    groups = defaultdict(list)
    for path in image_files(root):
        stem = path.stem.lower()
        # 去掉 EyePACS 文件名中的 _left 或 _right 后缀，避免同一患者的双眼图像分属训练集和验证集。
        # 缺少左右眼标记时，用文件路径作为分组键，每张图像单独成组。
        patient = stem.rsplit('_', 1)[0] if stem.endswith(('_left', '_right')) else str(path)
        groups[patient].append(path)

    # 先排序再用指定种子打乱，确保划分可复现。limit 限制的是组数，保留每组的全部图像。
    patients = sorted(groups)
    random.Random(seed).shuffle(patients)
    if limit is not None:
        patients = patients[:limit]
    if len(patients) < 2:
        raise ValueError(f'Need at least two image groups under {root}')
    # 按组数计算验证集大小，保证训练集和验证集各至少有一组。
    count = min(len(patients) - 1, max(1, round(len(patients) * fraction)))
    return ([p for key in patients[count:] for p in groups[key]],
            [p for key in patients[:count] for p in groups[key]])
```
