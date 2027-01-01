"""加载眼底彩照和血管标注，并按指定种子划分训练集与验证集。"""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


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


def fives_pairs(root, split):
    """按文件名配对 FIVES 彩照与血管标注，返回按文件名排序的路径对列表。"""
    originals = {p.name: p for p in image_files(root / split / 'Original')}
    masks = {p.name: p for p in image_files(root / split / 'Ground truth')}
    # 检查两侧文件名集合，避免漏标或多余标注导致配对错误。
    if not originals or originals.keys() != masks.keys():
        raise ValueError(f'Expected matching Original and Ground truth filenames under {root / split}')
    return [(originals[name], masks[name]) for name in sorted(originals)]


def fives_split(root, fraction, seed):
    """按诊断类别分层划分 FIVES 官方训练集，依次返回训练和验证用的路径对列表。"""
    groups = defaultdict(list)
    for pair in fives_pairs(root, 'train'):
        # 取文件名末尾的诊断类别分组，例如 100_D.png 属于 D 类。
        groups[pair[0].stem.rsplit('_', 1)[-1]].append(pair)
    rng = random.Random(seed)
    train, validation = [], []
    for pairs in groups.values():
        rng.shuffle(pairs)
        # 每类至少保留一张训练图，只有一张图的类别全部留给训练集。
        count = min(len(pairs) - 1, max(1, round(len(pairs) * fraction)))
        validation.extend(pairs[:count])
        train.extend(pairs[count:])
    if not train or not validation:
        raise ValueError('FIVES needs both training and validation images')
    # 合并各类别后再打乱，避免按数量截取样本时只取到排在前面的类别。
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def supervised_fives_split(root, fraction, seed):
    """先分层划分再核验已知空标注，依次返回训练对、验证对和排除记录。"""
    train, validation = fives_split(root, fraction, seed)
    excluded = []
    # 仅在监督任务中过滤，保留原划分的随机顺序和独立掩码分析的样本范围。
    for name, pairs in [('train', train), ('validation', validation)]:
        kept = []
        for image, mask in pairs:
            if mask.name in {'447_G.png', '448_G.png'}:
                # 按原始分辨率检查；若发布方补充了血管标注，保留修正后的样本。
                with Image.open(mask) as raw:
                    if raw.convert('L').getbbox() is None:
                        excluded.append(dict(split=name, image=image.relative_to(root).as_posix(),
                                             mask=mask.relative_to(root).as_posix(), reason='原始血管标注全黑'))
                        continue
            kept.append((image, mask))
        if not kept:
            raise ValueError(f'No usable FIVES pairs in {name}')
        pairs[:] = kept
    return train, validation, excluded


def label_subset(pairs, percent, subset_seed=None):
    """按诊断类别分层抽取嵌套训练子集，返回保持原顺序的样本对。"""
    if not pairs or not 1 <= percent <= 100:
        raise ValueError('Expected nonempty pairs and 1 to 100 percent')
    if percent == 100:
        return pairs
    groups = defaultdict(list)
    for index, (image, _) in enumerate(pairs):
        groups[image.stem.rsplit('_', 1)[-1]].append(index)
    # 沿用划分种子的类内顺序，按各类相对位置交错排序。各比例取同一序列的前缀。
    ranked = sorted(((i + 0.5) / len(group), index)
                    for group in groups.values() for i, index in enumerate(group))
    count = max(1, (len(pairs) * percent + 50) // 100)
    selected = [index for _, index in ranked[:count]]
    if subset_seed is not None:
        # 先按原始下标决出并列名次，再在每类内部替换成员，避免换种子改变各类名额。
        # 各比例都打乱完整的类内序列，使同一种子的较小子集始终包含在较大子集中。
        rng = random.Random(subset_seed)
        replacements = {}
        for group in groups.values():
            shuffled = group.copy()
            rng.shuffle(shuffled)
            replacements.update(zip(group, shuffled))
        selected = [replacements[index] for index in selected]
    return [pairs[i] for i in sorted(selected)]


def image_tensor(image):
    """将 RGB 彩照转换为取值在 [0, 1] 的浮点张量，维度依次为通道、高、宽。"""
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255


def field_of_view(image):
    """估计眼底视野，返回与输入彩照等宽高的单通道布尔张量。"""
    from scipy import ndimage

    # 与结构评分共用近黑阈值。保留最大的八连通区域，减少边角文字和孤立亮点的干扰。
    foreground = image.amax(dim=0).numpy() >= 0.06
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3)))
    if not count:
        return torch.from_numpy(foreground).unsqueeze(0)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    # 填补被眼底区域包围的暗孔，避免把局部暗斑当作视野外背景。
    return torch.from_numpy(ndimage.binary_fill_holes(labels == largest)).unsqueeze(0)


class FundusImages(Dataset):
    """为 MAE 预训练按需读取眼底彩照。"""
    def __init__(self, paths, size, with_fov=False):
        """记录彩照路径、目标边长和是否同时生成视野标注。"""
        self.paths = paths
        self.with_fov = with_fov
        self.size = size

    def __len__(self):
        """返回彩照数量。"""
        return len(self.paths)

    def __getitem__(self, index):
        """返回等比缩放补边后的彩照，启用视野估计时依次返回彩照和视野掩码。"""
        with Image.open(self.paths[index]) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
        image = ImageOps.pad(image, (self.size, self.size), Image.Resampling.BILINEAR)
        tensor = image_tensor(image)
        return (tensor, field_of_view(tensor)) if self.with_fov else tensor


class VesselImages(Dataset):
    """为血管分割提供空间对齐的眼底彩照和二值标注。"""
    def __init__(self, pairs, size, augment=False):
        """记录图像与标注路径对、目标边长及是否启用随机增强。"""
        self.pairs = pairs
        self.size = size
        self.augment = augment

    def __len__(self):
        """返回图像与标注的配对数量。"""
        return len(self.pairs)

    def __getitem__(self, index):
        """依次返回彩照张量和单通道血管标注张量。"""
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as raw:
            image = raw.convert('RGB')
        with Image.open(mask_path) as raw:
            mask = raw.convert('L')
        if image.size != mask.size:
            raise ValueError(f'Image and mask sizes differ: {image_path} and {mask_path}')
        size = (self.size, self.size)
        image = image.resize(size, Image.Resampling.BILINEAR)
        # 标注用最近邻插值，避免边缘产生中间灰度值，在二值化时扩大血管区域。
        mask = mask.resize(size, Image.Resampling.NEAREST)
        # 彩照和标注共用一次随机判断，保证翻转后像素仍然对齐。
        if self.augment and torch.rand(()).item() < 0.5:
            image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        target = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)).unsqueeze(0)
        return image_tensor(image), target
