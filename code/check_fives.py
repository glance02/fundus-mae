"""核验本项目使用的 FIVES 官方划分及种子 42 下的监督样本清单。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from PIL import Image

from data import fives_pairs, fives_split, supervised_fives_split


def empty_mask(path):
    """按原图分辨率检查血管标注，返回是否全黑。"""
    with Image.open(path) as raw:
        return raw.convert('L').getbbox() is None


def verify(root, previous=None):
    """检查空标注、剩余样本顺序和官方测试配对，可选对照预实验清单。"""
    original = fives_split(root, 0.1, 42)
    train, val, excluded = supervised_fives_split(root, 0.1, 42)
    # 只扫描官方训练标注；官方测试集只按文件名核对配对数量。
    masks = [mask for pairs in original for _, mask in pairs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        empty = {p.name for p, flag in zip(masks, pool.map(empty_mask, masks)) if flag}
    if empty != {'447_G.png', '448_G.png'}:
        raise ValueError(f'空标注与已核实版本不同，请复核数据：{sorted(empty)}')
    counts = len(train), len(val), len(fives_pairs(root, 'test'))
    if counts != (539, 59, 200):
        raise ValueError(f'划分数量异常：{counts}')
    prior = json.loads(previous.read_text(encoding='utf-8')) if previous else None
    for name, before, after in zip(('train', 'validation'), original, (train, val)):
        if prior is not None:
            before = [(root / p, root / m) for p, m in prior[name]]
        if after != [pair for pair in before if pair[1].name not in empty]:
            raise ValueError(f'{name} 样本归属或顺序发生变化')
    print(excluded)
    print(f'FIVES OK train={counts[0]} validation={counts[1]} test={counts[2]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    verify(args.data, args.previous)
