"""对照原始分割加载器，逐批核验缓存后的样本顺序、图像和标注。"""

import argparse
from pathlib import Path

import torch

from data import VesselImages, supervised_fives_split
from train import CachedVessels, loader


def verify(args):
    """以同一随机种子检查连续两轮输入，覆盖重新洗牌、翻转和尾批。"""
    device = torch.device(args.device)
    pairs, _, _ = supervised_fives_split(args.data, 0.1, args.seed)
    source = loader(VesselImages(pairs, args.size, augment=True), args, device, shuffle=True)
    cached = CachedVessels(pairs, args, device)
    for epoch in range(2):
        # 单进程时翻转使用主进程随机数；重置状态使两条路径从相同位置开始。
        state = torch.get_rng_state()
        expected = list(source)
        torch.set_rng_state(state)
        count = 0
        for i, (images, targets) in enumerate(cached):
            x, y = expected[i]
            if not torch.equal(images.cpu(), x) or not torch.equal(targets.cpu(), y):
                raise ValueError(f'第 {epoch+1} 轮第 {i+1} 批不一致')
            count += len(images)
        if count != len(pairs):
            raise ValueError('样本数不一致')
        print(f'epoch={epoch+1} identical={count} batches={len(expected)}', flush=True)
        del expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--size', type=int, default=448)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    verify(parser.parse_args())
