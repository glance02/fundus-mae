"""将 EyePACS 原图按预训练流程转换为可直接读取的无损 BMP 缓存。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

from PIL import Image, ImageOps
import torch

from data import FundusImages, image_files, pretrain_split


def convert_one(job):
    """按预训练顺序处理单张原图，写入并回读验证无损缓存。"""
    source, target, size = job
    with Image.open(source) as raw:
        rgb = ImageOps.exif_transpose(raw).convert('RGB')
    # 与 FundusImages 保持相同的补边和插值；BMP 不携带原图的方向信息。
    image = ImageOps.pad(rgb, (size, size), Image.Resampling.BILINEAR)
    image.save(target, format='BMP')
    with Image.open(target) as cached:
        if cached.size != image.size or cached.convert('RGB').tobytes() != image.tobytes():
            raise ValueError(f'缓存像素不一致：{source}')


def check_split(source, cache):
    """按种子 42 验证原图与缓存的训练、验证清单及顺序，返回两组样本数。"""
    original = pretrain_split(source, 0.1, 42)
    converted = pretrain_split(cache, 0.1, 42)
    for before, after in zip(original, converted):
        if [p.relative_to(source).with_suffix('.bmp') for p in before] != [
                p.relative_to(cache) for p in after]:
            raise ValueError('缓存与原始数据划分不一致')
    return tuple(map(len, original))


def main():
    """先在临时目录检查少量双眼样本，再并行构建并发布完整缓存。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    src, dst = args.data.resolve(), args.output.resolve()
    if dst.exists() or src in dst.parents or min(args.size, args.workers) < 1:
        parser.error('输出须为原图目录外的新目录，尺寸和进程数须为正数')
    torch.set_num_threads(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sample = pretrain_split(src, 0.1, 42, limit=8)
    with TemporaryDirectory(dir=dst.parent) as temp:
        original, cached = Path(temp) / 'original', Path(temp) / 'cached'
        original.mkdir()
        cached.mkdir()
        for path in sample[0] + sample[1]:
            shutil.copyfile(path, original / path.name)
            convert_one((path, cached / path.with_suffix('.bmp').name, args.size))
        counts = check_split(original, cached)
        # 用实际训练数据集再次读取，验证浮点张量和视野估计均完全一致。
        a, b = [FundusImages(image_files(root), args.size, with_fov=True)
                for root in (original, cached)]
        for i in range(len(a)):
            if not all(torch.equal(x, y) for x, y in zip(a[i], b[i])):
                raise ValueError(f'输入或视野不一致：{a.paths[i]}')
        print(f'CHECK OK images={len(a)} split={counts} RGB/FOV identical', flush=True)
    if args.check_only:
        return

    paths = image_files(src)
    targets = [p.relative_to(src).with_suffix('.bmp') for p in paths]
    if len(set(targets)) != len(paths):
        raise ValueError('更换扩展名后存在同名文件')
    # 预留每张图的文件系统开销及额外 1 GiB 空间。
    if shutil.disk_usage(dst.parent).free < len(paths) * (args.size**2 * 3 + 8192) + 2**30:
        raise OSError('缓存目录所在磁盘空间不足')
    staging = dst.with_name(dst.name + '.partial')
    staging.mkdir()
    for parent in {p.parent for p in targets}:
        (staging / parent).mkdir(parents=True, exist_ok=True)
    jobs = ((p, staging / t, args.size) for p, t in zip(paths, targets))
    start = monotonic()
    print(f'BUILD images={len(paths)} workers={args.workers}', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(convert_one, jobs, chunksize=8), 1):
            if i % 500 == 0 or i == len(paths):
                elapsed = monotonic() - start
                print(f'{i}/{len(paths)}  {i/elapsed:.1f} images/s  ETA {elapsed*(len(paths)-i)/i:.0f}s',
                      flush=True)
    counts = check_split(src, staging)
    # 最后一步才发布，避免训练程序误读未完成的缓存。
    staging.rename(dst)
    print(f'CACHE READY {dst} images={len(paths)} split={counts}', flush=True)


if __name__ == '__main__':
    main()
