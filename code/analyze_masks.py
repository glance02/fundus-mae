"""在训练子集上比较不同掩码，并用 FIVES 训练标注检查结构分数与血管占比的关系。"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from data import FundusImages, fives_split, label_subset, pretrain_split, supervised_fives_split
from models import fov_coverage, interior_blocks, rank_mask, structure_scores, unpatchify
from train import positive, ratio, write_json


def vessel_fraction(path, size, patch):
    """按预训练彩照的补边方式对齐标注，返回各块的血管像素占比。"""
    with Image.open(path) as raw:
        mask = ImageOps.pad(raw.convert('L'), (size, size), Image.Resampling.NEAREST)
    binary = torch.from_numpy(np.asarray(mask) > 0)
    return fov_coverage(binary[None, None], patch)[0]


def draw_panel(path, image, fov, scores, masks, patch):
    """保存原图、视野、结构分数及各策略在第一次采样时的可见区域对照图。"""
    size = image.shape[-1]
    panels = [('RGB', image), ('FOV', fov.float())]
    for label, values in [('Score', scores), *masks.items()]:
        grid = unpatchify(values.reshape(1, -1, 1).expand(-1, -1, patch ** 2), patch, size, size)[0]
        # 遮挡区域用中灰色标出，避免与原图的黑色背景混淆。
        panels.append((label, grid if label == 'Score' else image.masked_fill(grid, 0.5)))
    canvas = Image.new('RGB', (size * 4, (size + 25) * ((len(panels) + 3) // 4)), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, (label, tensor) in enumerate(panels):
        x, y = index % 4 * size, index // 4 * (size + 25)
        array = tensor.expand(3, -1, -1).permute(1, 2, 0).mul(255).byte().numpy()
        canvas.paste(Image.fromarray(array), (x, y))
        draw.text((x + 5, y + size + 5), label, fill='black')
    canvas.save(path)


def sample_rows(image, fov, args, generator, panel=None, vessels=None):
    """返回各策略的逐图统计、有效块标记和结构分数，供配对比较与血管分析使用。"""
    patch = args.patch_size
    scores = structure_scores(image[None], patch)[0]
    coverage = fov_coverage(fov[None], patch)[0]
    valid = coverage >= args.fov_min
    # 沿用早期诊断的近黑像素口径，独立于连通区域筛选，避免用同一个阈值自证效果。
    background = fov_coverage((image.amax(0) < 0.06)[None, None], patch)[0] >= 0.9
    interior = interior_blocks(image[None], fov[None], patch)[0]
    noise = torch.rand((args.repeats, scores.numel()), generator=generator)
    methods = [('E1', False, 0), ('E2', True, 0), ('E3', True, args.strength),
               ('E4', True, -args.strength), ('E5', False, args.strength), ('Soft', False, 0),
               ('Interior', False, args.strength)]
    rows, masks = [], {}
    for name, constrained, strength in methods:
        eligible = valid.expand_as(noise) if constrained else None
        bias = args.fov_bias * coverage if name == 'Soft' else None
        candidates = interior.expand_as(noise) if name == 'Interior' else None
        visible, mask = rank_mask(noise, args.mask_ratio, scores, strength, eligible, bias, interior=candidates)
        # E1 总是首个策略。共用噪声，按每次采样新进入可见集合的块数统计替换量。
        if name == 'E1':
            baseline = mask
        if name == 'Interior' and not torch.equal(mask[:, ~interior], baseline[:, ~interior]):
            raise RuntimeError('Interior reordering changed blocks outside the candidate set')
        replaced = baseline.gather(1, visible).float().sum(1)
        # 按覆盖率累加遮挡区域的有效像素，避免将边界块整体计入或排除。
        masked_fov = (mask * coverage).sum(1)
        masks[name] = mask[0]
        selected = valid[visible]
        rows.append(dict(method=name, fov_fraction=fov.float().mean().item(),
                         eligible_blocks=valid.sum().item(), interior_blocks=interior.sum().item(),
                         visible_blocks=visible.shape[1], replaced_visible=replaced.mean().item(),
                         visible_background_fraction=background[visible].float().mean().item(),
                         visible_eligible=selected.float().sum(1).mean().item(),
                         masked_fov_fraction=(masked_fov / mask.sum(1)).mean().item(),
                         visible_score=scores[visible].mean().item(),
                         masked_score=((mask * scores).sum(1) / mask.sum(1)).mean().item(),
                         insufficient=int(valid.sum() < visible.shape[1])))
        if vessels is not None:
            # 标注只用于采样后的核查。每块等面积，块内占比求和后作比即为被遮挡的血管像素比例。
            total = vessels.sum()
            rows[-1]['masked_vessel_fraction'] = (
                ((mask * vessels).sum(1) / total).mean().item() if total > 0 else None)
    if panel is not None:
        draw_panel(panel, image, fov, scores, masks, patch)
    return rows, valid, scores


def main():
    """抽样训练图像并保存路径、配置、逐图指标、总体均值和掩码对照图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fives', action='store_true', help='Use only the FIVES training split')
    parser.add_argument('--label-percent', type=positive, help='Use the supervised FIVES subset at this percentage')
    parser.add_argument('--subset-seed', type=int, help='Use the same training subset seed as segment')
    parser.add_argument('--samples', type=positive, default=64)
    parser.add_argument('--repeats', type=positive, default=100)
    parser.add_argument('--panels', type=positive, default=4)
    parser.add_argument('--size', type=positive, default=224)
    parser.add_argument('--patch-size', type=positive, default=16)
    parser.add_argument('--fov-min', type=ratio, default=0.5)
    parser.add_argument('--fov-bias', type=float, default=0.5)
    parser.add_argument('--strength', type=float, default=2.0)
    parser.add_argument('--mask-ratio', type=ratio, default=0.75)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--val-fraction', type=ratio, default=0.1)
    args = parser.parse_args()
    if args.label_percent is not None and (not args.fives or args.label_percent > 100):
        parser.error('--label-percent requires --fives and a percentage in 1..100')
    if args.subset_seed is not None and args.label_percent in (None, 100):
        parser.error('--subset-seed requires a reduced --label-percent')
    if not 0 <= args.fov_bias <= 10:
        parser.error('fov-bias must be in [0, 10]')
    if args.size % args.patch_size or not 0 < args.strength <= 10:
        parser.error('size must be divisible by patch-size and strength must be in (0, 10]')
    torch.set_num_threads(1)
    # 先按正式实验规则排除验证集，再随机抽取训练图片，血管标注仅用于独立诊断。
    if args.label_percent is not None:
        # 指定比例时与监督微调使用同一批训练图，未指定时保留第一阶段的采样清单。
        pairs, _, _ = supervised_fives_split(args.data, args.val_fraction, args.split_seed)
        pairs = label_subset(pairs, args.label_percent, args.subset_seed)
    elif args.fives:
        pairs, _ = fives_split(args.data, args.val_fraction, args.split_seed)
    else:
        train, _ = pretrain_split(args.data, args.val_fraction, args.split_seed)
        pairs = [(path, None) for path in train]
    random.Random(args.seed).shuffle(pairs)
    pairs = pairs[:args.samples]
    dataset = FundusImages([p for p, _ in pairs], args.size, with_fov=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', vars(args))
    generator = torch.Generator().manual_seed(args.seed)
    rows, correlations = [], []
    for i, (path, label) in enumerate(pairs):
        image, fov = dataset[i]
        panel = args.output / f'panel-{i:03}.png' if i < args.panels else None
        vessels = vessel_fraction(label, args.size, args.patch_size) if label is not None else None
        stats, valid, scores = sample_rows(image, fov, args, generator, panel, vessels)
        corr = None
        if label is not None:
            # 只在有效块内做图内相关分析，剔除恒定数组，避免背景或图间差异放大相关性。
            x = scores[valid].numpy()
            y = vessels[valid].numpy()
            if len(x) >= 2 and np.ptp(x) and np.ptp(y):
                corr = float(np.corrcoef(x, y)[0, 1])
                correlations.append(corr)
        for row in stats:
            rows.append(dict(image=path.relative_to(args.data).as_posix(), vessel_r=corr, **row))
    with (args.output / 'images.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(images=len(pairs), methods={})
    for name in sorted({row['method'] for row in rows}):
        group = [row for row in rows if row['method'] == name]
        summary['methods'][name] = {}
        for key in group[0]:
            if key not in ('image', 'vessel_r', 'method'):
                # 无血管像素的图不能当作遮挡比例为零，单独记录有效图数。
                values = [row[key] for row in group if row[key] is not None]
                summary['methods'][name][key] = float(np.mean(values)) if values else None
    if args.fives:
        count = sum(row['masked_vessel_fraction'] is not None for row in rows if row['method'] == 'E1')
        summary.update(vessel_fraction_images=count, vessel_r_images=len(correlations),
                       mean_vessel_r=float(np.mean(correlations)) if correlations else None)
    write_json(args.output / 'summary.json', summary)
    print(args.output / 'summary.json')


if __name__ == '__main__':
    main()
