"""复核增强微调的固定轮验证指标和可视化，仅使用验证集。"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import DataLoader

from data import FundusImages, VesselImages, supervised_fives_split
from models import Encoder, MaskedAutoencoder, VesselSegmenter, interior_blocks, patchify, unpatchify
from phase4_queue import GROUPS
from train import VesselMetrics
from transfer_queue import SEEDS

OUT = Path('logs/p4-eval')


def thinning_rules():
    """按从北顺时针排列的八邻域，依次返回 Zhang-Suen 两个子步骤的删除表。"""
    ring = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    n, e, s, w = ring[:, ::2].T
    # 保留端点，且移除中心后邻域仍只有一段连续前景。
    count = ring.sum(1)
    base = (count >= 2) & (count <= 6) & ((~ring & np.roll(ring, -1, axis=1)).sum(1) == 1)
    return base & ~(e & s & (n | w)), base & ~(n & w & (e | s))


RULES = thinning_rules()


def skeleton(mask):
    """返回二维二值图的细化骨架，图像外部视为背景。"""
    padded = np.pad(mask.astype(np.uint8), 1)
    width = padded.shape[1]
    pixels = padded.ravel()
    active = np.flatnonzero(pixels)
    offsets = (-width, 1-width, 1, width+1, width, width-1, -1, -width-1)
    while True:
        before = len(active)
        for rule in RULES:
            # 每个子步骤同时删除，避免遍历顺序影响结果。
            code = np.zeros(len(active), dtype=np.uint8)
            for bit, offset in enumerate(offsets):
                code |= pixels[active + offset] << bit
            remove = rule[code]
            pixels[active[remove]] = 0
            active = active[~remove]
        if len(active) == before:
            return pixels.reshape(padded.shape)[1:-1, 1:-1].astype(bool)


def scores(hist, counts):
    """由概率直方图和骨架计数返回整个验证集的微平均指标。"""
    tp = hist.positive[::-1].cumsum()
    predicted = tp + hist.negative[::-1].cumsum()
    precision = np.divide(tp, predicted, out=np.ones_like(tp, dtype=float), where=predicted > 0)
    recall = tp / tp[-1]
    # 同分像素一起进入曲线，起点取 (0, 1)，使用梯形积分。
    area = np.dot(np.diff(np.r_[0, recall]), (precision + np.r_[1, precision[:-1]]) / 2)
    k = hist.bins // 2 - 1
    a, b, c, d, hits, thin = counts
    return dict(**hist.compute(), iou=tp[k] / (predicted[k] + tp[-1] - tp[k]),
                precision=precision[k] if predicted[k] else 0., recall=recall[k],
                pr_auc_binned=area, cldice=2*a*c / (a*d + b*c) if a and c else 0.,
                thin_center_recall=hits / thin if thin else None)


@torch.inference_mode()
def evaluate(folder, epoch, batches, references, examples):
    """返回固定轮指标与选定样本的二值预测字典。"""
    state = torch.load(folder / f'epoch-{epoch}.pt', map_location='cpu', weights_only=True)
    if state['epoch'] != epoch or state['size'] != 448:
        raise ValueError(folder)
    model = VesselSegmenter(Encoder(**state['encoder_config']))
    model.load_state_dict(state['model'])
    model.cuda().eval()
    hist = VesselMetrics()
    counts = np.zeros(6, dtype=np.float64)
    panels = {}
    i = 0
    for images, targets in batches:
        prob = model(images.cuda()).sigmoid().cpu()
        hist.update(prob, targets)
        for pred in prob[:, 0].numpy() >= 0.5:
            truth, center, thin = references[i]
            line = skeleton(pred)
            counts += [(line & truth).sum(), line.sum(), (center & pred).sum(), center.sum(),
                       (thin & pred).sum(), thin.sum()]
            if i in examples:
                panels[i] = pred
            i += 1
    return scores(hist, counts), panels


def panel(filename, titles, images, zoom=False):
    """保存并排对照图，按需附上固定中心区域的放大图。"""
    rows = 2 if zoom else 1
    fig, axes = plt.subplots(rows, len(images), figsize=(3*len(images), 3*rows), squeeze=False)
    for col, (title, image) in enumerate(zip(titles, images)):
        axes[0, col].set_title(title)
        for row in range(rows):
            axes[row, col].imshow(image if not row else image[160:288, 160:288],
                                  cmap='gray', interpolation='nearest', vmin=0, vmax=1)
            axes[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def reconstruction():
    """在同一张验证图上比较两种掩码及四组第 30 轮的随机掩码重建。"""
    images = []
    for group in GROUPS[1:]:
        phase = 2 if group in ('P0', 'P5') else 3
        folder = Path(f'logs/p{phase}-mae-{group}-s42')
        path = json.loads((folder / 'splits.json').read_text())['validation'][0]
        if not images:
            source = path
            photo, fov = FundusImages([Path('data/eyepacs-224-bmp') / path], 224, True)[0]
            x = photo[None]
            patches = patchify(x, 16)
            images.append(photo.permute(1, 2, 0))
        if path != source:
            raise ValueError(folder)
        state = torch.load(folder / 'epoch-30.pt', map_location='cpu', weights_only=True)
        model = MaskedAutoencoder(Encoder(**state['encoder_config']), 224, edges=phase == 3)
        model.load_state_dict(state['model'])
        model.eval()
        pred, mask = model(x, 0.75, generator=torch.Generator().manual_seed(42))
        if group == 'P0':
            _, guided = model(x, 0.75, 2, generator=torch.Generator().manual_seed(42),
                              interior=interior_blocks(x, fov[None], 16))
            for m in (mask, guided):
                images.append(unpatchify(patches.masked_fill(m[..., None], 0), 16, 224, 224)[0].permute(1, 2, 0))
        merged = torch.where(mask[..., None], pred, patches)
        images.append(unpatchify(merged, 16, 224, 224)[0].permute(1, 2, 0).clamp(0, 1))
    panel('masks.png', ['Input', 'Random', 'Interior'], images[:3])
    panel('reconstruction.png', ['Input', 'Random', *GROUPS[1:]], images[:2] + images[3:])


def main():
    """逐个核对划分和历史 Dice，保存逐种子结果、验证曲线和误差图。"""
    OUT.mkdir(exist_ok=True)
    root = Path('data/fives')
    _, pairs, _ = supervised_fives_split(root, 0.1, 42)
    manifest = [[p.relative_to(root).as_posix() for p in pair] for pair in pairs]
    if len(pairs) != 59:
        raise ValueError(len(pairs))
    batches = list(DataLoader(VesselImages(pairs, 448), batch_size=4))
    references, examples = [], {}
    for i, ((image, _), target) in enumerate(zip(pairs, torch.cat([y for _, y in batches]))):
        truth = target[0].numpy().astype(bool)
        center = skeleton(truth)
        # 448 分辨率下按局部半径定义细血管中心点，固定阈值，仅作辅助分析。
        references.append((truth, center, center & (distance_transform_edt(truth) <= 1.5)))
        examples.setdefault(image.stem.split('_')[-1], i)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    with (OUT / 'metrics.csv').open('w', newline='') as stream:
        writer = None
        for col, (percent, epoch) in enumerate([(10, 243), (100, 100)]):
            masks = []
            for group in GROUPS:
                curves = []
                for seed in SEEDS:
                    folder = Path(f'logs/p3-p{percent}-augment-{group}-s{seed}')
                    if json.loads((folder / 'splits.json').read_text())['validation'] != manifest:
                        raise ValueError(folder)
                    history = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
                    curves.append([r['validation']['dice'] for r in history])
                    values, samples = evaluate(folder, epoch, batches, references, examples.values())
                    if seed == 42:
                        masks.append(samples)
                    if len(history) != epoch or not np.isclose(values['dice'], curves[-1][-1], atol=1e-5):
                        raise ValueError((folder, values, curves[-1][-1]))
                    row = dict(percent=percent, group=group, seed=seed, epoch=epoch, **values)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print('CHECKED', folder, values['dice'], flush=True)
                axes[0, col].plot(range(1, epoch+1), np.mean(curves, axis=0), label=group)
                final = np.array(curves)[:, -1]
                axes[1, col].errorbar([GROUPS.index(group)], [final.mean()], yerr=[final.std(ddof=1)],
                                      fmt='o', capsize=5)
            axes[0, col].set(title=f'{percent}% labels', xlabel='Epoch', ylabel='Mean validation Dice')
            axes[0, col].legend()
            axes[1, col].set(xticks=range(len(GROUPS)), xticklabels=GROUPS, ylabel='Final Dice (mean ± SD)')
            for i in examples.values():
                truth = references[i][0]
                image = batches[i//4][0][i%4].permute(1, 2, 0)
                # 黑、橙、蓝、白分别对应 TN、FN、FP、TP。
                colors = np.array([[0, 0, 0], [255, 145, 35], [45, 155, 255], [255, 255, 255]], dtype=np.uint8)
                preds = [m[i] for m in masks]
                for mode, views in [('pred', preds), ('error', [colors[truth + 2*p] for p in preds])]:
                    panel(f'{mode}-{percent}-{pairs[i][0].stem}.png', ['Input', 'GT', *GROUPS],
                          [image, truth, *views], True)
    fig.tight_layout()
    fig.savefig(OUT / 'validation.png', dpi=160)
    plt.close(fig)
    reconstruction()
    print('PHASE4_EVAL_DONE')


if __name__ == '__main__':
    main()
