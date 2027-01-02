"""Train MAE and FIVES baselines, or evaluate a trained segmenter."""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from data import FundusImages, VesselImages, fives_pairs, label_subset, pretrain_split, supervised_fives_split
from models import (Encoder, MaskedAutoencoder, VesselSegmenter, fov_coverage, green_edges, interior_blocks, patchify,
                    reconstruction_loss, reconstruction_target, unpatchify, vessel_loss)


def write_json(path, value):
    """将实验配置或结果以 UTF-8 编码写入 JSON 文件。"""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def record_epoch(output, row):
    """打印本轮指标，并追加到实验目录的逐轮日志。"""
    print(json.dumps(row, allow_nan=False), flush=True)
    with (output / 'history.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(row, allow_nan=False) + '\n')


def checkpoint(output, state, name='best'):
    """将最佳模型或指定轮次的状态保存到实验目录。"""
    # 先完整写入临时文件再替换，避免保存中断时损坏已有的最佳模型。
    temporary = output / f'{name}.tmp'
    torch.save(state, temporary)
    temporary.replace(output / f'{name}.pt')


def manifest(output, root, **splits):
    """保存各数据子集的相对路径清单，便于复现实验划分。"""
    def relative(path):
        """返回相对于数据集根目录的路径字符串，统一使用正斜杠。"""
        return path.relative_to(root).as_posix()

    # 预训练每条记录只有彩照路径，分割任务还需保留对应的标注路径。
    write_json(output / 'splits.json', {
        name: [[relative(p) for p in row] if isinstance(row, tuple) else relative(row) for row in rows]
        for name, rows in splits.items()
    })


def loader(dataset, args, device, shuffle=False):
    """按运行参数构建并返回使用指定随机种子的数据加载器。"""
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(args.seed))


def save_panel(path, *images):
    """将输入张量按顺序横向拼接，保存为一张对比图。"""
    rgb = [img.detach().clamp(0, 1).mul(255).byte().cpu().numpy().transpose(1, 2, 0) for img in images]
    # 把单通道标注和概率图扩展为三通道，便于和彩照并排显示。
    rgb = [np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img for img in rgb]
    Image.fromarray(np.concatenate(rgb, axis=1)).save(path)


def encoder_config(args, image_size):
    """检查分块和多头注意力的维度约束，返回编码器配置字典。"""
    if image_size % args.patch_size or args.dim % args.heads:
        raise ValueError('Image size must be divisible by patch size, and dim by heads')
    return dict(image_size=image_size, patch_size=args.patch_size, dim=args.dim,
                depth=args.depth, heads=args.heads)


def pretrain(args, device):
    """训练掩码自编码器，保存验证重建损失最低的模型及重建示例。"""
    config = encoder_config(args, args.size)
    train, validation = pretrain_split(args.data, args.val_fraction, args.split_seed, args.limit)
    manifest(args.output, args.data, train=train, validation=validation)
    use_fov = args.fov_min is not None or args.fov_bias > 0 or args.fov_weight != 1 or args.interior_only
    batches = loader(FundusImages(train, args.size, with_fov=use_fov), args, device, shuffle=True)
    validation_batches = loader(FundusImages(validation, args.size, with_fov=True), args, device)
    model = MaskedAutoencoder(Encoder(**config), args.size, edges=bool(args.edge_weight)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        # 与分割日志保持相同计时边界，包含验证和视野计算，不含权重写盘。
        started = perf_counter()
        model.train()
        total = edge_total = 0.0
        for batch in batches:
            images, fov = batch if use_fov else (batch, None)
            images = images.to(device)
            if use_fov:
                fov = fov.to(device)
            # 采样偏置和损失权重独立开关，便于单因素消融。
            eligible = bias = interior = None
            if args.interior_only:
                # 和随机基线共用采样噪声，限制的是结构引导的作用范围，仍允许看到背景。
                interior = interior_blocks(images, fov, args.patch_size)
            elif args.fov_min is not None or args.fov_bias:
                coverage = fov_coverage(fov, args.patch_size)
                if args.fov_min is not None:
                    eligible = coverage >= args.fov_min
                else:
                    bias = args.fov_bias * coverage
            prediction, mask, *edges = model(images, args.mask_ratio, args.strength, eligible=eligible,
                                             visibility_bias=bias, interior=interior,
                                             return_edges=bool(args.edge_weight))
            loss = reconstruction_loss(prediction, images, mask, args.patch_size, fov=fov,
                                       fov_weight=args.fov_weight, normalize=args.norm_pix_loss)
            if edges:
                # 两个方向的差分绝对值之和最大为 2。目标只用于监督遮挡块，不输入编码器。
                target = patchify(green_edges(images) / 2, args.patch_size)
                edge_loss = (edges[0] - target).square().mean(-1)[mask].mean()
                loss = loss + args.edge_weight * edge_loss
                edge_total += edge_loss.detach() * len(images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # 按实际批量加权，避免最后一个较小的批次在整轮平均损失中占比过大。
            total += loss.item() * len(images)
        validation_loss, fov_loss, fov_share, panels = validate_mae(model, validation_batches, args, device)
        space = 'normalized' if args.norm_pix_loss else 'rgb'
        record_epoch(args.output, dict(epoch=epoch, train_loss=total / len(train),
                                       train_edge_mse=float(edge_total) / len(train) if args.edge_weight else None,
                                       val_loss=validation_loss, val_fov_mse=fov_loss,
                                       val_fov_error_share=fov_share, target_space=space,
                                       epoch_seconds=round(perf_counter() - started, 3)))
        # 固定轮次快照用于同一条训练轨迹上的迁移对照，与验证集最优权重分开。
        state = dict(kind='mae', epoch=epoch, encoder_config=config, target_space=space,
                     encoder=model.encoder.state_dict(), model=model.state_dict())
        if epoch in args.save_epochs:
            checkpoint(args.output, state, f'epoch-{epoch}')
        if validation_loss < best:
            best = validation_loss
            checkpoint(args.output, state)
            filename = 'reconstruction-normalized.png' if args.norm_pix_loss else 'reconstruction.png'
            save_panel(args.output / filename, *panels)


@torch.inference_mode()
def validate_mae(model, batches, args, device):
    """依次返回全图和视野内遮挡均方误差、视野内平方误差占比及首张样本的对照图。"""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(args.split_seed)
    total = 0.0
    panels = None
    fov_error, fov_pixels, masked_error = 0.0, 0, 0.0
    for images, fov in batches:
        images = images.to(device)
        # 验证时统一关闭视野约束和结构引导，每轮从相同的随机种子开始采样。
        prediction, mask = model(images, args.mask_ratio, generator=generator)
        # 验证始终不加权。标准化预测只与标准化目标比较，避免借用遮挡块真值还原亮度。
        target = reconstruction_target(images, args.patch_size, args.norm_pix_loss)
        errors = (prediction - target).square()
        total += errors.mean(dim=-1)[mask].mean().item() * len(images)
        # 按实际像素汇总，跨越视野边界的块只统计内部像素，不改变选取最佳权重的规则。
        region = patchify(fov.to(device), args.patch_size) & mask.unsqueeze(-1)
        pixel_error = errors.reshape(*mask.shape, 3, -1).mean(dim=2)
        # 用同一批掩码的误差总和计算贡献，不能把视野面积占比当作损失占比。
        masked_error += (mask.unsqueeze(-1) * pixel_error).sum().item()
        fov_error += (region * pixel_error).sum().item()
        fov_pixels += region.sum().item()
        if panels is None:
            original, predicted = target[:1], prediction[:1]
            if args.norm_pix_loss:
                # 仅供显示，将目标与预测的 [-3, 3] 映射到相同灰度范围。
                original, predicted = original / 6 + 0.5, predicted / 6 + 0.5
            masked = mask[:1].unsqueeze(-1)
            masked_image = unpatchify(original.masked_fill(masked, 0), args.patch_size, args.size, args.size)
            # 可见区域保留原始像素，只在遮挡位置填入模型预测。
            merged = unpatchify(torch.where(masked, predicted, original), args.patch_size, args.size, args.size)
            reference = unpatchify(original, args.patch_size, args.size, args.size)
            panels = reference[0].cpu(), masked_image[0].cpu(), merged[0].cpu()
    return (total / len(batches.dataset), fov_error / fov_pixels if fov_pixels else None,
            fov_error / masked_error if masked_error else None, panels)


class VesselMetrics:
    """用 4096 个概率区间累计像素计数，无需保存全部预测即可计算 Dice 和近似 ROC-AUC。"""

    bins = 4096

    def __init__(self):
        """分别为血管和背景像素初始化概率直方图。"""
        self.positive = np.zeros(self.bins, dtype=np.int64)
        self.negative = np.zeros(self.bins, dtype=np.int64)

    def update(self, probability, targets):
        """按真实类别累计本批像素的预测概率分布。"""
        scores = (probability.detach().cpu().numpy().ravel() * self.bins).astype(np.int64)
        # 概率恰为 1 时会得到越界索引，将其归入最后一个区间。
        scores = np.minimum(scores, self.bins - 1)
        labels = targets.cpu().numpy().ravel().astype(bool)
        self.positive += np.bincount(scores[labels], minlength=self.bins)
        self.negative += np.bincount(scores[~labels], minlength=self.bins)

    def compute(self):
        """返回包含全局 Dice 和近似 ROC-AUC 的字典，无法定义的指标记为 None。"""
        positives, negatives = self.positive.sum(), self.negative.sum()
        # 以 0.5 为阈值，将直方图后半段的像素判为血管。
        true_positive = self.positive[self.bins // 2:].sum()
        predicted_positive = true_positive + self.negative[self.bins // 2:].sum()
        denominator = positives + predicted_positive
        dice = float(2 * true_positive / denominator) if denominator else None
        if not positives or not negatives:
            return dict(dice=dice, roc_auc_binned=None)
        # 对每个血管像素，统计预测分数更低的背景像素数，同一区间的并列样本各计半分。
        below = np.cumsum(self.negative) - self.negative
        auc = np.dot(self.positive / positives, (below + self.negative / 2) / negatives)
        return dict(dice=dice, roc_auc_binned=float(auc))


@torch.inference_mode()
def evaluate_vessels(model, batches, device):
    """返回分割指标字典和首张样本的对比图张量，依次为原图、标注、概率图和二值预测。"""
    model.eval()
    metrics = VesselMetrics()
    panels = None
    total = 0.0
    count = 0
    for images, targets in batches:
        # 兼容预加载的批次列表，按实际图片数计算损失。
        count += len(images)
        logits = model(images.to(device))
        probability = logits.sigmoid()
        total += vessel_loss(logits, targets.to(device)).item() * len(images)
        metrics.update(probability, targets)
        if panels is None:
            panels = images[0], targets[0], probability[0].cpu(), (probability[0] >= 0.5).float().cpu()
    return dict(loss=total / count, **metrics.compute()), panels


class FlipIndices:
    """只让加载进程生成样本编号和翻转决策，避免跨进程传递显存张量。"""

    def __init__(self, count):
        """记录训练集大小，翻转版本在缓存后半段。"""
        self.count = count

    def __len__(self):
        """返回每轮原始样本数。"""
        return self.count

    def __getitem__(self, index):
        """沿用原数据集每样本一次随机抽样，返回对应方向的缓存下标。"""
        return index + self.count if torch.rand(()).item() < 0.5 else index


class CachedVessels:
    """按原始顺序预加载训练图和标注，按轮重新洗牌和随机翻转。"""

    def __init__(self, pairs, args, device):
        """在目标设备缓存原图与水平镜像，共用索引保证图像与标注对齐。"""
        source = VesselImages(pairs, args.size)
        self.indices = loader(FlipIndices(len(source)), args, device, shuffle=True)
        # 单独的加载器使用独立种子，不消耗训练采样器的随机数。
        self.images = torch.empty((2 * len(source), 3, args.size, args.size), device=device)
        self.targets = torch.empty_like(self.images[:, :1], memory_format=torch.contiguous_format)
        start = 0
        for images, targets in loader(source, args, device):
            end = start + len(images)
            for cache, values in ((self.images, images), (self.targets, targets)):
                cache[start:end].copy_(values, non_blocking=True)
                cache[len(source)+start:len(source)+end].copy_(cache[start:end].flip(-1))
            start = end

    def __iter__(self):
        """按批返回图像与标注，保留末尾不足一批的样本。"""
        for indices in self.indices:
            ids = indices.to(self.images.device, non_blocking=True)
            yield self.images.index_select(0, ids), self.targets.index_select(0, ids)


def augment_vessels(images, targets, generator):
    """共用翻转和转角，依次返回增强后的图像与二值标注。"""
    u = torch.rand(len(images), 5, 1, 1, device=images.device, generator=generator)
    flip = u[:, :1] < 0.5
    images = torch.where(flip, images.flip(-2), images)
    targets = torch.where(flip, targets.flip(-2), targets)
    angle = (u[:, 1, 0, 0] - 0.5) * math.pi / 9
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    theta = torch.stack([c, -s, z, s, c, z], 1).reshape(-1, 2, 3)
    grid = torch.nn.functional.affine_grid(theta, images.shape, align_corners=False)
    images = torch.nn.functional.grid_sample(images, grid, align_corners=False)
    # 标签采用最近邻，强度变换仅施加在图像上，乘法亮度调整保留黑色背景。
    targets = torch.nn.functional.grid_sample(targets, grid, mode='nearest', align_corners=False)
    images = images.pow(0.85 + 0.3 * u[:, 2:3])
    mean = images.mean((-2, -1), keepdim=True)
    images = (images - mean) * (0.9 + 0.2 * u[:, 3:4]) + mean
    noise = torch.randn(images.shape, device=images.device, generator=generator)
    return (images * (0.9 + 0.2 * u[:, 4:5]) + 0.005 * noise).clamp(0, 1), targets


def layer_groups(model, lr):
    """构造并返回从编码器末层向输入端逐层衰减的优化器参数组。"""
    enc = model.encoder
    depth = len(enc.blocks) - 1
    # 末尾 LayerNorm 和最后一个 Transformer 层均使用编码器基准学习率。
    groups = [dict(params=model.head.parameters()),
              dict(params=[enc.position, *enc.patch_embed.parameters()], lr=lr * 0.8 ** depth)]
    for i, block in enumerate(enc.blocks):
        groups.append(dict(params=block.parameters(), lr=lr * 0.8 ** max(0, depth - i - 1)))
    return groups


def segment(args, device):
    """训练血管分割模型，保存验证集 Dice 最高的模型及预测示例。"""
    pretrained = torch.load(args.encoder, map_location='cpu', weights_only=True) if args.encoder else None
    if pretrained is not None and pretrained.get('kind') != 'mae':
        raise ValueError('--encoder requires a pretraining checkpoint')
    # 迁移时沿用预训练编码器的网格和层配置，保证权重形状匹配。
    config = pretrained['encoder_config'] if pretrained else encoder_config(args, args.encoder_size)
    if args.size % config['patch_size']:
        raise ValueError('Segmentation image size must be divisible by the encoder patch size')
    encoder = Encoder(**config)
    if pretrained:
        encoder.load_state_dict(pretrained['encoder'])
    model = VesselSegmenter(encoder, args.detail_head).to(device)
    train, validation, excluded = supervised_fives_split(args.data, args.val_fraction, args.split_seed)
    # 少标注实验只缩减训练集，验证集与全量实验一致。
    train = label_subset(train, args.label_percent, args.subset_seed)
    # 先分层划分再分别截取，便于小规模试跑时沿用完整实验的划分。
    train, validation = train[:args.limit], validation[:args.limit]
    # 清单只列实际参与训练和验证的样本，配置另存排除原因以及原所属子集。
    manifest(args.output, args.data, train=train, validation=validation)
    write_json(args.output / 'config.json', dict(vars(args), resolved_device=str(device), excluded=excluded))
    print(f'FIVES train={len(train)} validation={len(validation)} excluded={len(excluded)}', flush=True)
    if args.cache_vessels:
        batches = CachedVessels(train, args, device)
        # 验证没有增强，固定的批次可直接复用；标注留在 CPU 供直方图统计。
        validation_batches = list(loader(VesselImages(validation, args.size), args, device))
    else:
        batches = loader(VesselImages(train, args.size, augment=True), args, device, shuffle=True)
        validation_batches = loader(VesselImages(validation, args.size), args, device)
    # 所有解码参数（包括可选细化分支）共用分割头学习率，防止漏掉新分支。
    params = model.parameters() if args.encoder_lr is None else [
        dict(params=model.encoder.parameters(), lr=args.encoder_lr),
        dict(params=[p for name, p in model.named_parameters() if not name.startswith('encoder.')])]
    if args.recipe == 'layer-decay':
        params = layer_groups(model, args.encoder_lr or args.lr)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    base_lrs = [group['lr'] for group in optimizer.param_groups]
    # 仅根据验证集 Dice 选择模型，官方测试集留给最终评估。
    best = float('-inf')
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        if args.recipe in ('frozen', 'thaw'):
            frozen = args.recipe == 'frozen' or epoch <= 10
            encoder.requires_grad_(not frozen)
            encoder.train(not frozen)
        if args.recipe == 'cosine':
            # 前 5% 轮线性升温，再余弦下降至初始学习率的 1%。
            warm = max(1, round(args.epochs * 0.05))
            scale = epoch / warm if epoch <= warm else (
                0.505 + 0.495 * math.cos(math.pi * (epoch - warm) / (args.epochs - warm)))
            for group, lr in zip(optimizer.param_groups, base_lrs):
                group['lr'] = lr * scale
        # 在设备上按双精度累加，避免每个批次都等待 GPU 返回标量。
        total = torch.zeros((), dtype=torch.float64, device=device)
        for images, targets in batches:
            images, targets = images.to(device), targets.to(device)
            if args.recipe == 'augment':
                images, targets = augment_vessels(images, targets, generator)
            logits = model(images)
            loss = vessel_loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # 按实际批量加权，避免最后一个较小的批次在整轮平均损失中占比过大。
            total += loss.detach().double() * len(images)
        scores, panels = evaluate_vessels(model, validation_batches, device)
        record_epoch(args.output, dict(epoch=epoch, train_loss=total.item() / len(train), validation=scores,
                                       epoch_seconds=round(perf_counter() - started, 3)))
        if scores['dice'] is None:
            raise ValueError('Validation Dice is undefined because both targets and predictions are empty')
        # 固定轮次用于同预算比较，即使随后验证指标回落也能取回同一轮的模型。
        state = dict(kind='vessels', epoch=epoch, encoder_config=config, detail_head=args.detail_head,
                     size=args.size, model=model.state_dict())
        if epoch in args.save_epochs:
            checkpoint(args.output, state, f'epoch-{epoch}')
        if scores['dice'] > best:
            best = scores['dice']
            checkpoint(args.output, state)
            save_panel(args.output / 'validation.png', *panels)


def test(args, device):
    """在 FIVES 官方测试集上评估指定的分割模型，保存指标和预测示例。"""
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if state.get('kind') != 'vessels':
        raise ValueError('--checkpoint requires a segmentation checkpoint')
    # 第一阶段权重没有细化分支标记，按原模型结构加载。
    model = VesselSegmenter(Encoder(**state['encoder_config']), state.get('detail_head', False)).to(device)
    model.load_state_dict(state['model'])
    pairs = fives_pairs(args.data, 'test')[:args.limit]
    manifest(args.output, args.data, test=pairs)
    # 沿用分割训练时的输入尺寸，使测试预处理与验证阶段一致。
    batches = loader(VesselImages(pairs, state['size']), args, device)
    scores, panels = evaluate_vessels(model, batches, device)
    result = dict(images=len(pairs), image_size=state['size'], **scores)
    write_json(args.output / 'metrics.json', result)
    save_panel(args.output / 'prediction.png', *panels)
    print(json.dumps(result, allow_nan=False), flush=True)


def positive(value):
    """将命令行参数转换为正整数并返回，非法输入会触发参数错误。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def ratio(value):
    """将命令行参数转换为浮点数并返回，要求取值严格介于 0 和 1 之间。"""
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError('expected a ratio strictly between 0 and 1')
    return number


def parse_args():
    """解析预训练、分割训练或测试子命令，返回通过校验的参数对象。"""
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    # 三个子命令复用数据和设备参数，两个训练任务再共享优化和编码器参数。
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--data', type=Path, required=True)
    common.add_argument('--output', type=Path, required=True, help='New run directory')
    common.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N')
    common.add_argument('--batch-size', type=positive, default=4)
    common.add_argument('--workers', type=int, default=0)
    common.add_argument('--threads', type=positive)
    common.add_argument('--seed', type=int, default=42)
    common.add_argument('--limit', type=positive, help='Limit image groups for pretraining, images per split otherwise')
    training = argparse.ArgumentParser(add_help=False, parents=[common])
    training.add_argument('--epochs', type=positive, default=30)
    training.add_argument('--lr', type=float, default=3e-4)
    training.add_argument('--patch-size', type=positive, default=16)
    training.add_argument('--dim', type=positive, default=192)
    training.add_argument('--depth', type=positive, default=6)
    training.add_argument('--heads', type=positive, default=3)
    training.add_argument('--val-fraction', type=ratio, default=0.1)
    training.add_argument('--split-seed', type=int, default=42)
    training.add_argument('--save-epochs', type=positive, nargs='+', default=[], help='Save exact epoch snapshots')
    mae = tasks.add_parser('pretrain', parents=[training])
    mae.add_argument('--size', type=positive, default=224)
    mae.add_argument('--mask-ratio', type=ratio, default=0.75)
    mae.add_argument('--strength', type=float, default=0.0, help='Positive masks high scores, negative retains them')
    sampling = mae.add_mutually_exclusive_group()
    sampling.add_argument('--fov-min', type=ratio, help='Minimum patch coverage for preferential visibility')
    sampling.add_argument('--fov-bias', type=float, default=0., help='Visibility bias per unit FOV coverage')
    sampling.add_argument('--interior-only', action='store_true',
                          help='Reorder only fully interior non-background patches using --strength')
    mae.add_argument('--fov-weight', type=float, default=1., help='Relative loss weight of FOV pixels')
    mae.add_argument('--norm-pix-loss', action='store_true', help='Standardize each RGB patch target')
    mae.add_argument('--edge-weight', type=float, default=0.)
    segmentation = tasks.add_parser('segment', parents=[training])
    segmentation.add_argument('--label-percent', type=positive, default=100, help='Percent of training labels to use')
    segmentation.add_argument('--subset-seed', type=int, help='Resample labels within each training class only')
    segmentation.add_argument('--cache-vessels', action='store_true', help='Cache resized FIVES samples on device')
    segmentation.add_argument('--detail-head', action='store_true', help='Refine logits with full-resolution RGB')
    segmentation.add_argument('--recipe', default='base',
                              choices=['base', 'cosine', 'thaw', 'layer-decay', 'augment', 'frozen'])
    segmentation.add_argument('--size', type=positive, default=448)
    segmentation.add_argument('--encoder-size', type=positive, default=224, help='Base position grid for scratch training')
    segmentation.add_argument('--encoder', type=Path, help='Optional MAE checkpoint')
    segmentation.add_argument('--encoder-lr', type=float, help='Override encoder learning rate only')
    evaluation = tasks.add_parser('test', parents=[common])
    evaluation.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if args.task == 'segment' and args.recipe == 'layer-decay' and args.detail_head:
        parser.error('Layer decay is defined for the original head only')
    if args.task == 'pretrain':
        if not math.isfinite(args.edge_weight) or args.edge_weight < 0:
            parser.error('Invalid edge weight')
        if args.interior_only and args.strength == 0:
            parser.error('--interior-only requires nonzero --strength, omit both for random masking')
        if not 0 <= args.fov_bias <= 10 or not 1 <= args.fov_weight < float('inf'):
            parser.error('Require --fov-bias in [0,10] and finite --fov-weight >= 1')
    if args.task in ('pretrain', 'segment') and any(epoch > args.epochs for epoch in args.save_epochs):
        parser.error('--save-epochs must not exceed --epochs')
    if args.task == 'segment' and args.subset_seed is not None and args.label_percent == 100:
        parser.error('--subset-seed requires a reduced --label-percent')
    if args.task == 'segment' and args.encoder_lr is not None and not 0 < args.encoder_lr < float('inf'):
        parser.error('--encoder-lr must be finite and positive')
    if args.task == 'segment' and (args.label_percent > 100 or (args.limit and args.label_percent != 100)):
        parser.error('Use --label-percent 1..100 separately from --limit')
    if not args.data.is_dir():
        parser.error(f'Dataset directory does not exist: {args.data}')
    if args.workers < 0:
        parser.error('--workers must be non-negative')
    if hasattr(args, 'lr') and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be finite and positive')
    if hasattr(args, 'strength') and not -10 <= args.strength <= 10:
        parser.error('--strength must be between -10 and 10')
    return args


def main():
    """设置设备和随机种子，记录运行配置并执行选定的实验任务。"""
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this PyTorch environment. Select --device cpu or use a GPU build.')
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # 要求使用新目录，避免覆盖已有实验的权重或混写训练日志。
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', dict(vars(args), resolved_device=str(device)))
    {'pretrain': pretrain, 'segment': segment, 'test': test}[args.task](args, device)


if __name__ == '__main__':
    main()
