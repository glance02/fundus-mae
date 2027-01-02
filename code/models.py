"""实现眼底图像掩码自编码器和复用其编码器的血管分割模型。"""

import torch
from torch import nn
from torch.nn import functional as F


def patchify(images, size):
    """按从左到右、从上到下的顺序分块，返回形状为（批量，块数，每块元素数）的张量。"""
    batch, channels, height, width = images.shape
    # 先拆出块内的行列，再把块所在的行列移到通道维之前，便于按空间顺序展平。
    return (images.reshape(batch, channels, height // size, size, width // size, size)
            .permute(0, 2, 4, 1, 3, 5).reshape(batch, -1, channels * size * size))


def unpatchify(patches, size, height, width):
    """将展平的图像块按原顺序拼回，返回指定高度和宽度的图像批次。"""
    batch, _, values = patches.shape
    channels = values // (size * size)
    return (patches.reshape(batch, height // size, width // size, channels, size, size)
            .permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width))


def gather_tokens(tokens, indices):
    """按每张图各自的索引提取图像块特征，返回按索引顺序排列的特征序列。"""
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


def green_edges(images):
    """返回排除近黑边界后的绿色通道梯度幅值图。"""
    # 用绿色通道的水平和垂直差分估计局部对比度，突出血管等结构的边缘。
    green = images[:, 1:2]
    dx = F.pad((green[..., 2:] - green[..., :-2]).abs(), (1, 1, 0, 0))
    dy = F.pad((green[:, :, 2:] - green[:, :, :-2]).abs(), (0, 0, 1, 1))
    # 排除 5×5 邻域内含近黑像素的位置，避免把眼底与黑色填充区的交界误判为重要结构。
    dark = (images.amax(dim=1, keepdim=True) < 0.06).float()
    interior = 1 - F.max_pool2d(dark, 5, stride=1, padding=2)
    return (dx + dy) * interior


def structure_scores(images, patch_size):
    """根据绿色通道的局部变化计算结构分数，返回每张图归一化后的各块得分。"""
    scores = F.avg_pool2d(green_edges(images), patch_size).flatten(1)
    # 逐图缩放到 [0, 1]，所有块同分时用分母下限避免除零。
    scores = scores - scores.amin(dim=1, keepdim=True)
    return scores / scores.amax(dim=1, keepdim=True).clamp_min(1e-6)


def fov_coverage(fov, patch_size):
    """按分块顺序返回每块落在估计眼底视野内的像素比例。"""
    return F.avg_pool2d(fov.float(), patch_size).flatten(1)


def interior_blocks(images, fov, patch_size):
    """返回逐图可重排块的布尔标记，仅纳入完全位于视野内且不属于近黑背景的块。"""
    # 填孔后大面积暗区也可能位于视野内，单独排除这类块以固定近黑背景的可见位置。
    dark = images.amax(dim=1, keepdim=True) < 0.06
    return (fov_coverage(fov, patch_size) == 1) & (fov_coverage(dark, patch_size) < 0.9)


def rank_mask(uniform, ratio, scores=None, strength=0.0, eligible=None, visibility_bias=None, *, interior=None):
    """按给定随机数和分数排序，依次返回可见块索引及遮挡位置为真的掩码。"""
    count = uniform.shape[1]
    visible_count = int(count * (1 - ratio))
    if not 0 < visible_count < count:
        raise ValueError('Mask ratio must leave at least one visible and one masked patch')
    if interior is not None:
        if eligible is not None or visibility_bias is not None:
            raise ValueError('Interior reordering cannot be combined with a hard or soft FOV constraint')
        if interior.shape != uniform.shape or interior.dtype != torch.bool:
            raise ValueError('Expected a boolean interior mask matching the sampling noise')
    # 正强度让高分块更容易被遮挡，负强度让高分块更容易被编码器看到。
    priority = -(-uniform.clamp_min(1e-7).log()).log()
    if strength and interior is None:
        priority = priority + strength * scores
    if visibility_bias is not None:
        # 取排序最小的块，因此减去覆盖率偏置即可提高可见概率，仍允许背景入选。
        priority = priority - visibility_bias
    order = priority.argsort(dim=1)
    if eligible is not None:
        # 稳定排序将有效块整体前移，保留各组内部随机顺序。有效块不足时自动从其余块补齐。
        outside = (~eligible).gather(1, order)
        order = order.gather(1, outside.long().argsort(dim=1, stable=True))
    visible = order[:, :visible_count]
    if interior is not None and strength:
        # 先保留随机基线的可见序列，仅用内部候选的引导排序填回其原有名额。
        # 各图名额数可不同，按序号取前 k 项，边界与背景的可见索引始终不动。
        slots = interior.gather(1, visible)
        guided = (priority + strength * scores).masked_fill(~interior, torch.inf).argsort(dim=1)
        # 首个内部名额前会出现 -1，钳到 0 以便批量 gather。这些位置由 where 保留原值。
        indices = (slots.cumsum(1) - 1).clamp_min(0)
        visible = torch.where(slots, guided.gather(1, indices), visible)
    mask = torch.ones_like(order, dtype=torch.bool).scatter_(1, visible, False)
    return visible, mask


def sample_mask(images, patch_size, ratio, strength=0.0, generator=None, eligible=None, visibility_bias=None, *,
                interior=None):
    """根据可选的有效块限制和结构引导强度采样，依次返回可见索引和遮挡掩码。"""
    count = (images.shape[-2] // patch_size) * (images.shape[-1] // patch_size)
    uniform = torch.rand((images.shape[0], count), device=images.device, generator=generator)
    scores = structure_scores(images, patch_size) if strength else None
    return rank_mask(uniform, ratio, scores, strength, eligible, visibility_bias, interior=interior)


def transformer(dim, depth, heads):
    """构建并返回由多层 Transformer 编码层和末尾归一化层组成的网络。"""
    # 分别创建每一层，使各层参数独立初始化。
    return nn.Sequential(*(nn.TransformerEncoderLayer(
        dim, heads, dim_feedforward=4 * dim, dropout=0.0, activation='gelu',
        batch_first=True, norm_first=True,
    ) for _ in range(depth)), nn.LayerNorm(dim))


class Encoder(nn.Module):
    """供 MAE 预训练和血管分割共用的图像编码器。"""
    def __init__(self, image_size, patch_size, dim, depth, heads):
        """初始化图像块投影层、可学习的二维位置编码和 Transformer。"""
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, dim, patch_size, stride=patch_size)
        grid = image_size // patch_size
        self.position = nn.Parameter(torch.empty(1, dim, grid, grid))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = transformer(dim, depth, heads)

    def forward(self, images, visible=None):
        """返回图像块特征序列，指定可见块索引时只编码这些块。"""
        spatial = self.patch_embed(images)
        position = self.position
        # 分割时输入分辨率可能高于预训练分辨率，插值后的位置编码需匹配当前网格。
        if position.shape[-2:] != spatial.shape[-2:]:
            position = F.interpolate(position, spatial.shape[-2:], mode='bicubic', align_corners=False)
        # 先加入原图位置信息，再抽取可见块，保留每个块在原图中的位置。
        tokens = (spatial + position).flatten(2).transpose(1, 2)
        if visible is not None:
            tokens = gather_tokens(tokens, visible)
        return self.blocks(tokens)


class MaskedAutoencoder(nn.Module):
    """用可见块的特征重建眼底彩照的掩码自编码器。"""
    def __init__(self, encoder, image_size, decoder_dim=128, decoder_depth=2, edges=False):
        """连接编码器与解码器，初始化掩码向量、解码位置编码和像素预测层。"""
        super().__init__()
        self.encoder = encoder
        self.patch_size = encoder.patch_size
        grid = image_size // self.patch_size
        self.project = nn.Linear(encoder.position.shape[1], decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.position = nn.Parameter(torch.empty(1, grid * grid, decoder_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.decoder = transformer(decoder_dim, decoder_depth, 4)
        self.pixels = nn.Linear(decoder_dim, 3 * self.patch_size ** 2)
        self.edges = None
        if edges:
            # 不改变随机掩码序列；初始预测为零，避免随机输出主导低幅值梯度目标。
            with torch.random.fork_rng(devices=[]):
                self.edges = nn.Linear(decoder_dim, self.patch_size ** 2)
            nn.init.zeros_(self.edges.weight)
            nn.init.zeros_(self.edges.bias)

    def forward(self, images, mask_ratio, strength=0.0, generator=None, eligible=None, visibility_bias=None, *,
                interior=None, return_edges=False):
        """依次返回像素预测、遮挡掩码，训练辅助任务时另返回梯度预测。"""
        visible, mask = sample_mask(images, self.patch_size, mask_ratio, strength, generator, eligible,
                                    visibility_bias, interior=interior)
        encoded = self.project(self.encoder(images, visible))
        indices = visible.unsqueeze(-1).expand_as(encoded)
        # 先用掩码向量占满网格，再把可见块特征写回原位置，恢复解码所需的空间顺序。
        tokens = self.mask_token.expand(images.shape[0], mask.shape[1], -1)
        tokens = tokens.scatter(1, indices, encoded)
        decoded = self.decoder(tokens + self.position)
        if return_edges:
            return self.pixels(decoded), mask, self.edges(decoded)
        return self.pixels(decoded), mask


def reconstruction_target(images, patch_size, normalize=False):
    """返回原始或逐块标准化的重建目标，形状为批量、块数、块内元素数。"""
    target = patchify(images, patch_size)
    if not normalize:
        return target
    # 每块的三个通道共同计算统计量，常量背景块标准化后为零。
    variance, mean = torch.var_mean(target, dim=-1, keepdim=True, unbiased=False)
    return (target - mean) / (variance + 1e-6).sqrt()


def reconstruction_loss(prediction, images, mask, patch_size, *, fov=None, fov_weight=1.0, normalize=False):
    """返回遮挡区域的均方误差，可按像素提高视野内目标的权重。"""
    errors = (prediction - reconstruction_target(images, patch_size, normalize)).square()
    if fov_weight == 1:
        return errors.mean(dim=-1)[mask].mean()
    # patchify 按通道排列。对边界块逐像素加权，按实际权重和归一化，全背景也有有效分母。
    weights = (1 + (fov_weight - 1) * patchify(fov, patch_size).float()) * mask.unsqueeze(-1)
    pixel_errors = errors.reshape(*mask.shape, 3, -1).mean(dim=2)
    return (pixel_errors * weights).sum() / weights.sum()


class VesselSegmenter(nn.Module):
    """将编码器的图像块特征转换为逐像素血管预测。"""
    def __init__(self, encoder, detail_head=False):
        """构建分割头，可选用原分辨率的局部卷积修正血管边缘。"""
        super().__init__()
        self.encoder = encoder
        dim = encoder.position.shape[1]
        patch = encoder.patch_size
        # PixelShuffle 将每块的预测通道重排为像素，最后用卷积细化块边界处的预测。
        self.head = nn.Sequential(
            nn.Conv2d(dim, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, patch ** 2, 1),
            nn.PixelShuffle(patch), nn.Conv2d(1, 1, 3, padding=1),
        )
        self.detail = None
        if detail_head:
            # 只在解码端加入局部 RGB 信息。末层初始输出为零，起点与原分割头一致。
            self.detail = nn.Sequential(
                nn.Conv2d(4, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
                nn.Conv2d(16, 16, 3, dilation=2, padding=2), nn.GroupNorm(4, 16), nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1),
            )
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def forward(self, images):
        """返回与输入图像等高等宽的单通道血管预测值，尚未应用 sigmoid。"""
        height, width = images.shape[-2:]
        patch = self.encoder.patch_size
        # 将一维特征序列还原为二维网格，使卷积能利用相邻块的信息。
        features = self.encoder(images).transpose(1, 2).reshape(images.shape[0], -1, height // patch, width // patch)
        logits = self.head(features)
        if self.detail is not None:
            logits = logits + self.detail(torch.cat((images, logits), dim=1))
        return logits


def vessel_loss(logits, targets):
    """返回逐像素二元交叉熵与软 Dice 损失之和。"""
    probability = logits.sigmoid()
    dims = (1, 2, 3)
    overlap = (probability * targets).sum(dim=dims)
    # 逐图计算重叠程度，分子和分母同时加 1，避免空标注和空预测导致除零。
    soft_dice = (2 * overlap + 1) / (probability.sum(dim=dims) + targets.sum(dim=dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, targets) + 1 - soft_dice.mean()
