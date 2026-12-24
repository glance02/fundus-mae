"""Masked autoencoder and its downstream vessel segmentation encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def patchify(images, size):
    batch, channels, height, width = images.shape
    return (images.reshape(batch, channels, height // size, size, width // size, size)
            .permute(0, 2, 4, 1, 3, 5).reshape(batch, -1, channels * size * size))


def unpatchify(patches, size, height, width):
    batch, _, values = patches.shape
    channels = values // (size * size)
    return (patches.reshape(batch, height // size, width // size, channels, size, size)
            .permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width))


def gather_tokens(tokens, indices):
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


def structure_scores(images, patch_size):
    green = images[:, 1:2]
    dx = F.pad((green[..., 2:] - green[..., :-2]).abs(), (1, 1, 0, 0))
    dy = F.pad((green[:, :, 2:] - green[:, :, :-2]).abs(), (0, 0, 1, 1))
    # Ignore gradient responses near the transition from the fundus to black padding.
    dark = (images.amax(dim=1, keepdim=True) < 0.06).float()
    interior = 1 - F.max_pool2d(dark, 5, stride=1, padding=2)
    scores = F.avg_pool2d((dx + dy) * interior, patch_size).flatten(1)
    scores = scores - scores.amin(dim=1, keepdim=True)
    return scores / scores.amax(dim=1, keepdim=True).clamp_min(1e-6)


def sample_mask(images, patch_size, ratio, strength=0.0, generator=None):
    count = (images.shape[-2] // patch_size) * (images.shape[-1] // patch_size)
    visible_count = int(count * (1 - ratio))
    if not 0 < visible_count < count:
        raise ValueError('Mask ratio must leave at least one visible and one masked patch')
    uniform = torch.rand((images.shape[0], count), device=images.device, generator=generator)
    # Gumbel ranking samples without replacement, with weights exp(strength * score).
    priority = -(-uniform.clamp_min(1e-7).log()).log()
    if strength:
        priority = priority + strength * structure_scores(images, patch_size)
    order = priority.argsort(dim=1)
    visible = order[:, :visible_count]
    mask = torch.ones_like(order, dtype=torch.bool).scatter_(1, visible, False)
    return visible, mask


def transformer(dim, depth, heads):
    # Construct layers separately so each layer gets an independent initialization.
    return nn.Sequential(*(nn.TransformerEncoderLayer(
        dim, heads, dim_feedforward=4 * dim, dropout=0.0, activation='gelu',
        batch_first=True, norm_first=True,
    ) for _ in range(depth)), nn.LayerNorm(dim))


class Encoder(nn.Module):
    def __init__(self, image_size, patch_size, dim, depth, heads):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, dim, patch_size, stride=patch_size)
        grid = image_size // patch_size
        self.position = nn.Parameter(torch.empty(1, dim, grid, grid))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = transformer(dim, depth, heads)

    def forward(self, images, visible=None):
        spatial = self.patch_embed(images)
        position = self.position
        if position.shape[-2:] != spatial.shape[-2:]:
            position = F.interpolate(position, spatial.shape[-2:], mode='bicubic', align_corners=False)
        tokens = (spatial + position).flatten(2).transpose(1, 2)
        if visible is not None:
            tokens = gather_tokens(tokens, visible)
        return self.blocks(tokens)


class MaskedAutoencoder(nn.Module):
    def __init__(self, encoder, image_size, decoder_dim=128, decoder_depth=2):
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

    def forward(self, images, mask_ratio, strength=0.0, generator=None):
        visible, mask = sample_mask(images, self.patch_size, mask_ratio, strength, generator)
        encoded = self.project(self.encoder(images, visible))
        indices = visible.unsqueeze(-1).expand_as(encoded)
        tokens = self.mask_token.expand(images.shape[0], mask.shape[1], -1)
        tokens = tokens.scatter(1, indices, encoded)
        return self.pixels(self.decoder(tokens + self.position)), mask


def reconstruction_loss(prediction, images, mask, patch_size):
    target = patchify(images, patch_size)
    return (prediction - target).square().mean(dim=-1)[mask].mean()


class VesselSegmenter(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        dim = encoder.position.shape[1]
        patch = encoder.patch_size
        # Predict pixels within each patch, then learn a refinement across patch boundaries.
        self.head = nn.Sequential(
            nn.Conv2d(dim, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, patch ** 2, 1),
            nn.PixelShuffle(patch), nn.Conv2d(1, 1, 3, padding=1),
        )

    def forward(self, images):
        height, width = images.shape[-2:]
        patch = self.encoder.patch_size
        features = self.encoder(images).transpose(1, 2).reshape(images.shape[0], -1, height // patch, width // patch)
        return self.head(features)


def vessel_loss(logits, targets):
    probability = logits.sigmoid()
    dims = (1, 2, 3)
    overlap = (probability * targets).sum(dim=dims)
    soft_dice = (2 * overlap + 1) / (probability.sum(dim=dims) + targets.sum(dim=dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, targets) + 1 - soft_dice.mean()
