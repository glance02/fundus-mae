"""Train MAE and FIVES baselines, or evaluate a trained segmenter."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from data import FundusImages, VesselImages, fives_pairs, fives_split, pretrain_split
from models import Encoder, MaskedAutoencoder, VesselSegmenter, patchify, reconstruction_loss, unpatchify, vessel_loss


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def record_epoch(output, row):
    print(json.dumps(row, allow_nan=False), flush=True)
    with (output / 'history.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(row, allow_nan=False) + '\n')


def checkpoint(output, state):
    temporary = output / 'best.tmp'
    torch.save(state, temporary)
    temporary.replace(output / 'best.pt')


def manifest(output, root, **splits):
    def relative(path):
        return path.relative_to(root).as_posix()

    write_json(output / 'splits.json', {
        name: [[relative(p) for p in row] if isinstance(row, tuple) else relative(row) for row in rows]
        for name, rows in splits.items()
    })


def loader(dataset, args, device, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(args.seed))


def save_panel(path, *images):
    rgb = [img.detach().clamp(0, 1).mul(255).byte().cpu().numpy().transpose(1, 2, 0) for img in images]
    rgb = [np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img for img in rgb]
    Image.fromarray(np.concatenate(rgb, axis=1)).save(path)


def encoder_config(args, image_size):
    if image_size % args.patch_size or args.dim % args.heads:
        raise ValueError('Image size must be divisible by patch size, and dim by heads')
    return dict(image_size=image_size, patch_size=args.patch_size, dim=args.dim,
                depth=args.depth, heads=args.heads)


def pretrain(args, device):
    config = encoder_config(args, args.size)
    train, validation = pretrain_split(args.data, args.val_fraction, args.split_seed, args.limit)
    manifest(args.output, args.data, train=train, validation=validation)
    batches = loader(FundusImages(train, args.size), args, device, shuffle=True)
    validation_batches = loader(FundusImages(validation, args.size), args, device)
    model = MaskedAutoencoder(Encoder(**config), args.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images in batches:
            images = images.to(device)
            prediction, mask = model(images, args.mask_ratio, args.strength)
            loss = reconstruction_loss(prediction, images, mask, args.patch_size)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        validation_loss, panels = validate_mae(model, validation_batches, args, device)
        record_epoch(args.output, dict(epoch=epoch, train_loss=total / len(train), val_loss=validation_loss))
        if validation_loss < best:
            best = validation_loss
            checkpoint(args.output, dict(kind='mae', epoch=epoch, encoder_config=config,
                                         encoder=model.encoder.state_dict(), model=model.state_dict()))
            save_panel(args.output / 'reconstruction.png', *panels)


@torch.inference_mode()
def validate_mae(model, batches, args, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(args.split_seed)
    total = 0.0
    panels = None
    for images in batches:
        images = images.to(device)
        # Both variants reconstruct the same fixed random masks on validation images.
        prediction, mask = model(images, args.mask_ratio, generator=generator)
        total += reconstruction_loss(prediction, images, mask, args.patch_size).item() * len(images)
        if panels is None:
            original = patchify(images[:1], args.patch_size)
            masked = mask[:1].unsqueeze(-1)
            masked_image = unpatchify(original.masked_fill(masked, 0), args.patch_size, args.size, args.size)
            merged = unpatchify(torch.where(masked, prediction[:1], original), args.patch_size, args.size, args.size)
            panels = images[0].cpu(), masked_image[0].cpu(), merged[0].cpu()
    return total / len(batches.dataset), panels


class VesselMetrics:
    """Global Dice at 0.5 and streaming pixel ROC-AUC with 4096 score bins."""

    bins = 4096

    def __init__(self):
        self.positive = np.zeros(self.bins, dtype=np.int64)
        self.negative = np.zeros(self.bins, dtype=np.int64)

    def update(self, probability, targets):
        scores = (probability.detach().cpu().numpy().ravel() * self.bins).astype(np.int64)
        scores = np.minimum(scores, self.bins - 1)
        labels = targets.cpu().numpy().ravel().astype(bool)
        self.positive += np.bincount(scores[labels], minlength=self.bins)
        self.negative += np.bincount(scores[~labels], minlength=self.bins)

    def compute(self):
        positives, negatives = self.positive.sum(), self.negative.sum()
        true_positive = self.positive[self.bins // 2:].sum()
        predicted_positive = true_positive + self.negative[self.bins // 2:].sum()
        denominator = positives + predicted_positive
        dice = float(2 * true_positive / denominator) if denominator else None
        if not positives or not negatives:
            return dict(dice=dice, roc_auc_binned=None)
        below = np.cumsum(self.negative) - self.negative
        auc = np.dot(self.positive / positives, (below + self.negative / 2) / negatives)
        return dict(dice=dice, roc_auc_binned=float(auc))


@torch.inference_mode()
def evaluate_vessels(model, batches, device):
    model.eval()
    metrics = VesselMetrics()
    panels = None
    total = 0.0
    for images, targets in batches:
        logits = model(images.to(device))
        probability = logits.sigmoid()
        total += vessel_loss(logits, targets.to(device)).item() * len(images)
        metrics.update(probability, targets)
        if panels is None:
            panels = images[0], targets[0], probability[0].cpu(), (probability[0] >= 0.5).float().cpu()
    return dict(loss=total / len(batches.dataset), **metrics.compute()), panels


def segment(args, device):
    pretrained = torch.load(args.encoder, map_location='cpu', weights_only=True) if args.encoder else None
    if pretrained is not None and pretrained.get('kind') != 'mae':
        raise ValueError('--encoder requires a pretraining checkpoint')
    config = pretrained['encoder_config'] if pretrained else encoder_config(args, args.encoder_size)
    if args.size % config['patch_size']:
        raise ValueError('Segmentation image size must be divisible by the encoder patch size')
    encoder = Encoder(**config)
    if pretrained:
        encoder.load_state_dict(pretrained['encoder'])
    model = VesselSegmenter(encoder).to(device)
    train, validation = fives_split(args.data, args.val_fraction, args.split_seed)
    train, validation = train[:args.limit], validation[:args.limit]
    manifest(args.output, args.data, train=train, validation=validation)
    batches = loader(VesselImages(train, args.size, augment=True), args, device, shuffle=True)
    validation_batches = loader(VesselImages(validation, args.size), args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    best = float('-inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in batches:
            logits = model(images.to(device))
            loss = vessel_loss(logits, targets.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        scores, panels = evaluate_vessels(model, validation_batches, device)
        record_epoch(args.output, dict(epoch=epoch, train_loss=total / len(train), validation=scores))
        if scores['dice'] is None:
            raise ValueError('Validation Dice is undefined because both targets and predictions are empty')
        if scores['dice'] > best:
            best = scores['dice']
            checkpoint(args.output, dict(kind='vessels', epoch=epoch, encoder_config=config,
                                         size=args.size, model=model.state_dict()))
            save_panel(args.output / 'validation.png', *panels)


def test(args, device):
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if state.get('kind') != 'vessels':
        raise ValueError('--checkpoint requires a segmentation checkpoint')
    model = VesselSegmenter(Encoder(**state['encoder_config'])).to(device)
    model.load_state_dict(state['model'])
    pairs = fives_pairs(args.data, 'test')[:args.limit]
    manifest(args.output, args.data, test=pairs)
    batches = loader(VesselImages(pairs, state['size']), args, device)
    scores, panels = evaluate_vessels(model, batches, device)
    result = dict(images=len(pairs), image_size=state['size'], **scores)
    write_json(args.output / 'metrics.json', result)
    save_panel(args.output / 'prediction.png', *panels)
    print(json.dumps(result, allow_nan=False), flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def ratio(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError('expected a ratio strictly between 0 and 1')
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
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
    mae = tasks.add_parser('pretrain', parents=[training])
    mae.add_argument('--size', type=positive, default=224)
    mae.add_argument('--mask-ratio', type=ratio, default=0.75)
    mae.add_argument('--strength', type=float, default=0.0, help='0 for random masking, positive for structure guidance')
    segmentation = tasks.add_parser('segment', parents=[training])
    segmentation.add_argument('--size', type=positive, default=448)
    segmentation.add_argument('--encoder-size', type=positive, default=224, help='Base position grid for scratch training')
    segmentation.add_argument('--encoder', type=Path, help='Optional MAE checkpoint')
    evaluation = tasks.add_parser('test', parents=[common])
    evaluation.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f'Dataset directory does not exist: {args.data}')
    if args.workers < 0:
        parser.error('--workers must be non-negative')
    if hasattr(args, 'lr') and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be finite and positive')
    if hasattr(args, 'strength') and not 0 <= args.strength <= 10:
        parser.error('--strength must be between 0 and 10')
    return args


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this PyTorch environment. Select --device cpu or use a GPU build.')
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', dict(vars(args), resolved_device=str(device)))
    {'pretrain': pretrain, 'segment': segment, 'test': test}[args.task](args, device)


if __name__ == '__main__':
    main()
