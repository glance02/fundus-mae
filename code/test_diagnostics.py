"""第二阶段的参数、前向计算和指标检查，不运行训练或读取真实样本。"""

import argparse
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from analyze_masks import sample_rows
from models import Encoder, MaskedAutoencoder, VesselSegmenter, interior_blocks
from train import parse_args, validate_mae


class DiagnosticTests(unittest.TestCase):
    """用合成张量核对新实验开关及其默认行为。"""

    def test_options(self):
        """检查固定轮快照、独立抽样种子和互斥的掩码开关。"""
        base = ['--data', '.', '--output', 'unused']
        with patch('sys.argv', ['train.py', 'segment', *base, '--epochs', '243', '--save-epochs', '100', '243',
                                '--subset-seed', '7', '--label-percent', '10', '--detail-head']):
            args = parse_args()
            self.assertEqual((args.subset_seed, args.split_seed, args.save_epochs), (7, 42, [100, 243]))
            self.assertTrue(args.detail_head)
        with patch('sys.argv', ['train.py', 'segment', *base]):
            args = parse_args()
            self.assertEqual((args.detail_head, args.subset_seed, args.save_epochs), (False, None, []))
        with patch('sys.argv', ['train.py', 'pretrain', *base, '--interior-only', '--strength', '2']):
            self.assertTrue(parse_args().interior_only)
        for invalid in (['pretrain', '--interior-only'],
                        ['pretrain', '--interior-only', '--strength', '2', '--fov-bias', '0.5'],
                        ['segment', '--subset-seed', '7'], ['segment', '--save-epochs', '31']):
            with patch('sys.argv', ['train.py', *invalid, *base]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args()

    def test_vessel_diagnostic(self):
        """检查血管遮挡率的分母、空标注和标注不参与采样的约定。"""
        args = argparse.Namespace(patch_size=4, fov_min=0.5, repeats=10, strength=2, fov_bias=0.5, mask_ratio=0.75)
        image = torch.rand(3, 16, 16)
        fov = torch.ones(1, 16, 16, dtype=torch.bool)
        # 各块的血管占比相同，任何选法都应遮挡全图血管的 75%。
        full, _, _ = sample_rows(image, fov, args, torch.Generator().manual_seed(7), vessels=torch.full((16,), 0.25))
        empty, _, _ = sample_rows(image, fov, args, torch.Generator().manual_seed(7), vessels=torch.zeros(16))
        for a, b in zip(full, empty):
            self.assertEqual(a.pop('masked_vessel_fraction'), 0.75)
            self.assertIsNone(b.pop('masked_vessel_fraction'))
            self.assertEqual(a, b)

    @torch.inference_mode()
    def test_forward(self):
        """用同一编码器检查内部重排的前向计算和细化分支的零初始修正。"""
        images = torch.rand(2, 3, 32, 32)
        fov = torch.ones_like(images[:, :1], dtype=torch.bool)
        fov[:, :, :4] = False
        encoder = Encoder(32, 8, 12, 1, 3).eval()
        mae = MaskedAutoencoder(encoder, 32, decoder_dim=16, decoder_depth=1).eval()
        output, mask = mae(images, 0.75, 2, interior=interior_blocks(images, fov, 8))
        self.assertEqual(output.shape, (2, 16, 192))
        self.assertEqual(mask.sum(1).tolist(), [12, 12])
        base = VesselSegmenter(encoder).eval()
        refined = VesselSegmenter(encoder, True).eval()
        refined.head.load_state_dict(base.head.state_dict())
        torch.testing.assert_close(base(images), refined(images), rtol=0, atol=0)
        # 人为加常数检验细化输出确实接入，旧模型仍能严格加载原权重。
        refined.detail[-1].bias.fill_(0.25)
        torch.testing.assert_close(refined(images), base(images) + 0.25)
        VesselSegmenter(encoder).load_state_dict(base.state_dict())

    def test_error_share(self):
        """检查跨边界的视野误差占比，忽略可见区域并兼容全零误差。"""
        images = torch.zeros(1, 3, 4, 4)
        fov = torch.ones_like(images[:, :1], dtype=torch.bool)
        fov[:, :, :, :2] = False
        fov[:, :, 0, 0] = True
        batches = DataLoader(TensorDataset(images, fov))
        # 只遮挡左上块，其中一个像素的误差为 4，其余三个为 1。
        prediction = torch.ones(1, 4, 12)
        prediction[:, 0, ::4] = 2
        prediction[:, 1:] = 99
        model = Mock(return_value=(prediction, torch.tensor([[True, False, False, False]])))
        args = argparse.Namespace(split_seed=42, patch_size=2, size=4, norm_pix_loss=False, mask_ratio=0.25)
        loss, fov_mse, share, _ = validate_mae(model, batches, args, 'cpu')
        self.assertEqual((loss, fov_mse), (1.75, 4.))
        self.assertAlmostEqual(share, 4 / 7)
        prediction.zero_()
        self.assertIsNone(validate_mae(model, batches, args, 'cpu')[2])


if __name__ == '__main__':
    unittest.main()
