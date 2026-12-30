"""用合成图像检查视野提取、固定遮挡数量和结构引导方向。"""

import unittest

import torch

from data import field_of_view
from models import fov_coverage, rank_mask, sample_mask


class MaskTests(unittest.TestCase):
    """覆盖不同视野大小、同噪声对照及基线兼容性。"""

    def test_fov(self):
        """检查视野内暗孔、孤立亮点、全黑和全亮图像。"""
        image = torch.zeros(3, 16, 16)
        self.assertFalse(field_of_view(image).any())
        image[:, 4:12, 4:12] = 1
        image[:, 7, 7] = 0
        image[:, 0, 0] = 1
        fov = field_of_view(image)
        self.assertEqual(fov.sum().item(), 64)
        self.assertTrue((fov_coverage(fov[None], 8) == 0.25).all())
        self.assertTrue(field_of_view(torch.ones_like(image)).all())

    def test_visible_budget(self):
        """在同一批中验证可选块充足、不足和全空时的可见数量及索引。"""
        noise = torch.rand(4, 196, generator=torch.Generator().manual_seed(42))
        valid = torch.arange(196) < torch.tensor([0, 12, 49, 170])[:, None]
        for strength in (0, 2, -2):
            visible, mask = rank_mask(noise, 0.75, 1 - noise, strength, valid)
            self.assertEqual(valid.gather(1, visible).sum(1).tolist(), [0, 12, 49, 49])
            self.assertTrue((mask.sum(1) == 147).all())
            self.assertFalse(mask.gather(1, visible).any())

    def test_direction(self):
        """固定噪声后检查正强度遮挡高分块，负强度保留高分块。"""
        scores = torch.arange(4)[None, :].float()
        for strength, expected in [(2, [0, 1]), (-2, [3, 2])]:
            visible, _ = rank_mask(torch.full_like(scores, 0.5), 0.5, scores, strength)
            self.assertEqual(visible[0].tolist(), expected)

    def test_baseline(self):
        """关闭视野约束时，基线应复现原先的随机采样顺序。"""
        images = torch.zeros(2, 3, 224, 224)
        random = torch.rand(2, 196, generator=torch.Generator().manual_seed(7))
        expected = (-(-random.clamp_min(1e-7).log()).log()).argsort(1)[:, :49]
        visible, _ = sample_mask(images, 16, 0.75, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(expected, visible))


if __name__ == '__main__':
    unittest.main()
