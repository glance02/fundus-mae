"""用合成图像检查视野提取、固定遮挡数量和结构引导方向。"""

import unittest

import torch

from data import field_of_view
from models import (fov_coverage, interior_blocks, rank_mask, reconstruction_loss, reconstruction_target,
                    sample_mask, structure_scores)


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

    def test_soft_bias(self):
        """验证偏置方向、背景仍可入选、可见预算和零偏置兼容性。"""
        noise = torch.tensor([[0.01, 0.40, 0.45, 0.50]])
        coverage = torch.tensor([[0., 0., 0.5, 1.]])
        base, _ = rank_mask(noise, 0.5)
        zero, _ = rank_mask(noise, 0.5, visibility_bias=0 * coverage)
        self.assertTrue(torch.equal(base, zero))
        visible, mask = rank_mask(noise, 0.5, visibility_bias=0.5 * coverage)
        self.assertEqual(visible.tolist(), [[0, 3]])
        self.assertEqual(mask.sum().item(), 2)

    def test_interior_blocks(self):
        """检查视野边界块、填孔后的近黑块和恰好达到背景阈值的块。"""
        images = torch.zeros(1, 3, 10, 40)
        images[:, :, :, :20] = 1
        images[:, :, 0, 20:] = 1
        images[:, :, 1, 30] = 1
        fov = torch.ones_like(images[:, :1], dtype=torch.bool)
        # 四块分别为正常、仅缺一个视野像素、90% 近黑、89% 近黑。
        fov[:, :, 0, 10] = False
        self.assertEqual(interior_blocks(images, fov, 10).tolist(), [[True, False, False, True]])

    def test_interior_slots(self):
        """检查逐图名额为零、全部可见、部分可见时的遮挡数量和引导方向。"""
        noise = torch.linspace(0.35, 0.65, 8).repeat(4, 1)
        scores = torch.tensor([0., 0.5, 0., 0.5, 1., 0., 0., 1.])
        inside = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 1, 0, 1, 0],
                               [0, 1, 0, 1, 0, 0, 0, 0],
                               [0, 1, 0, 1, 1, 1, 1, 1]], dtype=torch.bool)
        base, base_mask = rank_mask(noise, 0.5)
        for strength, selected in [(0, [0, 1, 2, 3]), (2, [0, 5, 2, 6]), (-2, [0, 4, 2, 7])]:
            visible, mask = rank_mask(noise, 0.5, scores, strength, interior=inside)
            self.assertTrue(torch.equal(visible[:3], base[:3]))
            self.assertTrue(torch.equal(mask[~inside], base_mask[~inside]))
            self.assertEqual(visible[3].tolist(), selected)
            self.assertTrue((mask.sum(1) == 4).all())
            self.assertFalse(mask.gather(1, visible).any())

    def test_interior_sampling(self):
        """逐图核对随机基线的可见顺序、背景位置、视野内遮挡面积与结构重排结果。"""
        images = torch.rand(4, 3, 224, 224, generator=torch.Generator().manual_seed(12))
        images[:, :, :, :16] = 0
        fov = torch.ones_like(images[:, :1], dtype=torch.bool)
        fov[:, :, :33] = False
        inside = interior_blocks(images, fov, 16)
        coverage = fov_coverage(fov, 16)
        scores = structure_scores(images, 16)
        base, mask = sample_mask(images, 16, 0.75, generator=torch.Generator().manual_seed(7))
        zero, _ = sample_mask(images, 16, 0.75, generator=torch.Generator().manual_seed(7), interior=inside)
        self.assertTrue(torch.equal(base, zero))
        visible, guided = sample_mask(images, 16, 0.75, 2, torch.Generator().manual_seed(7), interior=inside)
        self.assertTrue(torch.equal(mask[~inside], guided[~inside]))
        self.assertTrue(torch.equal((coverage * mask).sum(1), (coverage * guided).sum(1)))
        self.assertTrue((scores.gather(1, visible).sum(1) <= scores.gather(1, base).sum(1)).all())

    def test_interior_exclusive(self):
        """禁止将内部重排与硬约束、软偏置一起使用或混用不同形状的候选标记。"""
        noise = torch.rand(2, 4)
        inside = noise > 0.5
        for arguments in (dict(eligible=inside), dict(visibility_bias=noise)):
            with self.assertRaises(ValueError):
                rank_mask(noise, 0.5, interior=inside, **arguments)
        with self.assertRaises(ValueError):
            rank_mask(noise, 0.5, interior=inside[0])

    def test_pixel_weights(self):
        """验证跨边界像素、零视野、可见块梯度和权重归一化。"""
        image = torch.zeros(1, 3, 2, 4)
        mask = torch.tensor([[True, False]])
        fov = torch.zeros_like(image[:, :1], dtype=torch.bool)
        prediction = torch.ones(1, 2, 12)
        prediction[:, 0, ::4] = 2
        prediction[:, 1] = 99
        prediction.requires_grad_()
        self.assertAlmostEqual(reconstruction_loss(prediction, image, mask, 2, fov=fov, fov_weight=3).item(), 1.75)
        # 首块只有左上角在视野内，三个通道对应同一位置。
        fov[:, :, 0, 0] = True
        loss = reconstruction_loss(prediction, image, mask, 2, fov=fov, fov_weight=3)
        self.assertAlmostEqual(loss.item(), 2.5)
        loss.backward()
        self.assertFalse(prediction.grad[:, 1].any())

    def test_normalized_target(self):
        """检查常量块和非恒定块的标准化相互独立。"""
        image = torch.zeros(1, 3, 2, 4)
        image[:, :, :, 3] = 1
        target = reconstruction_target(image, 2, True)
        self.assertTrue(torch.isfinite(target).all())
        self.assertFalse(target[:, 0].any())
        self.assertAlmostEqual(target[:, 1].mean().item(), 0.)
        self.assertAlmostEqual(target[:, 1].square().mean().item(), 1., places=5)
        mask = torch.tensor([[True, True]])
        self.assertEqual(reconstruction_loss(target, image, mask, 2, normalize=True).item(), 0.)


if __name__ == '__main__':
    unittest.main()
