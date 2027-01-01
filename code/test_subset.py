"""检查少标注训练子集的可复现性、分层名额与嵌套关系。"""

from collections import Counter
from pathlib import Path
import random
import unittest

from data import label_subset


class LabelSubsetTests(unittest.TestCase):
    """只构造训练文件名，不读取图像或启动模型。"""

    def test_ties(self):
        """验证同规模类别并列时仍按原顺序分配最后一个名额。"""
        pairs = [(Path(f'{i}_{d}.png'), None) for i in range(5) for d in 'DNGA']
        self.assertEqual(label_subset(pairs, 25), pairs[:5])
        for seed in (0, 7, 21):
            selected = label_subset(pairs, 25, seed)
            self.assertEqual(Counter(p.stem[-1] for p, _ in selected), Counter('DNGAD'))

    def test_nested(self):
        """验证换种子只改变类内成员，固定种子可复现且不影响输入或全局随机状态。"""
        # 模拟 FIVES 分层划分后排除一张 G 类空标注的训练规模。
        pairs = [(Path(f'{i}_{d}.png'), None) for i in range(135) for d in 'DNAG'][:-1]
        original, state = pairs.copy(), random.getstate()
        previous = {seed: set() for seed in (None, 7, 21)}
        for percent, expected in [(10, 54), (25, 135), (50, 270), (100, 539)]:
            baseline = label_subset(pairs, percent)
            for seed in previous:
                selected = label_subset(pairs, percent, seed)
                members = set(selected)
                self.assertEqual(selected, label_subset(pairs, percent, seed))
                self.assertEqual(len(members), expected)
                self.assertEqual(selected, [pair for pair in original if pair in members])
                self.assertEqual(Counter(p.stem[-1] for p, _ in selected),
                                 Counter(p.stem[-1] for p, _ in baseline))
                self.assertTrue(previous[seed] < members)
                previous[seed] = members
            if percent < 100:
                self.assertNotEqual(previous[7], previous[21])
        self.assertEqual(pairs, original)
        self.assertEqual(random.getstate(), state)


if __name__ == '__main__':
    unittest.main()
