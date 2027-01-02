"""使用临时合成图像在 CPU 检查预训练、固定轮次保存和分割迁移。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from train import main


class PhaseTwoTests(unittest.TestCase):
    """只使用微型模型和合成数据，不读取正式数据集。"""

    def test_transfer(self):
        """验证两种目标空间的验证日志、快照和编码器迁移接口。"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / 'train' / 'Original'
            labels = root / 'train' / 'Ground truth'
            images.mkdir(parents=True)
            labels.mkdir()
            for index in range(4):
                name = f'{index}_D.png'
                image = Image.new('RGB', (32, 32))
                image.paste((150, 80, 50), (4, 4, 28, 28))
                image.save(images / name)
                image.convert('L').point(lambda x: 255 if x else 0).save(labels / name)

            common = ['--size', '32', '--epochs', '1', '--threads', '1', '--device', 'cpu']
            for space in ('rgb', 'normalized', 'edges'):
                output = root / space
                args = ['train.py', 'pretrain', '--data', str(images), '--output', str(output),
                        '--dim', '12', '--depth', '1', '--save-epochs', '1', *common]
                if space == 'normalized':
                    args.extend(['--norm-pix-loss', '--fov-bias', '0.5', '--fov-weight', '2'])
                if space == 'edges':
                    args.extend(['--edge-weight', '0.5', '--interior-only', '--strength', '2'])
                with patch('sys.argv', args):
                    main()
                row = json.loads((output / 'history.jsonl').read_text())
                self.assertEqual(row['target_space'], 'rgb' if space == 'edges' else space)
                if space == 'edges':
                    self.assertIsNotNone(row['train_edge_mse'])
                self.assertIsNotNone(row['val_fov_mse'])
                self.assertTrue((output / 'best.pt').exists())
                self.assertTrue((output / 'epoch-1.pt').exists())
            # 从固定轮次加载，覆盖新元数据与仅加载权重模式的兼容性。
            args = ['train.py', 'segment', '--data', str(root), '--output', str(root / 'seg'),
                    '--encoder', str(root / 'normalized' / 'epoch-1.pt'), '--encoder-lr', '3e-5', *common]
            with patch('sys.argv', args):
                main()
            state = torch.load(root / 'seg' / 'best.pt', map_location='cpu', weights_only=True)
            self.assertEqual(state['encoder_config']['dim'], 12)
            # 梯度分支只存在于预训练，迁移后冻结组的编码器应完全保持原值。
            src = root / 'edges' / 'epoch-1.pt'
            initial = torch.load(src, map_location='cpu', weights_only=True)['encoder']
            for recipe in ('frozen', 'augment', 'layer-decay', 'cosine', 'thaw'):
                cmd = ['train.py', 'segment', '--data', str(root), '--output', str(root / recipe),
                       '--encoder', str(src), '--recipe', recipe, '--cache-vessels', *common]
                with patch('sys.argv', cmd):
                    main()
                model = torch.load(root / recipe / 'best.pt', map_location='cpu', weights_only=True)['model']
                same = all(torch.equal(model['encoder.' + k], v) for k, v in initial.items())
                self.assertEqual(same, recipe in ('frozen', 'thaw'))


if __name__ == '__main__':
    unittest.main()
