"""接续增强子集实验，运行延长微调和预训练，默认仅列出任务。"""

import argparse
from pathlib import Path
import time

from phase3_queue import transfer, execute


GROUPS = ('E0', 'P0', 'P5', 'P6', 'P7')


def subsets():
    """返回两种少标注抽样下共十个增强微调任务。"""
    return [(f'p4-sub{s}-{g}-s42', transfer(g, recipe='augment', subset=s)[1])
            for s in (7, 21) for g in GROUPS]


def schedule():
    """依次返回全量长微调和四组长预训练的任务列表。"""
    fine = []
    for group in GROUPS:
        _, args = transfer(group, 42, 100, 'augment')
        args[args.index('--epochs') + 1] = '200'
        # 复用迁移模板，同时保留原有的 100 轮快照。
        start = args.index('--save-epochs') + 1
        args[start:start+1] = ['100', '150', '200']
        fine.append((f'p4-full-{group}-s42', args))
    mae = []
    for group in GROUPS[1:]:
        # 完整重跑同一条轨迹，不从缺少优化器状态的旧权重续训。
        args = ['pretrain', '--data', 'data/eyepacs-224-bmp', '--batch-size', '16',
                '--seed', '42', '--epochs', '100', '--save-epochs', '10', '30', '60', '100']
        if group in ('P5', 'P7'):
            args.extend(['--interior-only', '--strength', '2'])
        if group in ('P6', 'P7'):
            args.extend(['--edge-weight', '0.5'])
        mae.append((f'p4-mae-{group}-s42', args))
    return fine, mae


def main():
    """核对前批完成标志，再并行执行长实验并核对各固定轮快照。"""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--subsets', action='store_true', help='Run first batch and log to logs/p4-subsets.log via tee')
    args = parser.parse_args()
    if args.subsets:
        execute(subsets(), 4)
        print('SUBSETS_10_DONE', flush=True)
        return
    batches = schedule()
    for batch in batches:
        print('PLAN', [name for name, _ in batch])
    if not args.run:
        return
    log = Path('logs/p4-subsets.log')
    print('WAIT_SUBSETS', flush=True)
    deadline = time.monotonic() + 3600
    while 'SUBSETS_10_DONE' not in log.read_text().splitlines():
        if 'QUEUE_HAS_FAILURES' in log.read_text() or time.monotonic() > deadline:
            raise SystemExit('CHECK_SUBSETS')
        time.sleep(10)
    for batch, epochs in zip(batches, [(100, 150, 200), (10, 30, 60, 100)]):
        execute(batch, 2)
        for name, _ in batch:
            for epoch in epochs:
                path = Path('logs') / name / f'epoch-{epoch}.pt'
                if not path.stat().st_size:
                    raise ValueError(path)
    print('PHASE4_TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()
