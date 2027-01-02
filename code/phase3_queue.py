"""第三阶段按依赖关系依次运行微调消融、梯度预训练及迁移，默认只列计划。"""

import argparse
from pathlib import Path
import time

from transfer_queue import SEEDS, execute, job


def transfer(group, seed=42, percent=10, recipe='base', subset=None):
    """构造第三阶段任务，依次返回输出名和分割参数。"""
    _, args = job(group, seed, '6e-4', percent)
    args = [arg.replace('logs/p2-mae-P6', 'logs/p3-mae-P6').replace('logs/p2-mae-P7', 'logs/p3-mae-P7')
            for arg in args]
    name = f'p3-p{percent}-{recipe}-{group}-s{seed}'
    if subset is not None:
        name = f'p3-sub{subset}-{group}-s{seed}'
        args.extend(['--subset-seed', str(subset)])
    return name, args + ['--recipe', recipe]


def schedule():
    """逐批返回并发上限和同阶段任务列表。"""
    groups = ('E0', 'P0', 'P5')
    # 已有固定学习率的 F0，冻结组保留随机编码器对照。只用种子 42 筛查配方。
    yield 4, ([transfer('E0', subset=s) for s in (7, 21)] +
              [transfer(g, recipe=r) for r in ('cosine', 'augment', 'frozen', 'thaw', 'layer-decay')
               for g in groups])
    common = ['pretrain', '--data', 'data/eyepacs-224-bmp', '--batch-size', '16',
              '--seed', '42', '--epochs', '30', '--save-epochs', '30', '--edge-weight', '0.5']
    yield 2, [('p3-mae-P6-s42', common),
              ('p3-mae-P7-s42', common + ['--interior-only', '--strength', '2'])]
    # 固定原微调设置以复用 P0/P5 的三种子对照，避免把新配方的作用归给预训练。
    for percent, workers in [(100, 2), (10, 4)]:
        yield workers, [transfer(g, s, percent) for s in SEEDS for g in ('P6', 'P7')]


def main():
    """先等待首批子集实验，再执行队列，遇到失败保留现场。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    for workers, jobs in schedule():
        print('PLAN', workers, [name for name, _ in jobs])
    if not args.run:
        return
    # 首批由 tmux 独立启动；限制等待时间以防其中某组提前退出。
    first = [Path('logs') / f'p3-sub{s}-{g}-s42' for s in (7, 21) for g in ('P0', 'P5')]
    print('WAIT_SUBSETS', flush=True)
    deadline = time.monotonic() + 1200
    while not all((folder / 'epoch-243.pt').is_file() for folder in first):
        if time.monotonic() > deadline:
            raise SystemExit('CHECK_SUBSETS')
        time.sleep(5)
    for workers, jobs in schedule():
        execute(jobs, workers)
    print('PHASE3_QUEUE_DONE', flush=True)


if __name__ == '__main__':
    main()
