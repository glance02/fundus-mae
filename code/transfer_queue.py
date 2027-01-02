"""复核 E1 学习率并锁定 P0、P5 的迁移设置，默认只检查计划。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from phase2_queue import run


SEEDS = (42, 123, 2026)
LOGS = Path('logs')


def job(group, seed, lr='6e-4', percent=100):
    """构建迁移任务，依次返回独立输出名和训练参数。"""
    name = f'p2-c-p{percent}-{group}-s{seed}-lr{lr}'
    args = ['segment', '--data', 'data/fives', '--label-percent', str(percent),
            '--epochs', '100' if percent == 100 else '243', '--save-epochs', '100']
    if percent == 10:
        args.append('243')
    args.extend(['--batch-size', '4', '--cache-vessels', '--seed', str(seed)])
    # 默认学习率沿用旧版单参数组。只改变编码器，分割头始终用 3e-4。
    if lr != '3e-4':
        args.extend(['--encoder-lr', lr])
    if group == 'E1':
        args.extend(['--encoder', 'logs/mae-E1/best.pt'])
    elif group != 'E0':
        args.extend(['--encoder', f'logs/p2-mae-{group}-s42/epoch-30.pt'])
    return name, args


def scores(name, seed):
    """核对全量 E1 的划分和配置，依次返回最佳轮和末轮的验证 Dice。"""
    folder = LOGS / name
    cfg = json.loads((folder / 'config.json').read_text())
    required = dict(seed=seed, encoder='logs/mae-E1/best.pt', lr=3e-4, epochs=100,
                    split_seed=42, size=448, batch_size=4, workers=12, cache_vessels=True)
    if any(cfg[k] != v for k, v in required.items()) or cfg.get('detail_head', False):
        raise ValueError(f'配置不一致 {name}')
    if (cfg.get('encoder_lr') or cfg['lr']) != (3e-4 if name.startswith('seg100') else 6e-4):
        raise ValueError(f'学习率不一致 {name}')
    if (folder / 'splits.json').read_bytes() != (LOGS / 'seg100-E1/splits.json').read_bytes():
        raise ValueError(f'划分不一致 {name}')
    rows = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
    values = [row['validation']['dice'] for row in rows]
    if [row['epoch'] for row in rows] != list(range(1, 101)) or not all(map(math.isfinite, values)):
        raise ValueError(f'验证记录异常 {name}')
    return max(values), values[-1]


def execute(jobs, workers):
    """限流执行同一阶段的微调，若有失败则停止进入下一阶段。"""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, jobs))
    if not all(results):
        raise SystemExit('QUEUE_HAS_FAILURES')


def main():
    """检查历史对照，复核候选学习率，再按同一设置完成两档迁移。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    old = {s: scores(f'seg100-s{s}-E1', s) for s in SEEDS[1:]}
    checks = [job('E1', s) for s in SEEDS[1:]] + [job('E0', s) for s in SEEDS]
    for group in ('P0', 'P5'):
        if not (LOGS / f'p2-mae-{group}-s42/epoch-30.pt').stat().st_size:
            raise ValueError(group)
    print('PLAN 5 LR checks, 6 full transfers, 6 low-label transfers, 3 low-label controls if LR changes')
    print('BASELINES best/last', old)
    if not args.run:
        return
    execute(checks, 2)
    new = {s: scores(job('E1', s)[0], s) for s in SEEDS[1:]}
    # 沿用学习率筛查的最高验证 Dice 口径，两次独立复核均提高才更换。
    lr = '6e-4' if all(new[s][0] > old[s][0] for s in old) else '3e-4'
    print('CANDIDATES best/last', new, 'SELECTED', lr, flush=True)
    execute([job(g, s, lr) for s in SEEDS for g in ('P0', 'P5')], 2)
    # 原学习率下可复用已完成的 54 张 E0，学习率变化后补同设置对照。
    groups = ('P0', 'P5', 'E0') if lr == '6e-4' else ('P0', 'P5')
    execute([job(g, s, lr, 10) for s in SEEDS for g in groups], 4)
    print('TRANSFER_QUEUE_DONE', lr, flush=True)


if __name__ == '__main__':
    main()
