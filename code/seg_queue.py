"""接续 FIVES 全量实验，依次运行少标注和多种子微调，核验后汇总验证结果。"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

from data import label_subset, supervised_fives_split


ROOT = Path('data/fives')
LOGS = Path('logs')
BASE_LOG = LOGS / 'seg100-E0-E5-console.log'
SETTINGS = dict(epochs=100, size=448, batch_size=4, workers=12, lr=0.0003,
                split_seed=42, val_fraction=0.1, device='cuda')


def plan():
    """按执行顺序返回任务列表，每项依次为输出目录、组别、标注百分比和训练种子。"""
    jobs = []
    for percent, seed in [(100, 42), (10, 42), (25, 42), (50, 42), (100, 123), (100, 2026)]:
        prefix = 'seg100' if percent == 100 else f'seg100-p{percent}'
        if seed != 42:
            prefix += f'-s{seed}'
        for group in range(6):
            jobs.append((LOGS / f'{prefix}-E{group}', f'E{group}', percent, seed))
    return jobs


def manifests():
    """核对训练子集的嵌套关系，返回各标注比例的预期训练及验证清单。"""
    train, val, _ = supervised_fives_split(ROOT, 0.1, 42)
    expected = {}
    previous = set()
    for percent, count in [(10, 54), (25, 135), (50, 270), (100, 539)]:
        subset = label_subset(train, percent)
        if len(set(subset)) != count or len(val) != 59 or not previous < set(subset) or set(val) & set(subset):
            raise ValueError(f'训练子集异常：{percent}%')
        previous = set(subset)
        expected[percent] = {
            key: [[p.relative_to(ROOT).as_posix() for p in pair] for pair in pairs]
            for key, pairs in [('train', subset), ('validation', val)]
        }
    return expected


def verify(job, expected):
    """核验配置、样本、逐轮指标与最佳权重，返回该组最佳验证结果。"""
    folder, group, percent, seed = job
    cfg = json.loads((folder / 'config.json').read_text())
    encoder = None if group == 'E0' else f'logs/mae-{group}/best.pt'
    required = dict(SETTINGS, seed=seed, encoder=encoder, cache_vessels=True, limit=None, task='segment')
    # 原六组启动时还没有标注比例参数，原始清单仍需逐项一致。
    if cfg.get('label_percent', 100) != percent or any(cfg[k] != v for k, v in required.items()):
        raise ValueError(f'配置不一致：{folder}')
    if json.loads((folder / 'splits.json').read_text()) != expected[percent]:
        raise ValueError(f'样本清单不一致：{folder}')
    rows = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in rows] != list(range(1, 101)):
        raise ValueError(f'轮次不完整：{folder}')
    for row in rows:
        if not all(math.isfinite(v) for v in [row['train_loss'], *row['validation'].values()]):
            raise ValueError(f'指标异常：{folder}')
    best = max(rows, key=lambda r: r['validation']['dice'])
    state = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    if state['kind'] != 'vessels' or state['epoch'] != best['epoch'] or not state['model']:
        raise ValueError(f'权重不匹配：{folder}')
    if not (folder / 'validation.png').stat().st_size:
        raise ValueError(f'缺少验证示例：{folder}')
    return dict(group=group, label_percent=percent, seed=seed, epoch=best['epoch'],
                dice=best['validation']['dice'], auc=best['validation']['roc_auc_binned'], output=str(folder))


def run_job(job):
    """用独立进程训练单组并保存终端日志，遇到错误立即停止队列。"""
    folder, group, percent, seed = job
    cmd = [sys.executable, '-u', 'code/train.py', 'segment', '--data', str(ROOT), '--output', str(folder),
           '--cache-vessels', '--label-percent', str(percent), '--seed', str(seed)]
    for key, value in SETTINGS.items():
        cmd.extend(['--' + key.replace('_', '-'), str(value)])
    if group != 'E0':
        cmd.extend(['--encoder', f'logs/mae-{group}/best.pt'])
    print('START', folder, flush=True)
    with folder.with_suffix('.log').open('a') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def save_csv(name, rows):
    """先完整写入临时文件，再发布汇总表。"""
    path = LOGS / name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    """等待已有六组成功结束，串行补齐实验并汇总，默认只检查不训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    expected = manifests()
    jobs = plan()
    print('PLAN 6 baseline + 18 subsets + 12 repeats, train=54/135/270/539 val=59', flush=True)
    if not args.run:
        for job in jobs[:6]:
            if (job[0] / 'history.jsonl').exists() and len((job[0] / 'history.jsonl').read_text().splitlines()) == 100:
                print(verify(job, expected))
        return
    # 只有原始队列输出独立完成行后才允许占用 GPU，不能根据最后一轮日志提前判断。
    print('WAIT ALL_SEG100_DONE', flush=True)
    while 'ALL_SEG100_DONE' not in BASE_LOG.read_text().splitlines():
        time.sleep(10)
    for i, job in enumerate(jobs):
        if i >= 6 and not job[0].exists():
            run_job(job)
        print('OK', i+1, verify(job, expected), flush=True)
    # 关机前复查全部结果；未完成的旧目录不能当作成功，也不覆盖。
    rows = [verify(job, expected) for job in jobs]
    save_csv('seg100-results.csv', rows)
    summary = []
    for group in sorted({r['group'] for r in rows}):
        full = [r for r in rows if r['group'] == group and r['label_percent'] == 100]
        item = dict(group=group, seeds=len(full))
        for metric in ('dice', 'auc'):
            values = [r[metric] for r in full]
            item[metric + '_mean'] = statistics.mean(values)
            item[metric + '_std'] = statistics.stdev(values)
        summary.append(item)
    save_csv('seg100-full-stats.csv', summary)
    print('ALL_36_VERIFIED', flush=True)


if __name__ == '__main__':
    main()
