"""按批执行不依赖学习率筛选结果的第二阶段实验，默认只显示计划。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time


def schedule():
    """依次生成两批少标注复核和一批预训练，每批返回输出名与命令参数的列表。"""
    for seed in (123, 2026):
        jobs = []
        for i in range(4):
            args = ['segment', '--data', 'data/fives', '--label-percent', '10',
                    '--epochs', '243', '--save-epochs', '100', '243', '--batch-size', '4',
                    '--cache-vessels', '--seed', str(seed)]
            if i:
                args.extend(['--encoder', f'logs/mae-E{i}/best.pt'])
            jobs.append((f'p2-a-p10-E{i}-s{seed}', args))
        yield jobs
    # 两组共用随机种子和预训练轮次，迁移学习率留待分析后决定。
    common = ['pretrain', '--data', 'data/eyepacs-224-bmp', '--epochs', '30',
              '--save-epochs', '30', '--batch-size', '16', '--seed', '42']
    yield [('p2-mae-P0-s42', common),
           ('p2-mae-P5-s42', common + ['--interior-only', '--strength', '2'])]


def run(job):
    """执行单个任务，核查完整轮次和快照，返回是否成功。"""
    name, args = job
    out = Path('logs') / name
    try:
        # 已有目录和日志一律保留。单组失败时继续执行无依赖的其他组。
        if out.exists():
            raise FileExistsError(out)
        cmd = [sys.executable, '-u', 'code/train.py', *args, '--lr', '3e-4', '--workers', '12',
               '--device', 'cuda', '--split-seed', '42', '--output', str(out)]
        print('START', name, flush=True)
        with out.with_suffix('.log').open('x') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        epochs = [json.loads(line)['epoch'] for line in (out / 'history.jsonl').read_text().splitlines()]
        end = int(args[args.index('--epochs') + 1])
        files = ['best.pt', f'epoch-{end}.pt']
        if args[0] == 'segment':
            files.append('epoch-100.pt')
        if epochs != list(range(1, end + 1)) or not all((out / f).stat().st_size for f in files):
            raise ValueError('缺少轮次或快照')
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print('FAILED', name, exc, flush=True)
        return False
    print('OK', name, flush=True)
    return True


def main():
    """等待前批进程退出，执行采样检查和独立训练，最后报告完成状态。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--wait-pids', type=int, nargs='*', default=[])
    args = parser.parse_args()
    for batch in schedule():
        print('PLAN', [name for name, _ in batch], flush=True)
    if not args.run:
        return
    print('WAIT', args.wait_pids, flush=True)
    while any(Path(f'/proc/{pid}').exists() for pid in args.wait_pids):
        time.sleep(5)
    results = []
    for batch in schedule():
        if batch[0][1][0] == 'pretrain':
            # 仅检查掩码采样是否正常，不依据验证成绩调整任务。
            print('CHECK MASKS', flush=True)
            subprocess.run([sys.executable, 'code/analyze_masks.py', '--data', 'data/eyepacs-224-bmp',
                            '--output', 'logs/p2-masks', '--samples', '256', '--repeats', '100',
                            '--strength', '2'], check=True)
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            results.extend(pool.map(run, batch))
    print('ALL_10_VERIFIED' if all(results) else 'QUEUE_HAS_FAILURES', flush=True)
    if not all(results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
