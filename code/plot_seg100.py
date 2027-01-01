"""从交接目录的逐轮 Dice 快照绘制配对曲线，需要 Matplotlib 和中文字体。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def plot(folder):
    """分别按更新步数和微调轮次比较随机 MAE 与随机初始化，保存为一张图。"""
    rows = np.genfromtxt(folder / 'seg100-dice.csv', delimiter=',', names=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ('Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC', 'SimHei') if s in fonts), None)
    if not font:
        raise RuntimeError('请安装中文字体，例如 Noto Sans CJK SC')
    ink, teal, orange = '#17334C', '#007F79', '#BC4D21'
    plt.rcParams.update({'font.family': font, 'font.size': 11, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'axes.unicode_minus': False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.1), width_ratios=(1, 1.35))
    fig.subplots_adjust(left=.07, right=.965, top=.71, bottom=.18, wspace=.24)
    fig.text(.04, .9, '全量微调时，随机 MAE 的早期优势在第 32 轮反转', fontsize=18, weight='bold')
    fig.text(.04, .835, 'FIVES 验证集  ·  纵轴为同一微调种子、同一轮的 Dice 差值（E1 − E0，百分点）', color='#516575')
    for axis in (left, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7)
        axis.grid(axis='y', color='#DEE6EB')
        axis.set_axisbelow(True)
        axis.axhline(0, lw=1, color=ink)

    # 各档仅有整轮日志，选择最接近 1358 步的轮次，不对相邻轮做插值。
    snapshot = []
    for percent in (10, 25, 50, 100):
        run = rows[(rows['seed'] == 42) & (rows['label_percent'] == percent)]
        snapshot.append(run[np.abs(run['steps'] - 1358).argmin()])
    delta = [(r['E1'] - r['E0']) * 100 for r in snapshot]
    bars = left.bar(range(4), delta, color=teal, width=.58)
    left.bar_label(bars, fmt='+%.2f', padding=5)
    left.set_xticks(range(4), [f"{r['label_percent']:.0f}%\n{r['steps']:.0f} 步" for r in snapshot])
    left.set(ylim=(0, 7.1), yticks=[0, 2, 4, 6])
    left.set_title('相近步数下的四档标注量  ·  种子 42', fontsize=12, loc='left', pad=12)

    # 配对后再汇总，阴影只表示三个种子的实际范围，不表示置信区间。
    runs = []
    epochs = np.arange(20, 101)
    for seed in (42, 123, 2026):
        run = rows[(rows['label_percent'] == 100) & (rows['seed'] == seed) & (rows['epoch'] >= 20)]
        if not np.array_equal(run['epoch'], epochs):
            raise ValueError(f'核对种子 {seed} 的轮次与排序')
        runs.append(100 * (run['E1'] - run['E0']))
    mean = np.mean(runs, axis=0)
    right.fill_between(epochs, np.min(runs, 0), np.max(runs, 0), color='#D7E5ED')
    right.plot(epochs, mean, color=ink, lw=2)
    right.set_title('全量第 20–100 轮  ·  三种子均值，阴影为最小至最大值', fontsize=12, loc='left', pad=12)
    right.set(xlim=(20, 101), ylim=(-2.5, 2.5), xticks=[20, 30, 40, 50, 60, 70, 80, 90, 100],
              yticks=[-2, -1, 0, 1, 2], xlabel='微调轮次')
    for epoch, offset, color in [(30, (12, 27), teal), (100, (-75, 20), orange)]:
        val = mean[epoch - 20]
        right.scatter(epoch, val, color=color, zorder=4)
        right.annotate(f'{epoch} 轮  {val:+.2f}', (epoch, val), xytext=offset, textcoords='offset points',
                       color=color, arrowprops=dict(arrowstyle='-', color=color))
    fig.savefig(folder / 'seg100-steps.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(__file__).resolve().parents[1] / 'doc' / '实验交接')
