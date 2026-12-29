"""Two relative errors for one tracked video, displayed and exported as percentages."""
import csv
import json
from pathlib import Path

from matplotlib.ticker import PercentFormatter


METRICS = (('trajectory_error', '整周期误差', '#1759af'),
           ('end_error', '端点误差', '#b44920'))


def plot_video(fig, report):
    fig.clear()
    settings = report['settings']
    mode = '振幅归一化' if settings['normalized'] else '原始振幅'
    fig.suptitle(f"{settings['p']}∶{settings['q']}    ·    {mode}    ·    各周期中位数",
                 color='#435672', fontsize=11)
    ax = fig.add_subplot()
    times = [r['start_s'] for r in report['cycles']]
    for key, label, color in METRICS:
        median = report['summary'][key]
        text = '数据不足' if median is None else f'{median:.2%}'
        ax.plot(times, [r[key] for r in report['cycles']], 'o-', color=color,
                label=f'{label}   {text}', lw=1.6, ms=4)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False,
              fontsize=12, labelcolor='linecolor')
    ax.set_xlabel('周期起点 / s')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#dae3ec')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#b8c5d3')
    ax.tick_params(colors='#435672')


def export(folder, fig, video, report):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(video=video, **report)
    (folder / 'analysis.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    meta = dict(video=video, **report['settings'])
    for name, rows in [('summary', [report['summary']]), ('cycles', report['cycles'])]:
        with (folder / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            columns = list(meta)
            if name == 'cycles':
                columns.append('cycle_start_s')
            columns.extend(key + '_pct' for key, _, _ in METRICS)
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            for row in rows:
                values = meta.copy()
                if name == 'cycles':
                    values['cycle_start_s'] = row['start_s']
                for key, _, _ in METRICS:
                    if row[key] is not None:
                        values[key + '_pct'] = 100 * row[key]
                writer.writerow(values)
    fig.savefig(folder / 'plot.png', dpi=180)
