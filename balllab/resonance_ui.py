"""Interactive recurrence, phase and independent-detuning reports for the BallLab queue."""
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .analysis import rotate_coordinates
from .resonance import Settings, analyze
from .resonance_report import METRICS, VIEWS, export, fmt, plot_scan, plot_video
from .resonance_scan import scan


PARAMETERS = [('score_scale', '评分尺度 E₀'), ('fit_cycles', '相位拟合 / 慢轴周期'),
              ('min_fit_r2', '两轴最低拟合 R²'), ('lock_seconds', '锁相窗口 / 秒'),
              ('min_r', '局部 R 下限'), ('max_drift_hz', '漂移绝对值上限 / Hz'),
              ('min_fraction', '候选占比下限')]
METADATA = [('group', '实验分组'), ('eta', '不对称度 η（选填）'), ('fx0', '小振幅 fx₀ / Hz'), ('fy0', '小振幅 fy₀ / Hz')]


def _summary(report, visible):
    s = report['summary']
    lines = []
    if 'frequency' in visible:
        lines.append(f"fx = {s['fx']:.5f} Hz   fy = {s['fy']:.5f} Hz   比值 {s['ratio']:.6f}   ε = {fmt(s['epsilon'])}   "
                     f"δ = {fmt(s['delta_hz'])} Hz / {fmt(s['delta_rad_s'])} rad/s   Tc = {s['period_s']:.4f} s")
    if 'errors' in visible or 'score' in visible:
        first = report['cycles'][0] if report['cycles'] else {}
        lines.append(f"首周期端点距离 {fmt(first.get('distance'))} {s['unit']}   评分 {fmt(first.get('score'))}/100   "
                     f"各周期中位数   端点误差 {fmt(s['end_error'])}   整周期 {fmt(s['trajectory_error'])}   "
                     f"形状 {fmt(s['shape_error'])}   简谐参考 {fmt(s['harmonic_error'])}")
    if 'phase' in visible or 'lock' in visible:
        lines.append(f"R = {fmt(s['R'])}   R₂ = {fmt(s['R2'])}   漂移 {fmt(s['drift_hz'])} Hz   滑移 {fmt(s['slips'])} 次   "
                     f"局部相位覆盖 {s['phase_coverage']:.0%}   绿色为候选时段，红虚线标记整圈滑移")
        lines.append(f"整段判定 {fmt(s['candidate']) if s['candidate'] is not None else '证据不足'}   "
                     f"候选时长 {s['candidate_s']:.2f} / {s['assessed_s']:.2f} s   占比 {fmt(s['fraction'])}   "
                     '短时相位集中也可能来自有限观测时长。')
        if report['slips']:
            lines.append('滑移时刻 / s   ' + '、'.join(fmt(r['time_s']) for r in report['slips']))
        if report['intervals']:
            lines.append('候选区间 / s   ' + '、'.join(f"{r['start_s']:.2f}–{r['end_s']:.2f}" for r in report['intervals']))
    if 'amplitude' in visible:
        lines.append(f"首窗中心 {fmt(s['initial_time_s'])} s   合振幅 {fmt(s['initial_amplitude'])} {s['unit']}   "
                     f"ψ = {fmt(s['initial_psi_rad'])} rad")
    if 'sensitivity' in visible:
        for row in report['windows']:
            lines.append(f"前 {row['seconds']} s   " + row.get('error', '   '.join(
                f'{k} = {fmt(row.get(k))}' for k in ('R', 'R2', 'drift_hz', 'slips', 'fraction', 'candidate'))))
    if 'adler' in visible and report['adler']:
        a = report['adler']
        lines.append(f"dψ/dt = {fmt(a['offset_rad_s'])} + ({fmt(a['sin_rad_s'])}) sin ψ + ({fmt(a['cos_rad_s'])}) cos ψ   "
                     f"K = {fmt(a['coupling_rad_s'])} rad/s   残差 RMS = {fmt(a['rmse_rad_s'])} rad/s")
    return lines


def _metadata(values, settings):
    group = values['group'].strip() or '默认组'
    eta = float(values['eta']) if values['eta'].strip() else None
    if eta is not None:
        if not np.isfinite(eta):
            raise ValueError('不对称度应为有限数。')
        group += f' · η={eta:.10g}'
    fx, fy = values['fx0'].strip(), values['fy0'].strip()
    if not fx and not fy:
        return dict(group=group, eta=eta, delta0_hz=None)
    if not fx or not fy:
        raise ValueError('请同时填写两轴的小振幅基准频率。')
    fx, fy = float(fx), float(fy)
    if not all(np.isfinite(v) and v > 0 for v in (fx, fy)):
        raise ValueError('基准频率须为有限正数。')
    return dict(group=group, eta=eta, fx0=fx, fy0=fy, delta0_hz=settings.q*fx-settings.p*fy)


class ResonanceWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title('BallLab  ·  闭合、锁相与阿诺德舌')
        self.geometry(f'{min(1340,self.winfo_screenwidth()-60)}x{min(880,self.winfo_screenheight()-100)}')
        self.minsize(950, 570)
        self.path = None
        self.paths = []
        self.report = self.batch = self.raw = None
        self.videos = []
        self.cache = {}
        self.ratio = tk.StringVar(value='1:1')
        self.selection = tk.BooleanVar()
        self.cycle = tk.StringVar(value='1')
        self.metric = tk.StringVar(value=next(iter(METRICS)))
        self.status = tk.StringVar()
        self.params = {k: tk.StringVar(value=str(getattr(Settings(), k))) for k, _ in PARAMETERS}
        self.meta = {k: tk.StringVar() for k, _ in METADATA}
        self.scan_params = [tk.StringVar(value=v) for v in ('1', '2', '0.5')]
        self.views = {k: tk.BooleanVar(value=k in ('frequency', 'overlay', 'errors', 'phase', 'lock', 'bounds', 'counts'))
                      for k in ['frequency', *VIEWS, 'bounds', 'counts']}
        self.build()
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.reload(app.current)
        self.watch_id = self.after(600, self.watch)

    def build(self):
        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill='x')
        self.file = ttk.Combobox(top, state='readonly', width=27)
        self.file.pack(side='left')
        self.file.bind('<<ComboboxSelected>>', lambda _: self.choose(self.paths[self.file.current()]))
        ttk.Label(top, text='  fx : fy  ').pack(side='left')
        ratio = ttk.Combobox(top, textvariable=self.ratio, values=('1:1', '3:2', '2:1', '4:3', '5:4', '2:3'), width=7)
        ratio.pack(side='left')
        ratio.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        ratio.bind('<Return>', lambda _: self.refresh())
        ttk.Checkbutton(top, text='用主图选窗', variable=self.selection, command=self.refresh).pack(side='left', padx=7)
        ttk.Button(top, text='单视频分析', command=self.refresh).pack(side='left')
        ttk.Button(top, text='阿诺德舌扫描', command=self.compute_scan).pack(side='left', padx=5)
        ttk.Button(top, text='导出数据和图', command=self.save).pack(side='right')
        ttk.Label(self, textvariable=self.status, padding=(12, 5), foreground='#164e78',
                  background='#e1effb', anchor='w').pack(fill='x')
        left = ttk.Frame(self, width=290)
        left.pack(side='left', fill='y', padx=(8, 0), pady=6)
        scroll = tk.Canvas(left, width=276, highlightthickness=0)
        bar = ttk.Scrollbar(left, orient='vertical', command=scroll.yview)
        bar.pack(side='right', fill='y')
        scroll.configure(yscrollcommand=bar.set)
        scroll.pack(side='left', fill='y')
        side = ttk.Frame(scroll, padding=(5, 3))
        slot = scroll.create_window((0, 0), anchor='nw', window=side)
        side.bind('<Configure>', lambda _: scroll.configure(scrollregion=scroll.bbox('all')))
        scroll.bind('<Configure>', lambda e: scroll.itemconfigure(slot, width=e.width))
        self.bind('<MouseWheel>', lambda e: scroll.yview_scroll(-int(e.delta/120), 'units')
                  if e.x_root < bar.winfo_rootx() else None)

        def section(title):
            box = ttk.LabelFrame(side, text=title, padding=(7, 4))
            box.pack(fill='x', pady=4)
            return box

        def entry(box, label, var):
            row = ttk.Frame(box)
            row.pack(fill='x', pady=1)
            ttk.Label(row, text=label).pack(side='left')
            ttk.Entry(row, width=10, textvariable=var).pack(side='right')

        view = section('显示数据')
        for key, label in [('frequency', '频率、失谐与共同周期'), *VIEWS.items()]:
            ttk.Checkbutton(view, text=label, variable=self.views[key], command=self.show_video).pack(anchor='w')
        row = ttk.Frame(view)
        row.pack(fill='x')
        ttk.Label(row, text='叠加起始周期').pack(side='left')
        self.pair = ttk.Spinbox(row, from_=1, to=1, width=6, textvariable=self.cycle, command=self.show_video)
        self.pair.pack(side='right')
        self.pair.bind('<Return>', lambda _: self.show_video())
        metadata = section('本视频的扫描参数')
        for key, label in METADATA:
            entry(metadata, label, self.meta[key])
        ttk.Label(metadata, text='逐段填写，切换视频时自动暂存。基准频率需独立测量。',
                  wraplength=235, foreground='#465870').pack(anchor='w', pady=4)
        grid = section('阿诺德舌 · 全队列')
        for label, var in zip(('振幅分层步长', '每点最少有效次数', '概率边界阈值'), self.scan_params):
            entry(grid, label, var)
        metric = ttk.Combobox(grid, values=list(METRICS), textvariable=self.metric, state='readonly')
        metric.pack(fill='x', pady=3)
        metric.bind('<<ComboboxSelected>>', lambda _: self.show_scan())
        for key, label in [('bounds', '边界与舌宽'), ('counts', '候选数 / 有效次数')]:
            ttk.Checkbutton(grid, text=label, variable=self.views[key], command=self.show_scan).pack(anchor='w')
        ttk.Button(grid, text='计算队列并显示当前组', command=self.compute_scan).pack(fill='x')
        advanced = section('判据 · 修改后重新计算')
        for key, label in PARAMETERS:
            entry(advanced, label, self.params[key])
        ttk.Label(advanced, text='E₀ 为自定评分尺度。整段候选要求覆盖充分、占比达标且无完整滑移。',
                  wraplength=235, foreground='#465870').pack(anchor='w', pady=4)
        right = ttk.Frame(self, padding=(8, 6))
        right.pack(fill='both', expand=True)
        bottom = ttk.Frame(right)
        bottom.pack(side='bottom', fill='x')
        self.text = tk.Text(bottom, height=6, wrap='word', font=('Microsoft YaHei', 10),
                            background='#f4f7fb', foreground='#162a43', relief='flat', padx=9, pady=5)
        textbar = ttk.Scrollbar(bottom, command=self.text.yview)
        textbar.pack(side='right', fill='y')
        self.text.configure(yscrollcommand=textbar.set)
        self.text.pack(fill='x')
        self.fig = Figure(layout='constrained', dpi=96)
        self.plot_area = tk.Canvas(right, highlightthickness=0, bg='white', width=400, height=270)
        plotbar = ttk.Scrollbar(right, orient='vertical', command=self.plot_area.yview)
        plotbar.pack(side='right', fill='y')
        self.plot_area.configure(yscrollcommand=plotbar.set)
        self.plot_area.pack(fill='both', expand=True)
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_area)
        self.plot_slot = self.plot_area.create_window((0, 0), anchor='nw', window=self.canvas.get_tk_widget())
        self.plot_rows = 1
        self.plot_area.bind('<Configure>', lambda _: self.resize_plot())
        self.canvas.get_tk_widget().bind('<MouseWheel>', lambda e: self.plot_area.yview_scroll(-int(e.delta/120), 'units'))

    def resize_plot(self):
        width = max(400, self.plot_area.winfo_width())
        height = max(self.plot_area.winfo_height(), 230 * self.plot_rows)
        self.plot_area.itemconfigure(self.plot_slot, width=width, height=height)
        self.plot_area.configure(scrollregion=(0, 0, width, height))

    def details(self, lines):
        self.text.configure(state='normal')
        self.text.delete('1.0', 'end')
        self.text.insert('end', '\n'.join(lines))
        self.text.configure(state='disabled')
        self.canvas.draw_idle()

    def remember(self):
        if self.path in self.app.results:
            self.app.scan_metadata[self.path] = {k: v.get() for k, v in self.meta.items()}

    def reload(self, preferred):
        self.paths = [p for p in self.app.paths if p in self.app.results]
        self.file.configure(values=[f'{i+1}  {Path(p).name}' for i, p in enumerate(self.paths)])
        if self.paths:
            self.choose(preferred if preferred in self.paths else self.paths[0])
        else:
            self.close()

    def choose(self, path):
        self.remember()
        self.path = path
        self.file.current(self.paths.index(path))
        for k, var in self.meta.items():
            var.set(self.app.scan_metadata.get(path, {}).get(k, ''))
        self.cycle.set('1')
        self.refresh()

    def signature(self):
        app = self.app
        return (app.scale.get(), app.unit.get(), self.selection.get(),
                tuple((p, id(app.results[p]), app.rotations.get(p), app.length_references.get(p),
                       app.windows[p] if self.selection.get() else None) for p in app.paths if p in app.results))

    def watch(self):
        if self.signature() != self.last_signature:
            self.cache.clear()
            self.reload(self.path)
        if self.winfo_exists():
            self.watch_id = self.after(600, self.watch)

    def settings(self):
        try:
            p, q = map(int, self.ratio.get().replace('：', ':').split(':'))
            values = {k: float(v.get()) for k, v in self.params.items()}
        except ValueError as exc:
            raise ValueError('请输入整数频率比（例如 3:2）和数值判据。') from exc
        return Settings(p, q, **values)

    def measure(self, path, settings):
        result = self.app.results[path]
        angle = self.app.rotations.get(path, 0.)
        _, scale, unit = self.app.plot_settings(path)
        bounds = self.app.windows[path] if self.selection.get() else (result.time[0], result.time[-1])
        key = (id(result), settings, scale, unit, angle, bounds)
        cached = self.cache.get(path)
        if cached and cached[0] == key:
            return cached[1:]
        mask = (result.time >= bounds[0]) & (result.time <= bounds[1])
        t = result.time[mask]
        x, y = rotate_coordinates(result.x[mask], -result.y[mask], angle)
        report = analyze(t, x, y, settings, scale, unit)
        report['summary'].update(rotation_deg=angle, fps_inferred=result.fps_inferred,
                                 window='selection' if self.selection.get() else 'full')
        raw = (t, np.column_stack((x, y)))
        self.cache[path] = (key, report, raw)
        return report, raw

    def error(self, message):
        self.status.set(str(message))
        self.report = self.batch = None
        self.plot_rows = 1
        self.resize_plot()
        self.fig.clear()
        self.fig.text(.5, .5, str(message), ha='center', wrap=True)
        self.details([])

    def refresh(self):
        if self.path not in self.app.results:
            return self.reload(self.app.current)
        self.last_signature = self.signature()
        self.remember()
        self.batch = None
        try:
            self.report, self.raw = self.measure(self.path, self.settings())
        except ValueError as exc:
            return self.error(exc)
        self.pair.configure(to=max(1, len(self.report['cycles'])-1))
        self.show_video()

    def show_video(self):
        if not self.report:
            return self.refresh()
        self.batch = None
        s = self.report['summary']
        settings = self.report['settings']
        visible = [k for k in VIEWS if self.views[k].get()]
        try:
            index = max(0, min(int(self.cycle.get()) - 1, len(self.report['cycles']) - 2))
        except ValueError:
            index = 0
        self.cycle.set(str(index+1))
        self.plot_rows = max(1, len(visible) if len(visible) <= 2 else (len(visible)+1)//2)
        self.resize_plot()
        plot_video(self.fig, self.report, self.raw, visible, index)
        scope = '主图选窗' if s['window'] == 'selection' else '去头后全段'
        note = '   帧率为估计值' if s['fps_inferred'] else ''
        self.status.set(f"{scope}   {s['start_s']:.2f}–{s['end_s']:.2f} s   ·   有效帧 {s['coverage']:.1%}   ·   "
                        f"目标 {settings['p']}:{settings['q']}   ·   {len(self.report['cycles'])} 个完整共同周期{note}")
        lines = _summary(self.report, [k for k, v in self.views.items() if v.get()])
        if self.report['cycles'] and ('errors' in visible or 'overlay' in visible):
            row = self.report['cycles'][index]
            lines.append(f"第 {index+1} 周期   覆盖 {row['coverage']:.1%}   成对覆盖 {row['pair_coverage']:.1%}   "
                         f"端点距离 {fmt(row['distance'])} {s['unit']}   整周期误差 {fmt(row['trajectory_error'])}")
        self.details(lines)

    def record(self, path, settings):
        meta = _metadata(self.app.scan_metadata.get(path, dict.fromkeys(self.meta, '')), settings)
        report, _ = self.measure(path, settings)
        periods = [r['interval_s'] for r in report['slips'] if r['interval_s'] is not None]
        return dict(video=f'{self.paths.index(path)+1} {Path(path).name}', **meta, report=report,
                    slip_period_s=np.median(periods) if periods else None)

    def compute_scan(self):
        if self.paths != [p for p in self.app.paths if p in self.app.results]:
            self.reload(self.path)
            if not self.paths:
                return
        self.remember()
        self.last_signature = self.signature()
        self.videos = []
        try:
            settings = self.settings()
            group = _metadata(self.app.scan_metadata[self.path], settings)['group']
            unit = self.app.plot_settings(self.path)[2]
            step, repeats, threshold = [v.get() for v in self.scan_params]
            rows = []
            for i, path in enumerate(self.paths):
                self.status.set(f'正在计算 {i+1} / {len(self.paths)}   {Path(path).name}')
                self.update_idletasks()
                try:
                    record = self.record(path, settings)
                    rows.append({**record, **record['report']['summary']})
                except ValueError as exc:
                    record = dict(video=f'{i+1} {Path(path).name}', error=str(exc))
                self.videos.append(record)
            self.batch = scan(rows, float(step), int(repeats), float(threshold))
            self.batch.update(display_group=group, display_unit=unit)
        except ValueError as exc:
            return self.error(exc)
        self.report = None
        self.show_scan()

    def show_scan(self):
        if not self.batch:
            return self.compute_scan()
        group, unit = self.batch['display_group'], self.batch['display_unit']
        bounds = self.views['bounds'].get()
        counts = self.views['counts'].get()
        self.plot_rows = 1
        self.resize_plot()
        plot_scan(self.fig, self.batch, group, unit, self.metric.get(), bounds, counts)
        cells = [c for c in self.batch['cells'] if (c['group'], c['unit']) == (group, unit)]
        self.status.set(f'参数扫描   ·   {group}   ·   {len(cells)} 个采样点   ·   振幅单位 {unit}   ·   当前图按实验组、不对称度和单位筛选')
        lines = ['自由衰减可出现暂态俘获。图中边界按候选概率线性插值，需独立重复实验核实。']
        if unit == 'px':
            lines.append('像素振幅仅适合拍摄比例一致的视频。')
        for w in self.batch['widths'] if bounds else []:
            if (w['group'], w['unit']) == (group, unit):
                detail = w.get('reason') or f"δ₋ {fmt(w['lower_hz'])}   δ₊ {fmt(w['upper_hz'])}   W {fmt(w['width_hz'])} Hz"
                for side, label in [('left_nu', '左'), ('right_nu', '右')]:
                    if side in w:
                        detail += f'   {label}侧滑移 ν = {fmt(w[side])}'
                lines.append(f"A = {fmt(w['amplitude'])} {unit}   {detail}")
        for fit in self.batch['fits'] if bounds else []:
            if (fit['group'], fit['unit']) == (group, unit):
                lines.append(f"W = {fmt(fit['coefficient'])} A^{fmt(fit['exponent'])}   对数残差 RMS {fmt(fit['log_rmse'])}")
        if counts:
            for cell in cells:
                lines.append(f"A = {fmt(cell['amplitude'])} {unit}   δ₀ = {fmt(cell['delta0_hz'])} Hz   "
                             f"候选 {cell['locked']} / 有效 {cell['assessed']} / 总计 {cell['total']}   "
                             f"P = {fmt(cell['probability'])}")
        for video in self.videos:
            s = video.get('report', {}).get('summary', {})
            note = video.get('error')
            if not note and video['delta0_hz'] is None:
                note = '缺少小振幅基准频率'
            if not note and s.get('initial_amplitude') is None:
                note = '缺少首窗振幅'
            if not note and s['candidate'] is None:
                note = '时长或覆盖不足，未计入概率分母'
            if note:
                lines.append(video['video'] + '   ' + note)
        self.details(lines)

    def save(self):
        self.remember()
        if self.batch:
            self.compute_scan()
            if not self.batch:
                return
            videos = self.videos
        else:
            self.refresh()
            if not self.report:
                return
            try:
                videos = [self.record(self.path, self.settings())]
            except ValueError as exc:
                return messagebox.showerror('检查扫描参数', str(exc), parent=self)
        parent = filedialog.askdirectory(title='选择结果保存位置', parent=self)
        if not parent:
            return
        folder = Path(parent) / datetime.now().strftime('BallLab_%Y%m%d_%H%M%S_%f')
        try:
            export(folder, self.fig, videos, self.batch)
        except (OSError, ValueError) as exc:
            return messagebox.showerror('导出失败', str(exc), parent=self)
        self.status.set(f'已导出 PNG、CSV 和 JSON 至 {folder}')

    def close(self):
        self.remember()
        if hasattr(self, 'watch_id'):
            self.after_cancel(self.watch_id)
        self.app.resonance_window = None
        self.cache.clear()
        self.destroy()
