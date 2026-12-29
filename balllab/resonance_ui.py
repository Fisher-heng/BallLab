"""Compare successive cycles of a tracked video."""
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .analysis import rotate_coordinates
from .resonance import Settings, analyze_offsets
from .resonance_report import export, plot_video


class ResonanceWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title('BallLab  ·  偏移分析')
        self.geometry(f'{min(1000, self.winfo_screenwidth()-60)}x{min(650, self.winfo_screenheight()-100)}')
        self.minsize(680, 410)
        self.path = None
        self.paths = []
        self.report = None
        self.ratio = tk.StringVar(value='2:1')
        self.selection = tk.BooleanVar()
        self.normalize = tk.BooleanVar(value=app.flags['normalize'].get())
        self.status = tk.StringVar()
        self.build()
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.reload(app.current)
        self.watch_id = self.after(600, self.watch)

    def build(self):
        top = ttk.Frame(self, padding=(12, 10, 12, 4))
        top.pack(fill='x')
        self.file = ttk.Combobox(top, state='readonly', width=16)
        self.file.pack(side='left', fill='x', expand=True)
        self.file.bind('<<ComboboxSelected>>', lambda _: self.choose(self.paths[self.file.current()]))
        ttk.Label(top, text='目标 fx : fy').pack(side='left', padx=10)
        ratio = ttk.Combobox(top, textvariable=self.ratio, values=('2:1', '1:1', '3:2', '4:3', '5:4', '2:3'), width=7)
        ratio.pack(side='left')
        ratio.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        ratio.bind('<Return>', lambda _: self.refresh())
        ratio.bind('<FocusOut>', lambda _: self.refresh())
        ttk.Button(top, text='导出数据和图', command=self.save).pack(side='right', padx=(12, 0))

        options = ttk.Frame(self, padding=(12, 4, 12, 8))
        options.pack(fill='x')
        ttk.Checkbutton(options, text='振幅归一化', variable=self.normalize, command=self.refresh).pack(side='left')
        ttk.Checkbutton(options, text='用主图选窗', variable=self.selection, command=self.refresh).pack(side='left', padx=14)
        ttk.Label(options, textvariable=self.status, foreground='#435672').pack(side='right')
        self.fig = Figure(figsize=(8, 4), dpi=100, layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.fig, self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

    def reload(self, preferred):
        self.paths = [p for p in self.app.paths if p in self.app.results]
        self.file.configure(values=[f'{i+1}  {Path(p).name}' for i, p in enumerate(self.paths)])
        if self.paths:
            self.choose(preferred if preferred in self.paths else self.paths[0])
        else:
            self.close()

    def choose(self, path):
        self.path = path
        self.file.current(self.paths.index(path))
        self.refresh()

    def signature(self):
        app = self.app
        return (tuple(p for p in app.paths if p in app.results), id(app.results.get(self.path)),
                app.rotations.get(self.path), app.windows.get(self.path) if self.selection.get() else None)

    def watch(self):
        if self.signature() != self.last_signature:
            self.reload(self.path)
        if self.winfo_exists():
            self.watch_id = self.after(600, self.watch)

    def measure(self):
        try:
            p, q = map(int, self.ratio.get().replace('：', ':').split(':'))
        except ValueError as exc:
            raise ValueError('请输入整数频率比，例如 2:1。') from exc
        settings = Settings(p, q)
        result = self.app.results[self.path]
        angle = self.app.rotations.get(self.path, 0.)
        bounds = self.app.windows[self.path] if self.selection.get() else (result.time[0], result.time[-1])
        mask = (result.time >= bounds[0]) & (result.time <= bounds[1])
        x, y = rotate_coordinates(result.x[mask], -result.y[mask], angle)
        report = analyze_offsets(result.time[mask], x, y, settings, self.normalize.get())
        report['settings'].update(rotation_deg=angle, fps_inferred=result.fps_inferred,
                                  window='selection' if self.selection.get() else 'full')
        return report

    def refresh(self):
        if self.path not in self.app.results:
            return self.reload(self.app.current)
        self.last_signature = self.signature()
        try:
            self.report = self.measure()
        except ValueError as exc:
            self.report = None
            self.status.set('')
            self.fig.clear()
            self.fig.text(.5, .5, str(exc), ha='center', wrap=True)
        else:
            settings = self.report['settings']
            if self.report['summary']['trajectory_error'] is None:
                self.status.set('整周期误差需要两个有效的完整周期')
            else:
                self.status.set(f"{settings['start_s']:.2f} – {settings['end_s']:.2f} s"
                                f"     共同周期 {settings['period_s']:.4f} s")
            plot_video(self.fig, self.report)
        self.canvas.draw_idle()

    def save(self):
        self.refresh()
        if not self.report:
            return
        parent = filedialog.askdirectory(title='选择结果保存位置', parent=self)
        if not parent or not self.winfo_exists():
            return
        folder = Path(parent) / datetime.now().strftime('BallLab_%Y%m%d_%H%M%S_%f')
        try:
            export(folder, self.fig, Path(self.path).name, self.report)
        except (OSError, ValueError) as exc:
            return messagebox.showerror('导出失败', str(exc), parent=self)
        self.status.set(f'已导出至 {folder.name}')

    def close(self):
        if hasattr(self, 'watch_id'):
            self.after_cancel(self.watch_id)
        self.app.resonance_window = None
        self.destroy()
