"""Two-point calibration in original video pixels, with optional clamp hints."""
from dataclasses import dataclass
import math
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .tracking import read_frame_at_seconds


@dataclass(frozen=True)
class Reference:
    points: tuple
    time_s: float
    source: str
    distance: float | None = None
    unit: str = ''

    def __post_init__(self):
        p = np.asarray(self.points, dtype=float)
        if p.shape != (2, 2) or not np.isfinite(p).all() or self.span < 2:
            raise ValueError('请在图上选择两个可清楚分开的基准点。')
        if self.distance is not None and (not math.isfinite(self.distance) or self.distance <= 0
                                          or self.unit not in ('mm', 'cm', 'm')):
            raise ValueError('请输入正的有限距离，并选择 mm、cm 或 m。')

    @property
    def span(self):
        return math.dist(*self.points)

    @property
    def angle(self):
        (x1, y1), (x2, y2) = sorted(self.points)
        return math.degrees(math.atan2(y1-y2, x2-x1))

    @property
    def scale(self):
        return self.span / self.distance


def clamp_hints(frame):
    """Suggest ends of one elongated green lead. Metal contacts require review."""
    h, w = frame.shape[:2]
    width = min(w, 720)
    small = cv2.resize(frame, (width, max(1, round(h*width/w))), interpolation=cv2.INTER_AREA)
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (50, 45, 25), (98, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
        if bw < width * .16 or bw < 4*bh or area < bw or area > .55*bw*bh:
            continue
        choices.append((bw, i))
    choices.sort(reverse=True)
    if not choices or (len(choices) > 1 and choices[1][0] > .75*choices[0][0]):
        return ()
    selected = choices[0][1]
    x, y, bw, bh, _ = stats[selected]
    # A ball crossing the beam may split the lead. Its broken end must
    # not be offered as a clamp when a substantial continuation is visible.
    for i, (nx, ny, nw, nh, area) in enumerate(stats[1:], 1):
        gap = max(nx-(x+bw), x-(nx+nw))
        aligned = ny < y+1.5*bh and ny+nh > y-.5*bh
        if (i != selected and aligned and 0 <= gap < .35*bw and
                nw > .18*bw and nw > 3*nh and area > nw):
            return ()
    yy, xx = np.where(labels == selected)
    points = []
    for subset in (xx <= np.percentile(xx, 2), xx >= np.percentile(xx, 98)):
        points.append(((float(np.median(xx[subset]))+.5)*w/width-.5,
                       (float(np.median(yy[subset]))+.5)*h/small.shape[0]-.5))
    return tuple(points)


class ReferenceDialog(tk.Toplevel):
    def __init__(self, parent, path, frame, time_s):
        super().__init__(parent)
        self.title('视频两点标定')
        self.geometry(f'{min(950,self.winfo_screenwidth()-80)}x{min(760,self.winfo_screenheight()-100)}')
        self.result = None
        self.path = path
        self.time_s = time_s
        self.h, self.w = frame.shape[:2]
        self.hints = clamp_hints(frame)
        self.points = []
        self.source = '手动点选'
        self.mode = tk.StringVar(value='校轴并定标')
        self.length = tk.StringVar()
        self.unit = tk.StringVar(value='cm')
        self.info = tk.StringVar()
        ttk.Label(self, text='两点连线为横轴（向画面右侧为正）。用夹绳点校轴；量振幅可另选同高度的标尺，只定长度。').pack(pady=5)
        row = ttk.Frame(self); row.pack()
        ttk.Combobox(row, state='readonly', width=12, textvariable=self.mode,
                     values=('校轴并定标', '只校正轴向', '只标定长度')).pack(side='left')
        ttk.Label(row, text='  两点实际距离').pack(side='left')
        ttk.Entry(row, textvariable=self.length, width=9).pack(side='left')
        ttk.Combobox(row, state='readonly', width=4, textvariable=self.unit,
                     values=('mm', 'cm', 'm')).pack(side='left')
        self.frame_time = tk.StringVar(value=f'{time_s:.6f}')
        ttk.Label(row, text='  标定帧 / s').pack(side='left')
        ttk.Entry(row, textvariable=self.frame_time, width=7).pack(side='left')
        ttk.Button(row, text='切换画面', command=self.change_frame).pack(side='left')
        bar = ttk.Frame(self); bar.pack(side='bottom', fill='x', padx=8, pady=5)
        self.hint_button = ttk.Button(bar, text='使用绿色夹线候选', command=self.use_hints,
                                      state='normal' if self.hints else 'disabled')
        self.hint_button.pack(side='left')
        ttk.Button(bar, text='重选两点 / 全图', command=self.reset).pack(side='left')
        ttk.Button(bar, text='应用到此视频', command=self.apply).pack(side='right')
        ttk.Button(bar, text='取消', command=self.destroy).pack(side='right')
        ttk.Label(self, textvariable=self.info).pack(side='bottom')
        fig = Figure(figsize=(8, 5))
        self.ax = fig.add_subplot()
        self.picture = self.ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.line, = self.ax.plot([], [], '+-', color='orangered', ms=15, mew=2, lw=1)
        self.canvas = FigureCanvasTkAgg(fig, self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side='bottom')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas.mpl_connect('button_press_event', self.pick)
        self.reset()
        self.transient(parent)
        self.grab_set()

    def reset(self):
        self.points = []
        self.source = '手动点选'
        self.ax.set_xlim(-.5, self.w-.5)
        self.ax.set_ylim(self.h-.5, -.5)
        self.update_points()

    def change_frame(self):
        try:
            frame, time_s = read_frame_at_seconds(self.path, float(self.frame_time.get()))
        except (ValueError, cv2.error) as exc:
            return messagebox.showerror('标定帧无效', str(exc), parent=self)
        self.time_s = time_s
        self.frame_time.set(f'{time_s:.6f}')
        self.picture.set_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.hints = clamp_hints(frame)
        self.hint_button.configure(state='normal' if self.hints else 'disabled')
        self.reset()

    def use_hints(self):
        self.points = list(self.hints)
        self.source = '绿色夹线候选，经用户确认'
        (x1,y1), (x2,y2) = self.points
        pad = (x2-x1)*.15
        self.ax.set_xlim(max(-.5,x1-pad), min(self.w-.5,x2+pad))
        self.ax.set_ylim(min(self.h-.5,max(y1,y2)+pad), max(-.5,min(y1,y2)-pad))
        self.update_points()

    def pick(self, event):
        if event.inaxes != self.ax or event.button != 1 or self.toolbar.mode:
            return
        x,y = event.xdata,event.ydata
        if not (0 <= x < self.w and 0 <= y < self.h):
            return
        if len(self.points) == 2:
            nearest = min(range(2), key=lambda i: math.dist(self.points[i], (x,y)))
            self.points[nearest] = (x,y)
            if self.source.startswith('绿色'):
                self.source = '绿色夹线候选，经人工调整'
        else:
            self.points.append((x,y))
        self.update_points()

    def update_points(self):
        self.line.set_data([p[0] for p in self.points], [p[1] for p in self.points])
        if len(self.points) == 2:
            self.info.set(f'两点相距 {math.dist(*self.points):.1f} px。请核对实际夹绳点；点击可移动较近端点。')
        else:
            hint = '也可预览绿色夹线候选。' if self.hints else '未找到明确的绿色夹线，请手动选点。'
            self.info.set(f'当前帧 {self.time_s:.3f} s，已选 {len(self.points)}/2 点。可用放大镜查看细节，关闭放大镜后点选。'+hint)
        self.canvas.draw_idle()

    def apply(self):
        try:
            distance = None if self.mode.get() == '只校正轴向' else float(self.length.get())
            ref = Reference(tuple(self.points), self.time_s, self.source, distance,
                            self.unit.get() if distance is not None else '')
        except ValueError:
            return messagebox.showerror('标定未完成', '请选择两个不同的点；定标时还需填写大于零的有限距离。', parent=self)
        self.result = self.mode.get(), ref
        self.destroy()
