"""Tk desktop application. All UI updates stay on the main thread."""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import traceback

import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import rcParams
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RangeSlider, RectangleSelector

from .tracking import TrackingConfig, TrackResult, process_video, read_first_frame, read_frame_at_seconds
from .analysis import choose_window, transform, estimate_phase, choose_phase_window, rotate_coordinates, window_amplitudes
from .vision_api import VisionSettings, locate_ball, endpoint
from .vision_dialog import VisionConfigDialog
from .calibration import ReferenceDialog
from .simulation_ui import SimulationWindow
from .resonance_ui import ResonanceWindow


class SelectionDialog(tk.Toplevel):
    def __init__(self, parent, path, config, ai_point=None):
        super().__init__(parent)
        self.title('限定识别区域 / 指定小球')
        self.geometry(f'920x{min(720,self.winfo_screenheight()-100)}')
        self.result = None
        self.roi, self.seed = config.roi, config.seed
        self.frame, actual_start = read_frame_at_seconds(path, config.start_seconds)
        h, w = self.frame.shape[:2]
        ttk.Label(self, text=f'当前分析起点帧：{actual_start:.3f} 秒。单击彩色贴纸中心，再按“应用”。\n可拖框包含球的全部运动范围，不要只框球体；无法判断时先不要猜。\n每个视频需分别选点。点击“清除”恢复全画面自动识别。').pack(padx=12, pady=10)
        fig = Figure(figsize=(9, 5), dpi=100)
        self.ax = fig.add_subplot(111)
        self.ax.imshow(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.set_title(Path(path).name)
        if ai_point:
            from matplotlib.patches import Rectangle
            x,y,bw,bh = ai_point.bbox
            self.ax.add_patch(Rectangle((x,y),bw,bh,fill=False,edgecolor='#22c55e',linewidth=2))
            self.ax.set_title(f'AI 球体框（不是运动区域）· 自报分数 {ai_point.confidence:.2f}，请检查红色球心')
        self.canvas = FigureCanvasTkAgg(fig, self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.selector = RectangleSelector(self.ax, self.rectangle, useblit=True,
                                          button=[1], minspanx=8, minspany=8,
                                          spancoords='pixels', interactive=True)
        if self.roi:
            x, y, rw, rh = self.roi
            self.selector.extents = (x, x+rw, y, y+rh)
        self.dot, = self.ax.plot([], [], 'r+', ms=18, mew=2)
        if self.seed:
            self.dot.set_data([self.seed[0]], [self.seed[1]])
        self.press = None
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        bar = ttk.Frame(self)
        bar.pack(side='bottom', fill='x', pady=10, before=self.canvas.get_tk_widget())
        ttk.Button(bar, text='清除区域与目标', command=self.clear).pack(side='left', padx=12)
        ttk.Button(bar, text='应用', command=self.apply).pack(side='right', padx=12)
        ttk.Button(bar, text='取消', command=self.destroy).pack(side='right')
        self.transient(parent)
        self.grab_set()

    def rectangle(self, a, b):
        if None not in (a.xdata, a.ydata, b.xdata, b.ydata):
            x1, x2 = sorted([a.xdata, b.xdata])
            y1, y2 = sorted([a.ydata, b.ydata])
            if x2-x1 >= 5 and y2-y1 >= 5:
                self.roi = (int(x1), int(y1), int(x2-x1), int(y2-y1))

    def on_press(self, e):
        if e.inaxes == self.ax and e.button == 1:
            self.press = (e.x, e.y)

    def on_release(self, e):
        if self.press and e.inaxes == self.ax and e.xdata is not None:
            if np.hypot(e.x-self.press[0], e.y-self.press[1]) < 5:
                self.seed = (float(e.xdata), float(e.ydata))
                self.dot.set_data([e.xdata], [e.ydata])
                # RectangleSelector also consumes clicks. Restore the saved
                # region so picking the ball cannot invisibly clear the box.
                if self.roi:
                    x, y, w, h = self.roi
                    self.selector.extents = (x, x+w, y, y+h)
                    self.selector.set_visible(True)
                self.canvas.draw_idle()
        self.press = None

    def clear(self):
        self.roi = self.seed = None
        self.selector.clear()
        self.dot.set_data([], [])
        self.canvas.draw_idle()

    def apply(self):
        if self.roi and self.seed:
            x, y, w, h = self.roi
            if not (x <= self.seed[0] <= x+w and y <= self.seed[1] <= y+h):
                messagebox.showwarning('目标在区域外', '请把目标小球包含在识别区域内。', parent=self)
                return
        self.result = (self.roi, self.seed)
        self.destroy()


class TrackPreview(tk.Toplevel):
    """Scrub decoded frames with original-pixel tracking overlay for verification."""
    def __init__(self, parent, result):
        super().__init__(parent)
        self.title('视频核对 · 绿色圆圈为识别位置')
        self.geometry(f'760x{min(820,self.winfo_screenheight()-100)}')
        self.columnconfigure(0,weight=1)
        self.rowconfigure(1,weight=1)
        self.result_data = result
        self.cap = cv2.VideoCapture(result.source)
        self.pending = None
        self.photo = None
        self.info = tk.StringVar()
        ttk.Label(self, text='拖动下方时间条核对跟踪。绿色圆圈=识别位置；无圈=该帧跟踪缺失。').grid(row=0,column=0,pady=8)
        self.image_label = ttk.Label(self, anchor='center')
        self.image_label.grid(row=1,column=0,sticky='nsew')
        ttk.Label(self, textvariable=self.info).grid(row=2,column=0,pady=5)
        self.position = tk.DoubleVar(value=0)
        ttk.Scale(self, from_=0, to=len(result.time)-1, variable=self.position, command=self.schedule).grid(row=3,column=0,sticky='ew',padx=20,pady=15)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.pending = self.after(100, self.show_frame)

    def schedule(self, _value):
        if self.pending:
            self.after_cancel(self.pending)
        self.pending = self.after(100, self.show_frame)

    def show_frame(self):
        self.pending = None
        from PIL import Image, ImageTk
        r = self.result_data
        i = int(round(self.position.get()))
        index = int(round(r.time[i] * r.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            self.info.set('此帧读取失败，尝试邻近时间。')
            return
        if np.isfinite(r.x[i]) and np.isfinite(r.y[i]):
            center = (int(round(r.x[i])), int(round(r.y[i])))
            cv2.circle(frame, center, max(12, round(r.width/70)), (0,255,70), 3)
            cv2.drawMarker(frame, center, (0,255,70), cv2.MARKER_CROSS, 18, 2)
        w, h = max(200,self.image_label.winfo_width()), max(200,self.image_label.winfo_height())
        scale = min(w/frame.shape[1], h/frame.shape[0], 1.)
        view = cv2.resize(frame,(max(1,round(frame.shape[1]*scale)),max(1,round(frame.shape[0]*scale))))
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view,cv2.COLOR_BGR2RGB)))
        self.image_label.configure(image=self.photo)
        self.info.set(f't={r.time[i]:.3f} s | 帧号 {index} | 启发式置信分数 {r.confidence[i]:.2f}')

    def close(self):
        if self.pending:
            self.after_cancel(self.pending)
        self.cap.release()
        self.destroy()


def tracking_strategy_text(result, config):
    """Describe the actual processing route, never as an accuracy guarantee."""
    strategy = getattr(result, 'tracking_strategy', 'unknown')
    labels = {
        'auto_hue': '自动定位彩贴并启用色相约束',
        'seeded_hue': '手动起始帧点启用色相约束',
        'seeded_template': '手动起始帧点使用外观模板，未启用色相约束',
        'generic': '通用前景跟踪，未启用色相约束',
        'unknown': '旧结果：未记录实际策略',
    }
    text = labels.get(strategy, f'未知策略 {strategy}')
    if strategy == 'generic' and config.mode == 'auto' and config.seed is None:
        text += '；未能自动建立彩贴颜色模型，建议手动点选彩贴中心后重新分析'
    elif strategy == 'seeded_template' and config.mode in ('auto', 'color'):
        text += '；若球有彩贴，检查点击是否落在彩色贴纸中心'
    ambiguous = getattr(result, 'ambiguous_samples', 0)
    if ambiguous:
        text += f'；全段有 {ambiguous} 个采样点因目标身份存疑而留空，请核对缺口并按需重新选点'
    return text + '；请用视频核对，策略并非准确率'


class BallLab(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('小球轨迹实验室 · BallLab · 相位与坐标轴')
        self.geometry(f'{min(1380,self.winfo_screenwidth()-60)}x{min(920,self.winfo_screenheight()-100)}')
        self.minsize(1100, 640)
        self.configure(bg='#f3f5f9')
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('TButton', padding=(9, 5))
        style.configure('Treeview', rowheight=28)
        self.paths = []
        self.configs = {}
        self.results = {}
        self.result_configs = {}
        self.windows = {}
        self.choices = {}
        self.rotations = {}
        self.axis_references = {}
        self.length_references = {}
        self.scan_metadata = {}
        self.resonance_window = None
        self.current = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.running = False
        self.ai_busy = False
        # Request status, pending selection provenance, and result provenance are
        # separate: a later edit or failed analysis must not rewrite old results.
        self.ai_states = {}
        self.seed_sources = {}
        self.analysis_seed_sources = {}
        self.result_seed_sources = {}
        self.vision_settings = VisionSettings()
        self.redraw_id = None
        self.mode = tk.StringVar(value='自动运动')
        self.step = tk.StringVar(value='1')
        self.size = tk.StringVar(value='960')
        self.scale = tk.StringVar(value='1')
        self.unit = tk.StringVar(value='px')
        self.status = tk.StringVar(value='添加视频 → 开始自动分析 → 视频核对；定位失败时逐个指定起始帧彩色贴纸中心。')
        self.target_status = tk.StringVar(value='尚未选中视频；请逐段核对自动定位结果。')
        self.ai_status = tk.StringVar(value='AI 起始帧：未调用；后续跟踪在本地执行。')
        self.detail = tk.StringVar(value='尚未分析视频')
        self.start_text, self.end_text = tk.StringVar(), tk.StringVar()
        self.trim_text = tk.StringVar(value='0')
        self.phase_target_text = tk.StringVar(value='0')
        self.phase_duration_text = tk.StringVar(value='5')
        self.rotation_text = tk.StringVar(value='0')
        self.phase_info = tk.StringVar(value='相位：未计算；基于原始测量的单频模型。')
        self.flags = {k: tk.BooleanVar(value=v) for k, v in {
            'components': False, 'normalize': False, 'smooth': False,
            'color': False, 'center': True, 'equal': True}.items()}
        self.build_ui()
        self.after(100, self.drain)
        self.protocol('WM_DELETE_WINDOW', self.close)

    def build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill='x')
        ttk.Label(top, text='小球轨迹实验室', font=('Microsoft YaHei', 19, 'bold')).pack(side='left')
        ttk.Label(top, text='  视频 → 坐标 → 李萨如图', foreground='#526176').pack(side='left', padx=15)
        ttk.Button(top, text='使用说明', command=self.help).pack(side='right')
        ttk.Button(top, text='三维模拟器', command=self.open_simulation).pack(side='right', padx=8)
        style = ttk.Style(self)
        style.configure('Report.TButton', foreground='white', background='#1557a6', font=('Microsoft YaHei', 10, 'bold'))
        style.map('Report.TButton', background=[('active', '#104687')])
        ttk.Button(top, text='闭合与锁相分析', style='Report.TButton', command=self.open_resonance).pack(side='right')
        body = ttk.Panedwindow(self, orient='horizontal')
        body.pack(fill='both', expand=True, padx=10)
        left_shell, right = ttk.Frame(body), ttk.Frame(body, padding=8)
        body.add(left_shell, weight=0)
        body.add(right, weight=1)
        self.sidebar_canvas = tk.Canvas(left_shell, width=365, highlightthickness=0, bg='#f3f5f9')
        sidebar_scroll = ttk.Scrollbar(left_shell, orient='vertical', command=self.sidebar_canvas.yview)
        sidebar_scroll.pack(side='right', fill='y')
        self.sidebar_canvas.pack(side='left', fill='both', expand=True)
        self.sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        left = ttk.Frame(self.sidebar_canvas, padding=8)
        sidebar_window = self.sidebar_canvas.create_window((0,0),window=left,anchor='nw')
        left.bind('<Configure>',lambda _e:self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox('all')))
        self.sidebar_canvas.bind('<Configure>',lambda e:self.sidebar_canvas.itemconfigure(sidebar_window,width=e.width))
        right.columnconfigure(0,weight=1)
        right.rowconfigure(1,weight=1)
        buttons = ttk.Frame(left)
        buttons.pack(fill='x')
        ttk.Button(buttons, text='＋ 添加视频', command=self.add_files).pack(side='left')
        ttk.Button(buttons, text='添加文件夹', command=self.add_folder).pack(side='left', padx=5)
        self.tree = ttk.Treeview(left, columns=('state',), show='tree headings', height=6, selectmode='extended')
        self.tree.heading('#0', text='视频（可多选）')
        self.tree.heading('state', text='状态')
        self.tree.column('#0', width=190, minwidth=100)
        self.tree.column('state', width=85, minwidth=65)
        self.tree.pack(fill='both', expand=True, pady=8)
        self.tree.bind('<<TreeviewSelect>>', self.select_video)
        row = ttk.Frame(left)
        row.pack(fill='x')
        ttk.Button(row, text='移除选中', command=self.remove).pack(side='left')
        ttk.Button(row, text='框选区域 / 小球', command=self.select_roi).pack(side='left', padx=5)
        ttk.Label(left, textvariable=self.target_status, wraplength=330, foreground='#9a3412', justify='left').pack(fill='x', pady=(6,0))
        ttk.Button(left, text='视频核对：拖动查看小球识别位置', command=self.preview_track).pack(fill='x', pady=(8,0))
        ai_bar = ttk.Frame(left)
        ai_bar.pack(fill='x',pady=(8,0))
        ttk.Button(ai_bar,text='AI 接口设置',command=self.configure_vision).pack(side='left')
        ttk.Button(ai_bar,text='AI 标点 / 测试连接',command=self.ai_locate).pack(side='left',padx=5)
        ttk.Label(left, textvariable=self.ai_status, wraplength=330, justify='left', foreground='#334155').pack(fill='x', pady=(3, 0))
        settings = ttk.LabelFrame(left, text='跟踪设置（下次分析生效）', padding=10)
        settings.pack(fill='x', pady=12)
        ttk.Label(settings, text='目标类型').grid(row=0, column=0, sticky='w')
        ttk.Combobox(settings, textvariable=self.mode, values=['自动运动', '深色小球', '亮色小球', '彩色小球'], state='readonly', width=15).grid(row=0, column=1, pady=4)
        ttk.Label(settings, text='每 N 帧采样').grid(row=1, column=0, sticky='w')
        ttk.Spinbox(settings, from_=1, to=30, textvariable=self.step, width=15).grid(row=1, column=1, pady=4)
        ttk.Label(settings, text='处理最长边').grid(row=2, column=0, sticky='w')
        ttk.Combobox(settings, textvariable=self.size, values=['640','960','1280','1920'], width=15).grid(row=2, column=1, pady=4)
        ttk.Label(settings, text='去头起始秒数').grid(row=3, column=0, sticky='w')
        trim_row = ttk.Frame(settings); trim_row.grid(row=3, column=1, sticky='w')
        ttk.Entry(trim_row, textvariable=self.trim_text, width=8).pack(side='left')
        ttk.Button(trim_row, text='应用到选中视频', command=self.apply_trim).pack(side='left', padx=3)
        ttk.Label(settings, text='先设置去头，再在起点帧选点；各视频独立设置。\n默认尝试自动定位彩贴，结果须视频核对。\n采样间隔过大可能漏跟或混叠。', foreground='#64748b', wraplength=310, justify='left').grid(row=4, column=0, columnspan=2, pady=7, sticky='w')
        runbar = ttk.Frame(left)
        runbar.pack(fill='x', before=settings, pady=(8,0))
        ttk.Button(runbar, text='开始 / 重新分析全部', command=self.start).pack(side='left')
        ttk.Button(runbar, text='停止', command=self.stop.set).pack(side='right')
        self.progress = ttk.Progressbar(left, mode='determinate')
        self.progress.pack(fill='x', pady=10, before=settings)
        exporting = ttk.LabelFrame(left, text='导出与标定', padding=10)
        exporting.pack(fill='x')
        r = ttk.Frame(exporting)
        r.pack(fill='x')
        ttk.Label(r, text='像素 / 单位').pack(side='left')
        ttk.Entry(r, textvariable=self.scale, width=8).pack(side='left', padx=5)
        ttk.Entry(r, textvariable=self.unit, width=6).pack(side='left')
        ttk.Button(r, text='应用', command=self.redraw).pack(side='left', padx=3)
        ttk.Label(exporting, text='上方为未做两点定标时的通用比例。', foreground='#64748b').pack(anchor='w', pady=3)
        ttk.Button(exporting, text='在视频上点两点：校轴 / 长度标定', command=self.calibrate_video).pack(fill='x')
        self.reference_status = tk.StringVar(value='选中视频后可标定。')
        ttk.Label(exporting, textvariable=self.reference_status, wraplength=310).pack(anchor='w')
        ttk.Button(exporting, text='清除此视频的两点标定', command=self.clear_reference).pack(anchor='w', pady=3)
        ttk.Button(exporting, text='导出当前图 / CSV / 参数', command=self.export_current).pack(fill='x', pady=3)
        ttk.Button(exporting, text='批量导出已完成视频', command=self.export_all).pack(fill='x', pady=3)
        toggles = ttk.Frame(right)
        toggles.grid(row=0,column=0,sticky='ew')
        for index, (name, text) in enumerate([('components','显示 x(t)、y(t)'),('normalize','振幅归一化'),('smooth','5 点平滑'),('color','时间着色'),('center','坐标居中'),('equal','等比例坐标')]):
            ttk.Checkbutton(toggles, text=text, variable=self.flags[name], command=self.redraw).grid(row=index//3,column=index%3,sticky='w',padx=3)
        self.fig = Figure(figsize=(8.3, 5.5), dpi=100, facecolor='white')
        self.canvas = FigureCanvasTkAgg(self.fig, right)
        self.canvas.get_tk_widget().configure(height=300,width=600)
        self.canvas.get_tk_widget().grid(row=1,column=0,sticky='nsew',pady=(8,0))
        toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        toolbar.grid(row=2,column=0,sticky='ew')
        toolbar.update()
        self.range_fig = Figure(figsize=(8, .85), dpi=100, facecolor='#f5f7fa')
        self.range_canvas = FigureCanvasTkAgg(self.range_fig, right)
        self.range_canvas.get_tk_widget().grid(row=3,column=0,sticky='ew')
        self.slider = None
        bottom = ttk.Frame(right)
        bottom.grid(row=4,column=0,sticky='ew',pady=6)
        ttk.Label(bottom, text='时间窗口 / 秒  起点').pack(side='left')
        ttk.Entry(bottom, textvariable=self.start_text, width=9).pack(side='left', padx=5)
        ttk.Label(bottom, text='终点').pack(side='left')
        ttk.Entry(bottom, textvariable=self.end_text, width=9).pack(side='left', padx=5)
        ttk.Button(bottom, text='应用时间', command=self.apply_times).pack(side='left')
        ttk.Button(bottom, text='自动配平', command=self.auto_window).pack(side='left', padx=5)
        ttk.Button(bottom, text='全时段', command=self.full_window).pack(side='left')
        phase_bar = ttk.Frame(right); phase_bar.grid(row=5,column=0,sticky='ew')
        ttk.Label(phase_bar, text='轴逆时针角度°').pack(side='left')
        ttk.Entry(phase_bar, textvariable=self.rotation_text, width=6).pack(side='left')
        ttk.Button(phase_bar, text='应用旋转', command=self.apply_rotation).pack(side='left', padx=3)
        ttk.Button(phase_bar, text='计算相位', command=self.show_phase).pack(side='left', padx=3)
        ttk.Label(phase_bar, text='目标差/π').pack(side='left')
        ttk.Entry(phase_bar, textvariable=self.phase_target_text, width=6).pack(side='left')
        ttk.Label(phase_bar, text='窗口秒').pack(side='left')
        ttk.Entry(phase_bar, textvariable=self.phase_duration_text, width=6).pack(side='left')
        ttk.Button(phase_bar, text='按相位选窗', command=self.select_phase_window).pack(side='left', padx=3)
        ttk.Label(right, textvariable=self.phase_info, wraplength=850, foreground='#475569').grid(row=6,column=0,sticky='ew')
        detail_label = ttk.Label(right, textvariable=self.detail, wraplength=650, foreground='#475569')
        detail_label.grid(row=7,column=0,sticky='ew',pady=5)
        right.bind('<Configure>',lambda e:detail_label.configure(wraplength=max(300,e.width-24)))
        ttk.Label(self, textvariable=self.status, padding=10, relief='sunken', anchor='w').pack(side='bottom',fill='x',pady=(8,0),before=body)
        self.empty_plot()

    def empty_plot(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(.5, .54, '导入视频，开始探索小球运动', ha='center', va='center', transform=ax.transAxes, fontsize=17, color='#526176')
        ax.text(.5, .43, '支持批量 · 拖动选窗 · 共同周期 · 数据与图片导出', ha='center', transform=ax.transAxes, color='#64748b')
        ax.set_axis_off()
        self.canvas.draw_idle()

    def add_paths(self, paths):
        if self.running:
            return messagebox.showinfo('正在分析', '请先停止分析，再修改队列。')
        for p in paths:
            p = str(Path(p).resolve())
            if p not in self.paths:
                self.paths.append(p)
                self.configs[p] = TrackingConfig()
                self.tree.insert('', 'end', iid=str(len(self.paths)-1), text=Path(p).name, values=('待分析',))
        if self.paths and not self.tree.selection():
            self.tree.selection_set('0')
        self.status.set(f'队列中有 {len(self.paths)} 个视频。可先选中视频，框选全部运动区域并单击球心。')

    def add_files(self):
        self.add_paths(filedialog.askopenfilenames(title='选择视频（可多选）', filetypes=[('视频', '*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.webm'), ('所有文件', '*.*')]))

    def add_folder(self):
        folder = filedialog.askdirectory(title='选择视频文件夹（不递归子目录）')
        if folder:
            self.add_paths(sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.mp4','.avi','.mov','.mkv','.m4v','.wmv','.webm'}))

    def selected_path(self):
        selection = self.tree.selection()
        return self.paths[int(selection[0])] if selection else None

    def update_target_status(self):
        path = self.selected_path()
        if not path:
            self.target_status.set('尚未选中视频；每段视频都需单独检查球心。')
            return
        cfg = self.configs[path]
        if cfg.seed is None:
            seed = '未手选起始帧点（自动定位待确认）'
        else:
            seed = f'已指定起始帧点 ({cfg.seed[0]:.0f}, {cfg.seed[1]:.0f})'
        region = '已限定运动范围' if cfg.roi else '全画面'
        pending = ''
        if path in self.result_configs and (cfg.seed != self.result_configs[path].seed or cfg.roi != self.result_configs[path].roi or cfg.start_seconds != self.result_configs[path].start_seconds):
            pending = '；选点、区域或去头已变，当前结果仍为旧设置，需重新分析'
        self.target_status.set(f'{Path(path).name}：{seed}；{region}{pending}')

    def update_ai_status(self):
        path = self.selected_path()
        state = self.ai_states.get(path, '未调用') if path else '未调用'
        source = self.seed_sources.get(path, '自动') if path else '自动'
        self.ai_status.set(f'AI 起始帧：{state}；下次选点来源：{source}。后续逐帧跟踪在本地执行。')

    def set_ai_state(self, path, state):
        # Do not recreate state for a video removed while its request was running.
        if path in self.configs:
            self.ai_states[path] = state
            if self.selected_path() == path:
                self.update_ai_status()

    def remove(self):
        if self.running:
            return
        removed = {self.paths[int(i)] for i in self.tree.selection()}
        keep = [p for p in self.paths if p not in removed]
        for p in removed:
            for d in (self.configs, self.results, self.result_configs, self.windows, self.choices, self.rotations,
                      self.axis_references, self.length_references, self.scan_metadata,
                      self.ai_states, self.seed_sources, self.analysis_seed_sources, self.result_seed_sources):
                d.pop(p, None)
        self.tree.delete(*self.tree.get_children())
        self.paths = keep
        for i, p in enumerate(keep):
            self.tree.insert('', 'end', iid=str(i), text=Path(p).name, values=('已完成' if p in self.results else '待分析',))
        self.current = None
        self.reference_status.set('选中视频后可标定。')
        self.empty_plot()
        self.update_target_status()
        self.update_ai_status()

    def configure_vision(self):
        dialog = VisionConfigDialog(self,self.vision_settings)
        self.wait_window(dialog)
        if dialog.result:
            self.vision_settings = dialog.result
            self.status.set('AI 配置仅保存在本次运行内存中，尚未发送视频帧。')

    def ai_locate(self):
        if self.running or self.ai_busy:
            return messagebox.showinfo('请稍候','请等待分析或当前 AI 请求结束。')
        path = self.selected_path()
        if not path:
            return messagebox.showinfo('请选择视频','先添加并选中一个视频。')
        try:
            url = endpoint(self.vision_settings)
        except ValueError:
            self.configure_vision()
            try:
                url = endpoint(self.vision_settings)
            except ValueError:
                return
        from urllib.parse import urlsplit
        host = urlsplit(url).hostname
        start_seconds = self.configs[path].start_seconds
        if not messagebox.askyesno('确认发送视频起始帧',f'将把 {Path(path).name} 去头后、从 {start_seconds:g} 秒起的首个分析帧（1张图，不含音频）发送到：\n{host}\n模型：{self.vision_settings.model}\n\n可能产生费用；第三方会收到画面内容。继续？'):
            self.set_ai_state(path, '已取消上传（未发送）')
            return
        self.set_ai_state(path, '上传分析起始帧中')
        self.ai_busy = True
        self.status.set('AI 正在定位分析起始帧小球；不会自动重试或上传整段视频。')
        settings = self.vision_settings
        def work():
            try:
                frame, _ = read_frame_at_seconds(path, start_seconds)
                point = locate_ball(frame,settings)
                self.events.put(('ai_result',path,point))
            except Exception:
                # Provider or networking exceptions may contain credentials or
                # response bodies. Never forward raw exception text to the UI.
                self.events.put(('ai_error', path))
        threading.Thread(target=work,daemon=True).start()

    def accept_ai_point(self,path,point):
        if path not in self.configs:
            return
        # Do not reuse an obsolete ROI that excludes a newly located target.
        cfg = self.configs[path]
        roi = cfg.roi
        if roi:
            x,y,w,h = roi
            if not (x<=point.center[0]<=x+w and y<=point.center[1]<=y+h):
                roi = None
        candidate = replace(cfg,seed=point.center,roi=roi)
        self.set_ai_state(path, '已返回，等待人工确认')
        dialog = SelectionDialog(self,path,candidate,ai_point=point)
        self.wait_window(dialog)
        if dialog.result is not None:
            roi,seed = dialog.result
            self.configs[path] = replace(cfg,roi=roi,seed=seed)
            if seed is None:
                self.seed_sources[path] = '自动'
                self.set_ai_state(path, '已清除选点')
            else:
                self.seed_sources[path] = 'AI 起始帧（人工确认或修正）'
                self.set_ai_state(path, '已应用于下次分析')
            self.update_target_status()
            self.status.set('选点已应用于下次分析；后续追踪在本地执行，请视频核对。')
        else:
            self.set_ai_state(path, '已取消确认（原选点保留）')
            self.status.set('已取消 AI 标点；原配置未改动。')

    def apply_trim(self):
        if self.running or self.ai_busy:
            return messagebox.showinfo('请稍候', '请等待分析或 AI 请求结束。')
        path = self.selected_path()
        if not path:
            return messagebox.showinfo('选择视频', '请先选中需要去头的视频。')
        try:
            seconds = float(self.trim_text.get())
            if not np.isfinite(seconds) or seconds < 0:
                raise ValueError('去头秒数必须是非负有限数。')
            _, actual = read_frame_at_seconds(path, seconds)
        except (ValueError, OSError) as exc:
            return messagebox.showerror('去头设置无效', str(exc))
        cfg = self.configs[path]
        changed = seconds != cfg.start_seconds
        if changed:
            self.configs[path] = replace(cfg, start_seconds=seconds, seed=None)
            self.seed_sources[path] = '自动'
            self.set_ai_state(path, '起点已变（旧选点已清除）')
        self.trim_text.set(f'{seconds:g}')
        self.update_target_status()
        self.update_ai_status()
        note = '旧球心已清除，需重新分析。' if changed else '设置未变化。'
        self.status.set(f'去头已设置：请求 {seconds:g} 秒，实际起点帧 {actual:.4f} 秒；{note}')

    def preview_track(self):
        if not self.current:
            return messagebox.showinfo('暂无结果', '请先分析并选中一个视频。')
        try:
            TrackPreview(self, self.results[self.current])
        except Exception as exc:
            messagebox.showerror('无法核对视频', str(exc))

    def select_roi(self):
        if self.running or self.ai_busy:
            return messagebox.showinfo('请稍候', '请先完成分析或 AI 标点，再修改目标。')
        path = self.selected_path()
        if not path:
            return messagebox.showinfo('选择视频', '请先添加并选中一个视频。')
        try:
            dialog = SelectionDialog(self, path, self.configs[path])
            self.wait_window(dialog)
            if dialog.result is not None:
                roi, seed = dialog.result
                self.configs[path] = replace(self.configs[path], roi=roi, seed=seed)
                self.seed_sources[path] = '手动选点' if seed is not None else '自动'
                self.update_ai_status()
                self.update_target_status()
                self.status.set(f'{Path(path).name}：区域 {roi or "全画面"}，球心 {seed or "自动"}；重新分析后生效。')
        except Exception as exc:
            messagebox.showerror('无法读取视频', str(exc))

    def select_video(self, _event=None):
        path = self.selected_path()
        self.update_target_status()
        self.update_ai_status()
        if path:
            self.trim_text.set(f'{self.configs[path].start_seconds:g}')
            self.rotation_text.set(f'{self.rotations.get(path, 0.):g}')
            self.update_reference_status(path)
            self.phase_info.set('相位：未计算；点击“计算相位”，使用当前窗口拟合。')
        if path in self.results:
            self.current = path
            self.install_slider()
            self.redraw()
        elif path:
            self.current = None
            self.empty_plot()
            self.detail.set(f'{Path(path).name}：等待分析。')

    def start(self):
        if self.running or not self.paths:
            return
        if self.ai_busy:
            return messagebox.showinfo('等待 AI','请先完成 AI 标点确认，再开始分析。')
        try:
            step, size = int(self.step.get()), int(self.size.get())
            if not 1 <= step <= 30 or not 160 <= size <= 7680:
                raise ValueError()
        except ValueError:
            return messagebox.showerror('设置无效', '采样间隔应为 1–30 的整数，处理最长边应为 160–7680。')
        mode = {'自动运动':'auto','深色小球':'dark','亮色小球':'bright','彩色小球':'color'}[self.mode.get()]
        unseeded = [p for p in self.paths if self.configs[p].seed is None]
        if mode == 'color' and unseeded:
            return messagebox.showwarning('请指定颜色目标', '彩色模式需要先为每个视频单击小球中心。')
        configs = {p: replace(self.configs[p], mode=mode, sample_step=step, max_width=size) for p in self.paths}
        self.configs.update(configs)
        # Snapshot provenance for this run; later edits cannot rewrite results.
        self.analysis_seed_sources = {p: self.seed_sources.get(p, '手动选点' if configs[p].seed is not None else '自动') for p in self.paths}
        self.running = True
        self.stop.clear()
        self.progress['value'] = 0
        self.status.set('分析中；界面可继续选窗、查看之前的结果。停止后保留已完成的视频。')
        for i in range(len(self.paths)):
            self.tree.set(str(i), 'state', '排队中')
        threading.Thread(target=self.worker, args=(list(self.paths), configs), daemon=True).start()

    def worker(self, paths, configs):
        try:
            for i, p in enumerate(paths):
                if self.stop.is_set():
                    break
                self.events.put(('state', i, '分析中'))
                def progress(fraction, message, index=i):
                    self.events.put(('progress', (index + fraction) / len(paths) * 100, message))
                try:
                    result = process_video(p, configs[p], progress=progress, cancel=self.stop.is_set)
                    valid = np.isfinite(result.x) & np.isfinite(result.y)
                    if valid.sum() < 12:
                        raise ValueError('有效跟踪少于 12 帧。请逐个选中视频，在“框选区域 / 小球”单击起始帧彩色贴纸中心并应用，再重新分析；检查运动范围和处理分辨率。')
                    choice = choose_window(result.time, result.x, result.y)
                    self.events.put(('result', i, p, result, choice, configs[p]))
                except InterruptedError:
                    self.events.put(('state', i, '已停止'))
                    break
                except Exception as exc:
                    self.events.put(('error', i, p, str(exc)))
        finally:
            self.events.put(('done', self.stop.is_set()))

    def drain(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == 'ai_result':
                    try:
                        self.accept_ai_point(event[1],event[2])
                    except Exception:
                        self.set_ai_state(event[1], '预览失败')
                        messagebox.showerror('AI 结果预览失败', '无法显示结果；原设置未更改。')
                    finally:
                        self.ai_busy = False
                elif kind == 'ai_error':
                    self.ai_busy = False
                    self.set_ai_state(event[1], '请求失败（原选点保留）')
                    self.status.set('AI 标点失败，原设置未更改。')
                    messagebox.showerror('AI 标点失败', '请求未成功，请检查服务配置、模型和网络。为保护凭据，不显示服务错误正文。')
                elif kind == 'progress':
                    self.progress['value'] = event[1]
                    self.status.set(event[2])
                elif kind == 'state':
                    self.tree.set(str(event[1]), 'state', event[2])
                elif kind == 'result':
                    _, i, p, result, choice, used_config = event
                    if self.rotations.get(p, 0.):
                        rx, ry = rotate_coordinates(result.x, -result.y, self.rotations[p])
                        choice = choose_window(result.time, rx, ry)
                    self.results[p], self.choices[p] = result, choice
                    self.result_configs[p] = replace(used_config)
                    self.result_seed_sources[p] = self.analysis_seed_sources.get(p, '未知')
                    self.windows[p] = (choice.start, choice.end)
                    rate = np.mean(np.isfinite(result.x) & np.isfinite(result.y))
                    strategy = getattr(result, 'tracking_strategy', 'unknown')
                    needs_seed = strategy == 'generic' and used_config.mode == 'auto' and used_config.seed is None
                    state = '需选点' if needs_seed else '完成'
                    if result.ambiguous_samples:
                        state = '需核对/选点'
                    self.tree.set(str(i), 'state', f'{state} {rate:.0%}')
                    if self.selected_path() == p or self.current is None:
                        self.tree.selection_set(str(i))
                        self.current = p
                        self.install_slider()
                        self.redraw()
                    self.update_target_status()
                elif kind == 'error':
                    _, i, p, error = event
                    retained = p in self.results
                    self.tree.set(str(i), 'state', '失败(保留旧)' if retained else '失败')
                    self.status.set(f'{Path(p).name}：{error}' + ('；当前仍保留旧结果。' if retained else ''))
                    messagebox.showwarning('视频处理失败（其他视频将继续）', f'{Path(p).name}\n{error}' + ('\n\n先前结果仍保留，导出会导出旧结果。' if retained else ''))
                elif kind == 'done':
                    self.running = False
                    if not event[1]:
                        self.progress['value'] = 100
                    for i in self.tree.get_children():
                        if self.tree.set(i, 'state') == '排队中':
                            self.tree.set(i, 'state', '未处理')
                    self.status.set(('已停止。' if event[1] else '批量处理结束。') + '请检查轨迹和有效率；缺失帧不连线，不自动补造轨迹。')
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self.drain)

    def install_slider(self):
        if self.slider:
            self.slider.disconnect_events()
        self.range_fig.clear()
        r = self.results[self.current]
        ax = self.range_fig.add_axes([.08, .36, .84, .35])
        a, b = self.windows[self.current]
        dt = 1/r.fps if r.fps > 0 else .01
        self.slider = RangeSlider(ax, '截取', float(r.time[0]), float(r.time[-1]), valinit=(a,b), valstep=None, valfmt='%.2f s', color='#3b82f6')
        self.slider.on_changed(self.slider_changed)
        self.range_canvas.draw_idle()
        self.start_text.set(f'{a:.4f}')
        self.end_text.set(f'{b:.4f}')

    def slider_changed(self, values):
        if self.current and not getattr(self, '_snapping_slider', False):
            t = self.results[self.current].time
            ids = [int(np.argmin(np.abs(t-v))) for v in values]
            if ids[1] <= ids[0]:
                ids[0] = min(ids[0], len(t)-2)
                ids[1] = ids[0]+1
            snapped = (float(t[ids[0]]), float(t[ids[1]]))
            self._snapping_slider = True
            try:
                self.slider.set_val(snapped)
            finally:
                self._snapping_slider = False
            previous = self.windows[self.current]
            self.windows[self.current] = snapped
            if previous != snapped and hasattr(self, 'phase_info'):
                self.phase_info.set('时间窗口已改变；相位需重新计算。')
            self.start_text.set(f'{snapped[0]:.4f}')
            self.end_text.set(f'{snapped[1]:.4f}')
            if self.redraw_id:
                self.after_cancel(self.redraw_id)
            self.redraw_id = self.after(60, self.redraw)

    def apply_times(self):
        if not self.current:
            return
        try:
            a, b = float(self.start_text.get()), float(self.end_text.get())
            t = self.results[self.current].time
            if not np.isfinite([a,b]).all() or not t[0] <= a < b <= t[-1]+1e-4:
                raise ValueError()
            self.slider.set_val((a, min(b, t[-1])))
        except ValueError:
            messagebox.showerror('时间无效', '起点须小于终点，且都在视频范围内。')

    def auto_window(self):
        if self.current:
            c = self.choices[self.current]
            if not c.automatic:
                messagebox.showinfo('无法自动选窗', c.note + '\n当前手动窗口保持不变。')
                return
            self.slider.set_val((c.start, c.end))

    def full_window(self):
        if self.current:
            t = self.results[self.current].time
            self.slider.set_val((float(t[0]), float(t[-1])))

    def update_reference_status(self, path):
        length = self.length_references.get(path)
        axis = '夹点/两点轴' if path in self.axis_references else '当前轴'
        scale = f'{length.span:.1f} px = {length.distance:g} {length.unit}' if length else '使用通用比例'
        self.reference_status.set(f'{axis} {self.rotations.get(path, 0.):.2f}° · {scale}')

    def calibrate_video(self):
        path = self.selected_path()
        if not path:
            return messagebox.showinfo('选择视频', '请先选中一个视频。')
        try:
            frame, time_s = read_frame_at_seconds(path, self.configs[path].start_seconds)
        except (ValueError, cv2.error) as exc:
            return messagebox.showerror('无法读取标定画面', str(exc))
        dialog = ReferenceDialog(self, path, frame, time_s)
        self.wait_window(dialog)
        if not dialog.result:
            return
        mode, ref = dialog.result
        if mode != '只标定长度':
            self.set_rotation(path, ref.angle)
            self.axis_references[path] = ref
        if ref.distance is not None:
            self.length_references[path] = ref
            self.flags['normalize'].set(False)
        self.update_reference_status(path)
        self.redraw()

    def clear_reference(self):
        path = self.selected_path()
        if path is None:
            return
        if self.axis_references.pop(path, None) is not None:
            self.set_rotation(path, 0.)
        self.length_references.pop(path, None)
        self.update_reference_status(path)
        self.redraw()

    def set_rotation(self, path, angle):
        if not np.isfinite(angle):
            raise ValueError('角度必须为有限数值。')
        if path in self.results:
            r = self.results[path]
            x, y = rotate_coordinates(r.x, -r.y, angle)
            self.choices[path] = choose_window(r.time, x, y)
        self.rotations[path] = angle
        self.rotation_text.set(f'{angle:.8g}')
        self.phase_info.set('坐标轴已旋转；相位需重新计算。原始 CSV 不受影响。')

    def apply_rotation(self):
        if not self.current:
            return messagebox.showinfo('暂无结果', '请先完成并选中一个视频。')
        try:
            angle = float(self.rotation_text.get())
            self.set_rotation(self.current, angle)
        except (ValueError, TypeError) as exc:
            return messagebox.showerror('旋转设置无效', str(exc))
        self.axis_references.pop(self.current, None)
        self.update_reference_status(self.current)
        self.redraw()

    def show_phase(self):
        if not self.current:
            return messagebox.showinfo('暂无结果', '请先完成并选中一个视频。')
        r = self.results[self.current]
        start, end = self.windows[self.current]
        try:
            x, y = rotate_coordinates(r.x, -r.y, self.rotations.get(self.current, 0.))
            phase = estimate_phase(r.time, x, y, start, end, start)
        except ValueError as exc:
            self.phase_info.set(f'相位未计算：{exc}')
            return
        self.phase_info.set(f'窗口起点 {phase.reference_time:.3f}s：φy−φx = {phase.phase_difference_pi:.3f}π；拟合 f=({phase.fx:.4f}, {phase.fy:.4f}) Hz，R²=({phase.r2_x:.2f}, {phase.r2_y:.2f})。不同频率时相位差随时间变化。')

    def select_phase_window(self):
        if not self.current:
            return messagebox.showinfo('暂无结果', '请先完成并选中一个视频。')
        r = self.results[self.current]
        try:
            target = float(self.phase_target_text.get())
            duration = float(self.phase_duration_text.get())
            x, y = rotate_coordinates(r.x, -r.y, self.rotations.get(self.current, 0.))
            choice = choose_phase_window(r.time, x, y, float(r.time[0]), float(r.time[-1]), duration, target)
        except (ValueError, TypeError) as exc:
            return messagebox.showwarning('无法按相位选窗', str(exc))
        self.slider.set_val((choice.start, choice.end))
        self.phase_info.set(f'拟合整个分析段，起点 {choice.start:.3f}s：目标 {choice.target_pi:g}π，估计 {choice.achieved_pi:.3f}π，误差 {choice.error_pi:.3f}π（容差 0.1π）。不同频率时相位随时间变化，不保证闭合。')

    def plot_settings(self, path=None):
        ref = self.length_references.get(path if path is not None else self.current)
        scale = ref.scale if ref else float(self.scale.get())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('像素 / 单位必须为正数。')
        return {k: v.get() for k,v in self.flags.items()}, scale, ref.unit if ref else self.unit.get().strip() or 'px'

    def draw_result(self, fig, path, settings=None):
        flags, scale, unit = settings or self.plot_settings(path)
        result = self.results[path]
        start, end = self.windows[path]
        angle = getattr(self, 'rotations', {}).get(path, 0.)
        rotated_x, rotated_y = rotate_coordinates(result.x, -result.y, angle)
        tt, x, y = transform(result.time, rotated_x, -rotated_y, start, end,
                              normalize=flags['normalize'], center=flags['center'],
                              smooth=flags['smooth'], pixels_per_unit=scale)
        fig.clear()
        if flags['components']:
            grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.1])
            ax = fig.add_subplot(grid[1, :])
            axx = fig.add_subplot(grid[0, 0])
            axy = fig.add_subplot(grid[0, 1], sharex=axx)
            axx.plot(tt, x, color='#2563eb', lw=1.0)
            axy.plot(tt, y, color='#dc2626', lw=1.0)
            for aa, label in [(axx,'x'),(axy,'y')]:
                aa.set_ylabel(f'{label} / {"归一化" if flags["normalize"] else unit}')
                aa.grid(alpha=.25)
            axx.set_title('x(t)')
            axy.set_title('y(t)')
            axx.set_xlabel('时间 / s')
            axy.set_xlabel('时间 / s')
        else:
            ax = fig.add_subplot(111)
        ax.plot(x, y, lw=.8, color='#a1afc0' if flags['color'] else '#16803c', alpha=.9)
        valid = np.isfinite(x) & np.isfinite(y)
        # A single valid sample between missing samples has no visible line segment.
        # Include every isolated observation even if time-colour points are decimated.
        isolated = (valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
                    if len(valid) else valid.copy())
        if flags['color'] and valid.any():
            ids = np.flatnonzero(valid)[::max(1, int(np.ceil(valid.sum()/10000)))]
            ids = np.union1d(ids, np.flatnonzero(isolated))
            dots = ax.scatter(x[ids], y[ids], c=tt[ids], cmap='viridis', s=5, zorder=3)
        if valid.any():
            valid_ids = np.flatnonzero(valid)
            first, last = int(valid_ids[0]), int(valid_ids[-1])
            if not flags['color'] and isolated.any():
                ax.scatter(x[isolated], y[isolated], color='#16803c', s=9, zorder=3)
            ax.plot(x[first], y[first], 'o', color='black', ms=5, label='首个有效点', zorder=4)
            if last != first:
                ax.plot(x[last], y[last], 's', markerfacecolor='none', markeredgecolor='#dc2626',
                        ms=7, label='末个有效点', zorder=4)
            ax.legend(loc='upper right', fontsize=8)
        else:
            ax.text(.5,.5,'当前窗口无有效跟踪数据',ha='center',transform=ax.transAxes)
        suffix = '归一化' if flags['normalize'] else unit
        ax.set_xlabel(f'x / {suffix}')
        ax.set_ylabel(f'y / {suffix}（向上）')
        ax.set_title(f'{Path(path).name}\n{start:.3f}–{end:.3f} s', fontsize=11)
        ax.grid(alpha=.25)
        # Guide lines must not change autoscaling: absolute pixel coordinates
        # can be hundreds of pixels from the origin, which is not a data point.
        if valid.any() and np.min(y[valid]) <= 0 <= np.max(y[valid]):
            ax.axhline(0, color='#94a3b8', lw=.6)
        if valid.any() and np.min(x[valid]) <= 0 <= np.max(x[valid]):
            ax.axvline(0, color='#94a3b8', lw=.6)
        if flags['equal']:
            ax.set_aspect('equal', adjustable='box')
        # Reserve the same footer in both modes. A colorbar attached to the
        # trajectory axes steals its width and shifts an equal-aspect plot.
        fig.tight_layout(pad=1.5, rect=(0, .12, 1, 1))
        if flags['color'] and valid.any():
            bar = fig.add_axes([.35, .075, .30, .015])
            fig.colorbar(dots, cax=bar, orientation='horizontal')
            bar.text(1.05, .5, '时间 / s', transform=bar.transAxes, va='center', fontsize=8)
            bar.tick_params(labelsize=8, pad=1)
        return tt, x, y

    def redraw(self):
        self.redraw_id = None
        if not self.current:
            return
        try:
            self.draw_result(self.fig, self.current)
            self.canvas.draw_idle()
            r, c = self.results[self.current], self.choices[self.current]
            valid = np.isfinite(r.x) & np.isfinite(r.y)
            rate = np.mean(valid)
            lo, hi = self.windows[self.current]
            selected = valid[(r.time >= lo) & (r.time <= hi)]
            gaps = int(np.sum(np.diff(np.r_[False, ~selected, False].astype(int)) == 1))
            cfg = self.result_configs[self.current]
            seed_text = '未指定' if cfg.seed is None else f'({cfg.seed[0]:.0f}, {cfg.seed[1]:.0f})'
            timing_warning = '⚠ 帧率缺失，暂按30Hz预览：时间与频率不可靠！请先转为已知恒定帧率。 ' if r.fps_inferred else ''
            freq = lambda f: f'{f:.4f} Hz' if f is not None else '不明确'
            source = getattr(self, 'result_seed_sources', {}).get(self.current, '未知')
            angle = getattr(self, 'rotations', {}).get(self.current, 0.)
            _, scale, unit = self.plot_settings()
            amplitudes = window_amplitudes(r, (lo, hi), angle, scale)
            amp_text = (f'窗口振幅（2–98%半差） Ax={amplitudes["x"]:.3g}、Ay={amplitudes["y"]:.3g} {unit}。'
                        if amplitudes else '窗口观测不足，无法估计振幅。')
            self.detail.set(timing_warning + f'全段有坐标 {rate:.1%}（不是准确率）；当前窗口缺失 {int((~selected).sum())}/{len(selected)} 采样点、{gaps} 处缺口。'
                f' {amp_text}'
                f'\n结果实际设置：{cfg.mode}，每 {cfg.sample_step} 帧，最长边 {cfg.max_width}，去头 {cfg.start_seconds:g}s，起点 {seed_text}（{source}）；坐标轴旋转 {angle:g}°。'
                f'\n实际策略：{tracking_strategy_text(r, cfg)}'
                f'\n分析段主频 fx={freq(c.fx)}，fy={freq(c.fy)}；以下为自动建议而非当前手动窗口：{c.note}'
                '\n断线表示缺失而非修饰；可点“全时段”查看，逐段用视频核对。')
        except (ValueError, TypeError) as exc:
            self.status.set(f'绘图设置无效：{exc}')

    def export_one(self, path, folder, index, settings):
        r = self.results[path]
        stem = f'{index:02d}_{Path(path).stem}'
        folder = Path(folder) / stem
        folder.mkdir(parents=True, exist_ok=True)
        fig = Figure(figsize=(11,7), dpi=150)
        tt, x, y = self.draw_result(fig, path, settings)
        fig.savefig(folder / 'trajectory.png', dpi=180, facecolor='white')
        flags, scale, unit = settings
        axis_ref = getattr(self, 'axis_references', {}).get(path)
        length_ref = getattr(self, 'length_references', {}).get(path)
        angle = getattr(self, 'rotations', {}).get(path, 0.)
        with (folder/'raw_coordinates.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s','x_pixel_right','y_pixel_down','confidence'])
            writer.writerows(zip(r.time, r.x, r.y, r.confidence))
        with (folder/'selected_window.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s','x_normalized' if flags['normalize'] else f'x_{unit}', 'y_normalized_up' if flags['normalize'] else f'y_{unit}_up'])
            writer.writerows(zip(tt,x,y))
        metadata = dict(source=path, fps=r.fps, fps_inferred=r.fps_inferred, width=r.width, height=r.height,
                        selected_window_s=self.windows[path], valid_fraction=float(np.mean(np.isfinite(r.x)&np.isfinite(r.y))),
                        auto_window=asdict(self.choices[path]), tracking=asdict(self.result_configs[path]),
                        tracking_strategy=getattr(r, 'tracking_strategy', 'unknown'),
                        color_gate_enabled=getattr(r, 'color_gate_enabled', None),
                        auto_acquired=getattr(r, 'auto_acquired', None),
                        ambiguous_samples=getattr(r, 'ambiguous_samples', None),
                        seed_source=getattr(self, 'result_seed_sources', {}).get(path, '未知'),
                        axes_rotation_degrees=angle,
                        axis_reference=asdict(axis_ref) if axis_ref else None,
                        length_reference=asdict(length_ref) if length_ref else None,
                        window_amplitude_p02_p98=window_amplitudes(r, self.windows[path], angle, scale),
                        plot=flags, pixels_per_unit=scale, unit=unit,
                        notes='原始 y 向下；绘图 y 向上。居中与振幅均按所选窗口的2%/98%分位估计。NaN为跟踪缺失，不补线。采样间隔>1可能混叠。')
        (folder/'parameters.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        return folder

    def export_current(self):
        self.export(False)

    def export_all(self):
        self.export(True)

    def export(self, all_results):
        paths = [p for p in self.paths if p in self.results] if all_results else ([self.current] if self.current else [])
        if not paths:
            return messagebox.showinfo('暂无结果', '请先完成视频分析。')
        try:
            settings = {p: self.plot_settings(p) for p in paths}
        except ValueError as exc:
            return messagebox.showerror('标定无效', str(exc))
        folder = filedialog.askdirectory(title='选择导出目录（同名子目录中的结果会覆盖）')
        if not folder:
            return
        try:
            self.configure(cursor='watch')
            self.update_idletasks()
            for p in paths:
                self.export_one(p, folder, self.paths.index(p)+1, settings[p])
            messagebox.showinfo('导出完成', f'已导出 {len(paths)} 个视频：\nPNG 图、完整原始坐标 CSV、窗口坐标 CSV、参数 JSON。\n每段使用各自的时间窗口、轴向和标定。')
        except Exception as exc:
            messagebox.showerror('导出失败', str(exc))
        finally:
            self.configure(cursor='')

    def open_resonance(self):
        if not self.results:
            return messagebox.showinfo('暂无轨迹', '请先完成至少一段视频分析。')
        if self.resonance_window and self.resonance_window.winfo_exists():
            self.resonance_window.reload(self.current)
            self.resonance_window.deiconify()
            self.resonance_window.lift()
        else:
            self.resonance_window = ResonanceWindow(self)

    def open_simulation(self):
        SimulationWindow(self)

    def help(self):
        messagebox.showinfo('快速上手', '1. 添加多个视频或整个文件夹。\n2. 推荐为每个视频“框选区域 / 小球”：拖框包含全部运动轨迹，再单击球心。\n3. 自动模式适合固定相机和明显运动；背景复杂时用深色 / 亮色 / 彩色模式。\n4. 开始分析。下方拖动时间条的两端；也可输入精确起止时间。\n5. 自动配平寻找 x、y 各自接近整数周期的窗口，不改变真实频率。\n6. 归一化统一两轴振幅；5 点平滑会影响高频细节，默认关闭。\n7. 导出 PNG 和 CSV。原始 CSV 保留像素坐标与缺失值。\n8. 点击右上角“三维模拟器”，可输入 Y 形摆参数，加入节点质量、三维绳约束近似、空气阻力和电机周期驱动。\n9. 分析完成后点“闭合与锁相分析”，设置目标频率比并勾选图表。跨视频扫描请逐段填写独立测得的小振幅基准频率。\n\n拍摄建议：固定相机，尽量正对摆动平面；背景简洁、照明均匀，多记录若干周期。自动识别可能把其他运动物体当成球，必须检查结果。\n本软件不做透视矫正，不保证任意视频都可自动识别。')

    def close(self):
        if self.running and not messagebox.askyesno('退出', '分析仍在进行，确定停止并退出？未导出的结果不会保存。'):
            return
        self.stop.set()
        self.destroy()


def main():
    app = BallLab()
    app.mainloop()
