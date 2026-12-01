"""独立人工标注与评估。运行: python tools/annotate_truth.py

仅在本机读取视频和 CSV；不上传。帧号从零开始。标注只在用户点击按钮时保存。
"""
from __future__ import annotations

import bisect
import csv
import math
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

FIELDS = ['video', 'frame', 'time_s', 'x_pixel_right', 'y_pixel_down', 'status']
STATUSES = {'visible', 'missing', 'uncertain'}


def read_truth(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {}
    for row in rows:
        frame = int(row['frame'])
        status = row['status'].strip().lower()
        if frame < 0 or frame in result or status not in STATUSES:
            raise ValueError('真值帧号重复、为负或状态无效')
        t = float(row['time_s'])
        if not math.isfinite(t) or t < 0:
            raise ValueError('真值时间无效')
        x = y = None
        if status == 'visible':
            x, y = float(row['x_pixel_right']), float(row['y_pixel_down'])
            if not (math.isfinite(x) and math.isfinite(y) and x >= 0 and y >= 0):
                raise ValueError('可见球心坐标必须为非负有限数')
        result[frame] = {'video': row['video'], 'time_s': t, 'status': status, 'x': x, 'y': y}
    return result


def save_truth(path, video, fps, annotations):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('FPS 必须为正')
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for frame, a in sorted(annotations.items()):
            w.writerow(dict(video=str(video), frame=frame, time_s=f'{frame/fps:.12g}',
                            x_pixel_right='' if a['x'] is None else f"{a['x']:.6f}",
                            y_pixel_down='' if a['y'] is None else f"{a['y']:.6f}", status=a['status']))


def evaluate(truth, raw_path, fps, threshold, tolerance_frames=0.25):
    """Match raw timestamps to nearest zero-based frame; reject duplicates.

    Errors use matched visible truth with a finite x/y detection only. A visible
    truth matched to NaN is a miss; an unmatched frame is NOT a miss. Wrong track
    means detection error strictly exceeds threshold pixels. Missing truth with a
    detection is a false positive, separate from visible-ball wrong tracks.
    """
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('FPS 和误跟阈值必须为正的有限数')
    if not 0 <= tolerance_frames < .5:
        raise ValueError('匹配容差必须在 [0, 0.5) 帧')
    raw = {}
    rejected = 0
    with open(raw_path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'time_s', 'x_pixel_right', 'y_pixel_down'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError('原始 CSV 缺少 time_s 或像素坐标列')
        for row in reader:
            t = float(row['time_s'])
            if not math.isfinite(t) or t < 0:
                raise ValueError('原始 CSV 存在无效时间')
            frame = int(math.floor(t * fps + .5))
            if abs(t * fps - frame) > tolerance_frames + 1e-9:
                rejected += 1
                continue
            if frame in raw:
                raise ValueError(f'原始 CSV 多行映射到帧 {frame}，无法唯一匹配')
            x, y = float(row['x_pixel_right']), float(row['y_pixel_down'])
            if math.isinf(x) or math.isinf(y):
                raise ValueError('坐标不能为无穷大')
            raw[frame] = (x, y)
    errors, misses, visible_matched, unmatched, missing_matched, false_positive = [], 0, 0, 0, 0, 0
    uncertain = 0
    for frame, a in truth.items():
        if abs(a['time_s'] * fps - frame) > tolerance_frames + 1e-9:
            raise ValueError(f'真值帧 {frame} 的时间与 FPS 不一致')
        if a['status'] == 'uncertain':
            uncertain += 1
            continue
        if frame not in raw:
            unmatched += 1
            continue
        x, y = raw[frame]
        found = math.isfinite(x) and math.isfinite(y)
        if a['status'] == 'missing':
            missing_matched += 1
            false_positive += int(found)
        else:
            visible_matched += 1
            if found:
                errors.append(math.hypot(x - a['x'], y - a['y']))
            else:
                misses += 1
    wrong = sum(e > threshold for e in errors)
    return {'visible_matched': visible_matched, 'unmatched': unmatched, 'uncertain': uncertain,
            'detected': len(errors), 'misses': misses, 'wrong': wrong,
            'missing_matched': missing_matched, 'false_positive': false_positive,
            'median': float(np.median(errors)) if errors else None,
            'p90': float(np.percentile(errors, 90)) if errors else None,
            'rejected_raw_rows': rejected, 'threshold': threshold, 'fps': fps,
            'tolerance_frames': tolerance_frames}


def format_report(r):
    def ratio(n, d):
        return f'{n}/{d} ({n/d:.1%})' if d else f'{n}/{d} (无分母)'
    def num(v):
        return '无可用检出' if v is None else f'{v:.2f} px'
    return (f"FPS={r['fps']:.8g}；最近帧匹配容差 ±{r['tolerance_frames']:.2f} 帧；误跟阈值 > {r['threshold']:.2f} 原像素\n"
            f"可见真值匹配 {r['visible_matched']}；未匹配（可见或缺失）{r['unmatched']}；不确定排除 {r['uncertain']}；超容差原始行 {r['rejected_raw_rows']}\n"
            f"有效检出 {r['detected']}；漏检 {ratio(r['misses'], r['visible_matched'])}；"
            f"误跟 {ratio(r['wrong'], r['visible_matched'])}（按全部匹配可见真值计，含漏检于分母）\n"
            f"有检出帧球心误差：中位数 {num(r['median'])}；p90 {num(r['p90'])}（含误跟，不含漏检）\n"
            f"标为缺失的匹配帧：错误检出 {ratio(r['false_positive'], r['missing_matched'])}。\n"
            '未匹配不是漏检；抽样结果不等于全视频准确率。请确认同一视频、固定帧率和相同原始分辨率。')


def display_size(width, height, zoom):
    scale = min(960 / width, 720 / height, 1.0) * zoom
    return max(1, round(width * scale)), max(1, round(height * scale))


def display_to_original(x, y, width, height, display_width, display_height):
    return x * width / display_width, y * height / display_height


def uniform_frame_plan(frame_count, requested, sample_step=1, first_frame=0):
    """均匀选择实际采样帧 first_frame, first_frame+N, ...，包含首末。"""
    if (isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1 or
            isinstance(requested, bool) or not isinstance(requested, int) or requested < 1 or
            isinstance(sample_step, bool) or not isinstance(sample_step, int) or sample_step < 1 or
            isinstance(first_frame, bool) or not isinstance(first_frame, int) or not 0 <= first_frame < frame_count):
        raise ValueError('帧数、抽样数量、每 N 帧或首个采样帧无效')
    eligible_count = (frame_count - 1 - first_frame) // sample_step + 1
    n = min(eligible_count, requested)
    if n == 1:
        if eligible_count != 1:
            raise ValueError('有多个已分析帧时至少选择 2 帧以包含首尾')
        return [first_frame]
    denominator = n - 1
    return [first_frame + sample_step * ((2 * i * (eligible_count - 1) + denominator) // (2 * denominator))
            for i in range(n)]


class App:
    def __init__(self, root):
        self.root = root
        root.title('BallLab 人工标注与评估（本地）')
        self.video = None
        self.cap = None
        self.fps = 0
        self.count = 0
        self.frame = 0
        self.annotations = {}
        self.sample_plan = []
        self.point = None
        self.truth_path = None
        self.zoom = 1.0
        self.image = None
        bar = ttk.Frame(root); bar.pack(fill='x')
        for text, cmd in [('打开视频', self.open_video), ('加载标注', self.load), ('保存标注', self.save),
                          ('评估 raw CSV', self.assess)]:
            ttk.Button(bar, text=text, command=cmd).pack(side='left')
        nav = ttk.Frame(root); nav.pack(fill='x')
        ttk.Button(nav, text='上一帧', command=lambda: self.show(self.frame-1)).pack(side='left')
        ttk.Button(nav, text='下一帧', command=lambda: self.show(self.frame+1)).pack(side='left')
        ttk.Label(nav, text='跳转零起始帧号:').pack(side='left')
        self.entry = ttk.Entry(nav, width=10); self.entry.pack(side='left')
        ttk.Button(nav, text='跳转', command=self.jump).pack(side='left')
        for text, status in [('记录点击球心', 'visible'), ('标为缺失', 'missing'), ('标为不确定', 'uncertain')]:
            ttk.Button(nav, text=text, command=lambda s=status: self.mark(s)).pack(side='left')
        plan_bar = ttk.Frame(root); plan_bar.pack(fill='x')
        ttk.Button(plan_bar, text='生成均匀抽样计划', command=self.make_plan).pack(side='left')
        ttk.Button(plan_bar, text='上一个抽样帧', command=lambda: self.step_plan(-1)).pack(side='left')
        ttk.Button(plan_bar, text='下一个抽样帧', command=lambda: self.step_plan(1)).pack(side='left')
        self.plan_label = ttk.Label(plan_bar, text='未生成抽样计划')
        self.plan_label.pack(side='left', padx=8)
        ttk.Label(root, text='均匀抽样可能遗漏遮挡等稀有情况；请另行补充针对性抽样。').pack(fill='x')
        zoom_bar = ttk.Frame(root); zoom_bar.pack(fill='x')
        ttk.Label(zoom_bar, text='画面缩放（滚动条定位后点击）:').pack(side='left')
        for value in (1, 2, 4, 8):
            ttk.Button(zoom_bar, text=f'{value}×', command=lambda z=value: self.set_zoom(z)).pack(side='left')
        self.label = ttk.Label(root, text='打开视频后跳转到抽样帧；点击图像设置球心，再按记录。')
        self.label.pack(fill='x')
        pane = ttk.Frame(root); pane.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(pane, width=960, height=720, bg='#222222', highlightthickness=0)
        sx = ttk.Scrollbar(pane, orient='horizontal', command=self.canvas.xview)
        sy = ttk.Scrollbar(pane, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=sx.set, yscrollcommand=sy.set)
        self.canvas.grid(row=0, column=0, sticky='nsew'); sy.grid(row=0, column=1, sticky='ns')
        sx.grid(row=1, column=0, sticky='ew')
        pane.rowconfigure(0, weight=1); pane.columnconfigure(0, weight=1)
        self.canvas.bind('<Button-1>', self.click)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def open_video(self):
        path = filedialog.askopenfilename(title='选择视频')
        if not path: return
        cap = cv2.VideoCapture(path)
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
            cap.release(); messagebox.showerror('无法打开', '视频不可读，或缺少有效 FPS/帧数。'); return
        if self.cap: self.cap.release()
        self.cap, self.video, self.fps, self.count = cap, path, fps, count
        self.annotations, self.truth_path = {}, None
        self.sample_plan = []
        self.update_plan_label()
        self.show(0)

    def update_plan_label(self):
        if not self.sample_plan:
            self.plan_label.config(text='未生成抽样计划')
        else:
            done = sum(frame in self.annotations for frame in self.sample_plan)
            self.plan_label.config(text=f'计划已标注 {done}/{len(self.sample_plan)}（含不确定）')

    def make_plan(self):
        if not self.cap:
            messagebox.showerror('先打开视频', '请先打开视频。'); return
        step = simpledialog.askinteger('对齐分析采样',
            '输入原始 CSV 分析时的每 N 帧（默认 1）。', minvalue=1, initialvalue=1)
        if step is None:
            return
        first = simpledialog.askinteger('首个采样帧',
            '输入去头后的首个采样帧号（零起始）。可用原始 CSV 第一行 time_s × 视频 FPS 四舍五入；未去头填 0。',
            minvalue=0, maxvalue=self.count-1, initialvalue=0)
        if first is None:
            return
        eligible = (self.count - 1 - first) // step + 1
        requested = simpledialog.askinteger('均匀抽样',
            f'输入抽样帧数（包含首末已分析帧；超过 {eligible} 将使用全部已分析帧）：',
            minvalue=1, initialvalue=min(20, eligible))
        if requested is None:
            return
        try:
            self.sample_plan = uniform_frame_plan(self.count, requested, step, first)
        except ValueError as exc:
            messagebox.showerror('抽样数量无效', str(exc)); return
        self.update_plan_label()
        # Only navigate; creating a plan must never create truth entries.
        self.show(self.sample_plan[0])

    def step_plan(self, direction):
        if not self.sample_plan:
            messagebox.showinfo('没有抽样计划', '请先生成均匀抽样计划。'); return
        if direction > 0:
            index = min(bisect.bisect_right(self.sample_plan, self.frame), len(self.sample_plan)-1)
        else:
            index = max(bisect.bisect_left(self.sample_plan, self.frame)-1, 0)
        self.show(self.sample_plan[index])

    def show(self, frame):
        if not self.cap: return
        frame = max(0, min(self.count-1, frame))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.cap.read()
        if not ok: messagebox.showerror('读取失败', f'无法解码帧 {frame}'); return
        self.frame = frame
        h, w = image.shape[:2]
        self.width, self.height = w, h
        self.image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        a = self.annotations.get(frame)
        self.point = (a['x'], a['y']) if a and a['status'] == 'visible' else None
        self.render_image()
        self.label.config(text=f'帧 {frame}/{self.count-1}  时间 {frame/self.fps:.6f}s  FPS {self.fps:.6g}  原始尺寸 {w}×{h}  已标 {len(self.annotations)}  当前: {a["status"] if a else "未标注"}')

    def set_zoom(self, zoom):
        self.zoom = zoom
        if self.image is not None:
            self.render_image()

    def render_image(self):
        self.display_width, self.display_height = display_size(self.width, self.height, self.zoom)
        im = self.image.resize((self.display_width, self.display_height))
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete('all')
        self.canvas.configure(scrollregion=(0, 0, self.display_width, self.display_height))
        self.canvas.create_image(0, 0, anchor='nw', image=self.photo)
        self.draw_point()

    def draw_point(self):
        self.canvas.delete('point')
        if self.point:
            x = self.point[0] * self.display_width / self.width
            y = self.point[1] * self.display_height / self.height
            self.canvas.create_line(x-8, y, x+8, y, fill='red', width=2, tags='point')
            self.canvas.create_line(x, y-8, x, y+8, fill='red', width=2, tags='point')

    def click(self, event):
        if not self.cap: return
        x, y = display_to_original(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y),
                                   self.width, self.height, self.display_width, self.display_height)
        if 0 <= x < self.width and 0 <= y < self.height:
            self.point = (x, y); self.draw_point()

    def jump(self):
        try: self.show(int(self.entry.get()))
        except ValueError: messagebox.showerror('帧号错误', '请输入整数帧号。')

    def mark(self, status):
        if not self.cap: return
        if status == 'visible' and self.point is None:
            messagebox.showerror('请先点击', '先点击小球中心；无法确定时标为不确定。'); return
        x, y = self.point if status == 'visible' else (None, None)
        self.annotations[self.frame] = {'video': self.video, 'time_s': self.frame/self.fps, 'status': status, 'x': x, 'y': y}
        self.update_plan_label()
        self.show(self.frame)

    def save(self):
        if not self.cap: return
        path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')], initialfile='truth.csv')
        if not path: return
        try:
            save_truth(path, self.video, self.fps, self.annotations); self.truth_path = path
        except (OSError, ValueError) as exc: messagebox.showerror('保存失败', str(exc))

    def load(self):
        if not self.cap: messagebox.showerror('先打开视频', '请先打开视频。'); return
        path = filedialog.askopenfilename(filetypes=[('CSV', '*.csv')])
        if not path: return
        try:
            data = read_truth(path)
            if any(Path(a['video']).name != Path(self.video).name or frame >= self.count or abs(a['time_s']*self.fps-frame) > .25 for frame,a in data.items()):
                raise ValueError('标注的视频名、帧号或 FPS 与当前视频不一致')
            if any(a['status'] == 'visible' and (a['x'] >= self.width or a['y'] >= self.height) for a in data.values()):
                raise ValueError('标注坐标超出当前视频')
            self.annotations, self.truth_path = data, path
            self.update_plan_label()
            self.show(self.frame)
        except (OSError, ValueError, KeyError) as exc: messagebox.showerror('加载失败', str(exc))

    def assess(self):
        if not self.cap or not self.annotations:
            messagebox.showerror('没有标注', '先打开视频并建立或加载标注。'); return
        path = filedialog.askopenfilename(title='选择同一视频的 raw_coordinates.csv', filetypes=[('CSV', '*.csv')])
        if not path: return
        threshold = simpledialog.askfloat('误跟阈值', '输入误跟距离阈值（原视频像素；误差严格大于此值判误跟）：', minvalue=0.001, initialvalue=10.0)
        if threshold is None: return
        try:
            report = format_report(evaluate(self.annotations, path, self.fps, threshold))
            messagebox.showinfo('抽样评估结果', report)
        except (OSError, ValueError, KeyError) as exc: messagebox.showerror('评估失败', str(exc))

    def close(self):
        if self.cap: self.cap.release()
        self.root.destroy()


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and (len(args) != 2 or args[0] != '--smoke-test'):
        raise SystemExit('用法：annotate_truth.py [--smoke-test 输出文件]')
    root = tk.Tk()
    app = App(root)
    if args:
        root.update_idletasks()
        root.update()
        Path(args[1]).write_text('OK: truth GUI initialized and closed', encoding='utf-8')
        app.close()
    else:
        root.mainloop()


if __name__ == '__main__':
    main()
