"""Tk window for the 3-D mechanics simulator."""
from __future__ import annotations

from dataclasses import asdict
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .simulation import YPendulumParameters, SimulationResult, simulate_y_pendulum


class SimulationWindow(tk.Toplevel):
    """Interactive Y-pendulum simulator with a reusable 3-D scene view."""

    def __init__(self, parent: tk.Misc):
        super().__init__(parent)
        self.title("BallLab 模拟器 · 三维 Y 形摆与力学器件")
        self.geometry("1480x920")
        self.minsize(1180, 720)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.result: SimulationResult | None = None
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.playing = False
        self.frame_index = 0
        self.poll_id: str | None = None
        self.tick_id: str | None = None
        self.parameters: YPendulumParameters | None = None
        self.device_vars: dict[str, tk.BooleanVar] = {
            "桌面": tk.BooleanVar(value=False),
            "斜面": tk.BooleanVar(value=False),
            "导轨": tk.BooleanVar(value=False),
            "小车": tk.BooleanVar(value=False),
            "电机": tk.BooleanVar(value=True),
        }
        self.vars = self._make_variables()
        self._build_ui()
        self._draw_empty()
        self.after(80, self._poll_queue)

    def _make_variables(self) -> dict[str, tk.Variable]:
        return {
            "upper_span_cm": tk.StringVar(value="40"),
            "upper_length_cm": tk.StringVar(value="34"),
            "lower_length_cm": tk.StringVar(value="55"),
            "node_mass_g": tk.StringVar(value="20"),
            "ball_mass_g": tk.StringVar(value="30"),
            "upper_stiffness": tk.StringVar(value="900"),
            "lower_stiffness": tk.StringVar(value="1200"),
            "string_damping": tk.StringVar(value="0.04"),
            "gravity": tk.StringVar(value="9.81"),
            "air_density": tk.StringVar(value="1.225"),
            "ball_diameter_mm": tk.StringVar(value="20"),
            "node_area_cm2": tk.StringVar(value="4"),
            "linear_damping": tk.StringVar(value="0"),
            "initial_node_y_cm": tk.StringVar(value="0"),
            "initial_node_vy": tk.StringVar(value="0"),
            "initial_ball_x_cm": tk.StringVar(value="6"),
            "initial_ball_y_cm": tk.StringVar(value="3"),
            "initial_ball_vx": tk.StringVar(value="0"),
            "initial_ball_vy": tk.StringVar(value="0"),
            "duration": tk.StringVar(value="15"),
            "dt_ms": tk.StringVar(value="1.67"),
            "drag": tk.DoubleVar(value=0.47),
            "motor_force": tk.DoubleVar(value=0.0),
            "motor_frequency": tk.DoubleVar(value=40.0),
            "motor_axis": tk.StringVar(value="x"),
            "status": tk.StringVar(value="输入参数后点击“开始模拟”。"),
            "frame_status": tk.StringVar(value="尚未生成轨迹"),
        }

    def _build_ui(self) -> None:
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=8)
        controls = ttk.Frame(body, padding=8)
        view = ttk.Frame(body, padding=8)
        body.add(controls, weight=0)
        body.add(view, weight=1)

        title = ttk.Label(controls, text="三维力学模拟器", font=("Microsoft YaHei", 16, "bold"))
        title.pack(anchor="w")
        ttk.Label(
            controls,
            text="当前模型是三维质点—绳系统。节点和摆球有质量，绳子可拉伸，含重力、空气阻力和电机周期力。",
            wraplength=360,
            foreground="#475569",
            justify="left",
        ).pack(anchor="w", pady=(4, 10))

        self._build_section(controls, "Y 形摆几何与质量", [
            ("夹点间距 / cm", "upper_span_cm"),
            ("上绳长度 / cm", "upper_length_cm"),
            ("下绳长度 / cm", "lower_length_cm"),
            ("节点质量 / g", "node_mass_g"),
            ("摆球质量 / g", "ball_mass_g"),
            ("上绳刚度 / N·m⁻¹", "upper_stiffness"),
            ("下绳刚度 / N·m⁻¹", "lower_stiffness"),
            ("绳阻尼 / N·s·m⁻¹", "string_damping"),
        ])

        physics = ttk.LabelFrame(controls, text="环境与初始状态", padding=8)
        physics.pack(fill="x", pady=5)
        self._row_entry(physics, 0, "重力 / m·s⁻²", "gravity")
        self._row_entry(physics, 1, "空气密度 / kg·m⁻³", "air_density")
        self._row_entry(physics, 2, "球直径 / mm", "ball_diameter_mm")
        self._row_entry(physics, 3, "节点迎风面积 / cm²", "node_area_cm2")
        self._row_entry(physics, 4, "线性阻尼 / N·s·m⁻¹", "linear_damping")
        ttk.Label(physics, text="空气阻力系数 Cd").grid(row=5, column=0, sticky="w", pady=3)
        tk.Scale(physics, variable=self.vars["drag"], from_=0, to=1.5, resolution=0.01,
                 orient="horizontal", showvalue=True, length=170).grid(row=5, column=1, sticky="ew")
        self._row_entry(physics, 6, "节点初始 y / cm", "initial_node_y_cm")
        self._row_entry(physics, 7, "节点初速度 y / m·s⁻¹", "initial_node_vy")
        self._row_entry(physics, 8, "球相对节点 x / cm", "initial_ball_x_cm")
        self._row_entry(physics, 9, "球相对节点 y / cm", "initial_ball_y_cm")
        self._row_entry(physics, 10, "球相对初速度 x / m·s⁻¹", "initial_ball_vx")
        self._row_entry(physics, 11, "球相对初速度 y / m·s⁻¹", "initial_ball_vy")

        motor = ttk.LabelFrame(controls, text="电机 / 高频周期驱动", padding=8)
        motor.pack(fill="x", pady=5)
        ttk.Checkbutton(motor, text="启用电机驱动", variable=self.device_vars["电机"]).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(motor, text="方向").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(motor, textvariable=self.vars["motor_axis"], values=("x", "y", "z"), state="readonly", width=8).grid(row=1, column=1, sticky="w")
        ttk.Label(motor, text="力幅 / N").grid(row=2, column=0, sticky="w", pady=3)
        tk.Scale(motor, variable=self.vars["motor_force"], from_=0, to=0.20, resolution=0.001,
                 orient="horizontal", showvalue=True, length=170).grid(row=2, column=1, sticky="ew")
        ttk.Label(motor, text="频率 / Hz").grid(row=3, column=0, sticky="w", pady=3)
        tk.Scale(motor, variable=self.vars["motor_frequency"], from_=0, to=200, resolution=1,
                 orient="horizontal", showvalue=True, length=170).grid(row=3, column=1, sticky="ew")
        ttk.Label(motor, text="电机力作用在中央节点，作为周期外力进入积分方程。", foreground="#64748b", wraplength=330, justify="left").grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

        devices = ttk.LabelFrame(controls, text="场景器件库", padding=8)
        devices.pack(fill="x", pady=5)
        ttk.Label(devices, text="勾选后会自动加入三维场景。电机同时参与 Y 形摆动力学。", wraplength=330, foreground="#64748b", justify="left").pack(anchor="w")
        for name, var in self.device_vars.items():
            ttk.Checkbutton(devices, text=name, variable=var).pack(side="left", padx=(0, 8), pady=5)
        ttk.Label(devices, text="桌面、斜面、导轨、小车当前用于场景搭建与可视化，后续可接入对应接触力模型。", wraplength=330, foreground="#64748b", justify="left").pack(anchor="w")

        run = ttk.LabelFrame(controls, text="积分与播放", padding=8)
        run.pack(fill="x", pady=5)
        self._row_entry(run, 0, "模拟时长 / s", "duration")
        self._row_entry(run, 1, "积分步长 / ms", "dt_ms")
        buttons = ttk.Frame(run)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="开始模拟", command=self.start_simulation).pack(side="left")
        ttk.Button(buttons, text="播放 / 暂停", command=self.toggle_play).pack(side="left", padx=4)
        ttk.Button(buttons, text="重置视角", command=self._draw_current).pack(side="left")

        ttk.Label(controls, textvariable=self.vars["status"], wraplength=350, foreground="#334155", justify="left").pack(anchor="w", pady=(6, 0))
        ttk.Label(controls, textvariable=self.vars["frame_status"], wraplength=350, foreground="#64748b", justify="left").pack(anchor="w", pady=(2, 0))

        view.columnconfigure(0, weight=1)
        view.rowconfigure(1, weight=1)
        ttk.Label(view, text="三维示意与轨迹预测", font=("Microsoft YaHei", 13, "bold")).grid(row=0, column=0, sticky="w")
        self.fig = Figure(figsize=(10, 7), dpi=100, facecolor="white")
        self.ax3d = self.fig.add_subplot(211, projection="3d")
        self.ax2d = self.fig.add_subplot(212)
        self.canvas = FigureCanvasTkAgg(self.fig, view)
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        toolbar = NavigationToolbar2Tk(self.canvas, view, pack_toolbar=False)
        toolbar.grid(row=2, column=0, sticky="ew")
        toolbar.update()

    def _build_section(self, parent: ttk.Frame, title: str, rows: list[tuple[str, str]]) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        frame.pack(fill="x", pady=5)
        for row, (label, key) in enumerate(rows):
            self._row_entry(frame, row, label, key)

    def _row_entry(self, parent: ttk.Frame, row: int, label: str, key: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=self.vars[key], width=13).grid(row=row, column=1, sticky="ew", pady=2, padx=(8, 0))
        parent.columnconfigure(1, weight=1)

    def _float(self, key: str, label: str) -> float:
        try:
            value = float(self.vars[key].get())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}不是有效数字") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label}不是有限数字")
        return value

    def _read_parameters(self) -> YPendulumParameters:
        return YPendulumParameters(
            upper_span_m=self._float("upper_span_cm", "夹点间距") / 100,
            upper_length_m=self._float("upper_length_cm", "上绳长度") / 100,
            lower_length_m=self._float("lower_length_cm", "下绳长度") / 100,
            node_mass_kg=self._float("node_mass_g", "节点质量") / 1000,
            ball_mass_kg=self._float("ball_mass_g", "摆球质量") / 1000,
            upper_stiffness_Npm=self._float("upper_stiffness", "上绳刚度"),
            lower_stiffness_Npm=self._float("lower_stiffness", "下绳刚度"),
            string_damping_Nspm=self._float("string_damping", "绳阻尼"),
            gravity_mps2=self._float("gravity", "重力"),
            air_density_kgpm3=self._float("air_density", "空气密度"),
            drag_coefficient=float(self.vars["drag"].get()),
            ball_diameter_m=self._float("ball_diameter_mm", "球直径") / 1000,
            node_drag_area_m2=self._float("node_area_cm2", "节点迎风面积") / 10000,
            linear_damping_Nspm=self._float("linear_damping", "线性阻尼"),
            initial_node_y_m=self._float("initial_node_y_cm", "节点初始 y") / 100,
            initial_node_vy_mps=self._float("initial_node_vy", "节点初速度 y"),
            initial_ball_x_m=self._float("initial_ball_x_cm", "球相对节点 x") / 100,
            initial_ball_y_m=self._float("initial_ball_y_cm", "球相对节点 y") / 100,
            initial_ball_vx_mps=self._float("initial_ball_vx", "球相对初速度 x"),
            initial_ball_vy_mps=self._float("initial_ball_vy", "球相对初速度 y"),
            motor_enabled=self.device_vars["电机"].get(),
            motor_axis=str(self.vars["motor_axis"].get()),
            motor_force_N=float(self.vars["motor_force"].get()),
            motor_frequency_hz=float(self.vars["motor_frequency"].get()),
            duration_s=self._float("duration", "模拟时长"),
            dt_s=self._float("dt_ms", "积分步长") / 1000,
        )

    def start_simulation(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            params = self._read_parameters()
            params.validate()
        except ValueError as exc:
            messagebox.showerror("参数无效", str(exc), parent=self)
            return
        self.result = None
        self.parameters = params
        self.playing = False
        self.vars["status"].set("正在积分三维运动方程，请稍候。")
        self.vars["frame_status"].set("")
        self._draw_empty("正在计算……")

        def work() -> None:
            try:
                result = simulate_y_pendulum(params)
                self.queue.put(("ok", result))
            except Exception as exc:  # surface all model errors in the GUI
                self.queue.put(("error", exc))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _poll_queue(self) -> None:
        try:
            kind, payload = self.queue.get_nowait()
        except queue.Empty:
            self.poll_id = self.after(80, self._poll_queue)
            return
        if kind == "ok":
            self.result = payload  # type: ignore[assignment]
            self.frame_index = 0
            self.vars["status"].set("模拟完成。可旋转三维视图，或点击播放查看节点—摆球运动。")
            self._draw_current()
            self.playing = True
            self._schedule_tick()
        else:
            self.vars["status"].set("模拟失败。")
            messagebox.showerror("模拟失败", str(payload), parent=self)
        self.poll_id = self.after(80, self._poll_queue)

    def toggle_play(self) -> None:
        if self.result is None:
            return
        self.playing = not self.playing
        if self.playing:
            self._schedule_tick()

    def _schedule_tick(self) -> None:
        if self.tick_id is not None:
            self.after_cancel(self.tick_id)
        if self.playing and self.result is not None:
            self.tick_id = self.after(33, self._tick)

    def _tick(self) -> None:
        if self.result is None or not self.playing:
            return
        stride = max(1, int(round(0.033 / (self.result.time_s[1] - self.result.time_s[0])))) if len(self.result.time_s) > 1 else 1
        self.frame_index += stride
        if self.frame_index >= len(self.result.time_s):
            self.frame_index = 0
        self._draw_current()
        self._schedule_tick()

    def _draw_empty(self, text: str = "设置参数后开始模拟") -> None:
        self.ax3d.clear()
        self.ax2d.clear()
        self.ax3d.text2D(0.5, 0.55, text, transform=self.ax3d.transAxes, ha="center", va="center", color="#526176")
        self.ax3d.set_axis_off()
        self.ax2d.text(0.5, 0.5, "俯视投影 x-y", transform=self.ax2d.transAxes, ha="center", va="center", color="#64748b")
        self.ax2d.set_axis_off()
        self.canvas.draw_idle()

    def _draw_current(self) -> None:
        if self.result is None:
            self._draw_empty()
            return
        result = self.result
        index = min(self.frame_index, len(result.time_s) - 1)
        params = self.parameters or self._read_parameters()
        self.ax3d.clear()
        self.ax2d.clear()
        self._draw_scene_devices(params, result, index)
        self._draw_motion(result, index)
        self._draw_projection(result, index)
        self.canvas.draw_idle()

    def _draw_scene_devices(self, params: YPendulumParameters, result: SimulationResult, index: int) -> None:
        upper = params.upper_span_m / 2
        positions = result.positions_m
        ball = positions[:, 1]
        z_min = float(np.nanmin(ball[:, 2])) - 0.06
        z_max = 0.08
        radius = max(params.upper_span_m, params.lower_length_m) * 0.8
        self.ax3d.set_xlim(-radius, radius)
        self.ax3d.set_ylim(-radius, radius)
        self.ax3d.set_zlim(z_min, z_max)
        self.ax3d.set_box_aspect((1.2, 1.2, 1.0))
        self.ax3d.set_xlabel("x / m")
        self.ax3d.set_ylabel("y / m")
        self.ax3d.set_zlabel("z / m")
        self.ax3d.set_title("Y 形摆三维运动")

        anchors = np.array([[-upper, 0, 0], [upper, 0, 0]])
        self.ax3d.plot(anchors[:, 0], anchors[:, 1], anchors[:, 2], color="#334155", linewidth=5, label="上方横梁")
        self.ax3d.scatter(anchors[:, 0], anchors[:, 1], anchors[:, 2], color="#f59e0b", s=45)
        if self.device_vars["桌面"].get():
            z = z_min + 0.02
            size = radius
            verts = [[(-size, -size, z), (size, -size, z), (size, size, z), (-size, size, z)]]
            self.ax3d.add_collection3d(Poly3DCollection(verts, alpha=0.18, facecolor="#94a3b8"))
        if self.device_vars["导轨"].get():
            z = z_min + 0.04
            self.ax3d.plot([-radius, radius], [0, 0], [z, z], color="#64748b", linewidth=3)
            self.ax3d.plot([-radius, radius], [0.04, 0.04], [z, z], color="#64748b", linewidth=3)
        if self.device_vars["斜面"].get():
            z = z_min + 0.07
            verts = [[(-0.25, -0.22, z), (0.25, -0.22, z + 0.12), (0.25, 0.22, z + 0.12), (-0.25, 0.22, z)]]
            self.ax3d.add_collection3d(Poly3DCollection(verts, alpha=0.25, facecolor="#38bdf8"))
        if self.device_vars["小车"].get():
            z = z_min + 0.10
            self.ax3d.scatter([0], [0], [z], color="#ef4444", s=90, marker="s", label="小车")
        if self.device_vars["电机"].get():
            self.ax3d.scatter([0], [0], [0.04], color="#8b5cf6", s=100, marker="s", label="电机")
            self.ax3d.text(0, 0, 0.065, "电机", color="#6d28d9")

    def _draw_motion(self, result: SimulationResult, index: int) -> None:
        node = result.positions_m[index, 0]
        ball = result.positions_m[index, 1]
        upper = np.array([result.scene.strings[0].anchor_a_m, result.scene.strings[1].anchor_a_m], dtype=float)
        self.ax3d.plot([upper[0, 0], node[0]], [0, node[1]], [0, node[2]], color="#22c55e", linewidth=2)
        self.ax3d.plot([upper[1, 0], node[0]], [0, node[1]], [0, node[2]], color="#22c55e", linewidth=2)
        self.ax3d.plot([node[0], ball[0]], [node[1], ball[1]], [node[2], ball[2]], color="#0ea5e9", linewidth=2.5)
        self.ax3d.scatter([node[0]], [node[1]], [node[2]], color="#f97316", s=65, label="节点")
        self.ax3d.scatter([ball[0]], [ball[1]], [ball[2]], color="#dc2626", s=90, label="摆球")
        tail_start = max(0, index - max(20, index // 2))
        tail = result.positions_m[tail_start : index + 1, 1]
        if len(tail) > 1:
            self.ax3d.plot(tail[:, 0], tail[:, 1], tail[:, 2], color="#ef4444", alpha=0.55, linewidth=1.2)
        self.ax3d.legend(loc="upper left", fontsize=8)

    def _draw_projection(self, result: SimulationResult, index: int) -> None:
        path = result.positions_m[: index + 1, 1]
        self.ax2d.plot(path[:, 0], path[:, 1], color="#2563eb", linewidth=1.2)
        self.ax2d.scatter([path[-1, 0]], [path[-1, 1]], color="#dc2626", s=32)
        self.ax2d.set_xlabel("x / m")
        self.ax2d.set_ylabel("y / m")
        self.ax2d.set_title("俯视投影与预测轨迹")
        self.ax2d.grid(alpha=0.25)
        self.ax2d.set_aspect("equal", adjustable="box")
        lengths = result.string_lengths_m[index]
        error = np.max(np.abs(lengths - np.asarray([s.rest_length_m for s in result.scene.strings])))
        self.vars["frame_status"].set(
            f"t = {result.time_s[index]:.3f} s · 绳长最大偏差 {error * 1000:.2f} mm · "
            f"总能量 {result.total_energy_J[index]:.4f} J"
        )

    def close(self) -> None:
        self.playing = False
        for callback_id in (self.poll_id, self.tick_id):
            if callback_id is not None:
                try:
                    self.after_cancel(callback_id)
                except tk.TclError:
                    pass
        self.destroy()


__all__ = ["SimulationWindow"]




