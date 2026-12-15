"""Small 3-D mechanics engine used by the BallLab simulation window.

The engine is deliberately independent of Tk and Matplotlib. A scene consists of
point masses, fixed anchors, unilateral spring/string elements and periodic motor
forces. The Y-pendulum factory builds a three-dimensional, nonlinear scene with a
massive junction and a massive ball. No video or user data is read by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


Vector = np.ndarray


@dataclass(frozen=True)
class PointMass:
    """One dynamic point mass in metres, kilograms and seconds."""

    name: str
    mass_kg: float
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_area_m2: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0:
            raise ValueError("质点质量必须为正数")
        if len(self.position_m) != 3 or len(self.velocity_mps) != 3:
            raise ValueError("位置和速度必须是三维向量")
        if not math.isfinite(self.drag_area_m2) or self.drag_area_m2 < 0:
            raise ValueError("迎风面积必须为非负数")


@dataclass(frozen=True)
class StringElement:
    """A damped string or spring between a point and an anchor/point.

    ``a`` and ``b`` are point indices. ``None`` denotes a fixed anchor, whose
    position is supplied by ``anchor_a_m`` or ``anchor_b_m``. A tensile-only
    element models a string. Set it false for a spring that can also compress.
    """

    name: str
    a: int | None
    b: int | None
    rest_length_m: float
    stiffness_Npm: float
    damping_Nspm: float = 0.0
    tensile_only: bool = True
    anchor_a_m: tuple[float, float, float] | None = None
    anchor_b_m: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.a is None and self.anchor_a_m is None:
            raise ValueError("固定端 a 缺少坐标")
        if self.b is None and self.anchor_b_m is None:
            raise ValueError("固定端 b 缺少坐标")
        if self.rest_length_m <= 0 or self.stiffness_Npm < 0 or self.damping_Nspm < 0:
            raise ValueError("绳长、刚度和阻尼参数无效")


@dataclass(frozen=True)
class MotorForce:
    """Sinusoidal force applied to one point, modelling a motor/actuator."""

    target: int
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    amplitude_N: float = 0.0
    frequency_hz: float = 0.0
    phase_rad: float = 0.0

    def unit_axis(self) -> Vector:
        axis = np.asarray(self.axis, dtype=float)
        length = float(np.linalg.norm(axis))
        if length <= 0:
            raise ValueError("电机方向不能为零向量")
        return axis / length


@dataclass(frozen=True)
class MechanicsScene:
    points: tuple[PointMass, ...]
    strings: tuple[StringElement, ...]
    motors: tuple[MotorForce, ...] = ()
    gravity_mps2: float = 9.81
    air_density_kgpm3: float = 1.225
    drag_coefficient: float = 0.47
    linear_damping_Nspm: float = 0.0
    wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("场景至少需要一个运动质点")
        if self.gravity_mps2 < 0 or self.air_density_kgpm3 < 0:
            raise ValueError("重力和空气密度必须为非负数")
        if self.drag_coefficient < 0 or self.linear_damping_Nspm < 0:
            raise ValueError("阻力参数必须为非负数")
        n = len(self.points)
        for spring in self.strings:
            for index in (spring.a, spring.b):
                if index is not None and not 0 <= index < n:
                    raise ValueError("绳端质点索引超出范围")
        for motor in self.motors:
            if not 0 <= motor.target < n:
                raise ValueError("电机目标质点索引超出范围")
            motor.unit_axis()


@dataclass
class SimulationResult:
    """Time series and diagnostics returned by :func:`simulate_scene`."""

    time_s: np.ndarray
    positions_m: np.ndarray
    velocities_mps: np.ndarray
    string_lengths_m: np.ndarray
    string_tensions_N: np.ndarray
    kinetic_energy_J: np.ndarray
    potential_energy_J: np.ndarray
    motor_power_W: np.ndarray
    scene: MechanicsScene
    labels: tuple[str, ...]

    @property
    def total_energy_J(self) -> np.ndarray:
        return self.kinetic_energy_J + self.potential_energy_J

    def point_index(self, name: str) -> int:
        try:
            return self.labels.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc


@dataclass(frozen=True)
class YPendulumParameters:
    """User-facing parameters for the three-dimensional Y-shaped pendulum."""

    upper_span_m: float = 0.40
    upper_length_m: float = 0.34
    lower_length_m: float = 0.55
    node_mass_kg: float = 0.020
    ball_mass_kg: float = 0.030
    upper_stiffness_Npm: float = 900.0
    lower_stiffness_Npm: float = 1200.0
    string_damping_Nspm: float = 0.04
    gravity_mps2: float = 9.81
    drag_coefficient: float = 0.47
    air_density_kgpm3: float = 1.225
    ball_diameter_m: float = 0.020
    node_drag_area_m2: float = 0.0004
    linear_damping_Nspm: float = 0.0
    initial_node_y_m: float = 0.0
    initial_node_vy_mps: float = 0.0
    initial_ball_x_m: float = 0.06
    initial_ball_y_m: float = 0.03
    initial_ball_vx_mps: float = 0.0
    initial_ball_vy_mps: float = 0.0
    motor_enabled: bool = False
    motor_axis: str = "x"
    motor_force_N: float = 0.0
    motor_frequency_hz: float = 40.0
    motor_phase_rad: float = 0.0
    duration_s: float = 15.0
    dt_s: float = 1.0 / 600.0
    wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Keep the original upper_length_m as the default for both arms.
    left_upper_length_m: float | None = None
    right_upper_length_m: float | None = None

    @property
    def upper_lengths_m(self) -> tuple[float, float]:
        left = self.upper_length_m if self.left_upper_length_m is None else self.left_upper_length_m
        right = self.upper_length_m if self.right_upper_length_m is None else self.right_upper_length_m
        return left, right

    def junction_geometry(self) -> tuple[float, float]:
        """Return the axial offset and radius of the intersection of the arm spheres."""
        left, right = self.upper_lengths_m
        span = self.upper_span_m
        if not abs(left - right) < span < left + right:
            raise ValueError("夹点间距必须大于两上绳长度之差的绝对值，且小于两绳长度之和")
        offset = (left - right) * (left + right) / (2 * span)
        radius = math.sqrt((left + right - span) * (left + right + span)
                           * (span + left - right) * (span - left + right)) / (2 * span)
        return offset, radius

    def validate(self) -> None:
        left, right = self.upper_lengths_m
        positive = {
            "上方夹距": self.upper_span_m,
            "左上绳长度": left,
            "右上绳长度": right,
            "下绳长度": self.lower_length_m,
            "节点质量": self.node_mass_kg,
            "摆球质量": self.ball_mass_kg,
            "上绳刚度": self.upper_stiffness_Npm,
            "下绳刚度": self.lower_stiffness_Npm,
            "球直径": self.ball_diameter_m,
            "模拟时长": self.duration_s,
            "积分步长": self.dt_s,
        }
        for label, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label}必须为正数")
        _, radius = self.junction_geometry()
        if self.initial_ball_x_m**2 + self.initial_ball_y_m**2 >= self.lower_length_m**2:
            raise ValueError("摆球初始水平偏移超过下绳长度")
        if not abs(self.initial_node_y_m) < radius:
            raise ValueError("节点初始横向偏移超过上绳几何范围")
        if self.gravity_mps2 < 0 or self.drag_coefficient < 0 or self.air_density_kgpm3 < 0:
            raise ValueError("重力、阻力系数和空气密度必须为非负数")
        if self.string_damping_Nspm < 0 or self.linear_damping_Nspm < 0:
            raise ValueError("阻尼必须为非负数")
        if self.motor_force_N < 0 or self.motor_frequency_hz < 0:
            raise ValueError("电机力和频率必须为非负数")
        if self.motor_axis not in {"x", "y", "z"}:
            raise ValueError("电机方向必须为 x、y 或 z")
        if self.dt_s > 0.02:
            raise ValueError("积分步长过大，可能漏掉高频运动")
        if self.duration_s / self.dt_s > 120_000:
            raise ValueError("模拟点数过多，请缩短时长或增大积分步长")


def _initial_y_geometry(params: YPendulumParameters) -> tuple[Vector, Vector, Vector, Vector]:
    node_x, radius = params.junction_geometry()
    node_y = params.initial_node_y_m
    node_z = -math.sqrt((radius - node_y) * (radius + node_y))
    node = np.array([node_x, node_y, node_z], dtype=float)
    node_velocity = np.array(
        [0.0, params.initial_node_vy_mps, -node_y * params.initial_node_vy_mps / node_z],
        dtype=float,
    )

    bx, by = params.initial_ball_x_m, params.initial_ball_y_m
    lower_z = -math.sqrt(max(params.lower_length_m**2 - bx**2 - by**2, 1e-12))
    relative = np.array([bx, by, lower_z], dtype=float)
    relative_velocity_z = -(
        bx * params.initial_ball_vx_mps + by * params.initial_ball_vy_mps
    ) / lower_z
    relative_velocity = np.array(
        [params.initial_ball_vx_mps, params.initial_ball_vy_mps, relative_velocity_z],
        dtype=float,
    )
    return node, node_velocity, node + relative, node_velocity + relative_velocity


def build_y_pendulum_scene(params: YPendulumParameters) -> MechanicsScene:
    """Create a full 3-D Y-pendulum scene with a massive junction."""

    params.validate()
    node, node_velocity, ball, ball_velocity = _initial_y_geometry(params)
    half_span = params.upper_span_m / 2
    left, right = params.upper_lengths_m
    anchors = ((-half_span, 0.0, 0.0), (half_span, 0.0, 0.0))
    ball_area = math.pi * (params.ball_diameter_m / 2) ** 2
    points = (
        PointMass("节点", params.node_mass_kg, tuple(node), tuple(node_velocity), params.node_drag_area_m2),
        PointMass("摆球", params.ball_mass_kg, tuple(ball), tuple(ball_velocity), ball_area),
    )
    strings = (
        StringElement(
            "左上绳", None, 0, left, params.upper_stiffness_Npm,
            params.string_damping_Nspm, True, anchor_a_m=anchors[0],
        ),
        StringElement(
            "右上绳", None, 0, right, params.upper_stiffness_Npm,
            params.string_damping_Nspm, True, anchor_a_m=anchors[1],
        ),
        StringElement(
            "下绳", 0, 1, params.lower_length_m, params.lower_stiffness_Npm,
            params.string_damping_Nspm, True,
        ),
    )
    motors: tuple[MotorForce, ...] = ()
    if params.motor_enabled and params.motor_force_N > 0 and params.motor_frequency_hz > 0:
        axis = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[params.motor_axis]
        motors = (MotorForce(0, axis, params.motor_force_N, params.motor_frequency_hz, params.motor_phase_rad),)
    return MechanicsScene(
        points=points,
        strings=strings,
        motors=motors,
        gravity_mps2=params.gravity_mps2,
        air_density_kgpm3=params.air_density_kgpm3,
        drag_coefficient=params.drag_coefficient,
        linear_damping_Nspm=params.linear_damping_Nspm,
        wind_mps=params.wind_mps,
    )


def _point_state(state: Vector, index: int) -> tuple[Vector, Vector]:
    offset = index * 6
    return state[offset : offset + 3], state[offset + 3 : offset + 6]


def _endpoint(scene: MechanicsScene, state: Vector, spring: StringElement, side: str) -> tuple[Vector, Vector | None]:
    index = getattr(spring, side)
    if index is None:
        anchor = getattr(spring, f"anchor_{side}_m")
        return np.asarray(anchor, dtype=float), None
    position, velocity = _point_state(state, index)
    return position, velocity


def _forces_and_diagnostics(scene: MechanicsScene, t: float, state: Vector) -> tuple[Vector, np.ndarray, np.ndarray, float]:
    n = len(scene.points)
    forces = np.zeros((n, 3), dtype=float)
    lengths = np.zeros(len(scene.strings), dtype=float)
    tensions = np.zeros(len(scene.strings), dtype=float)
    motor_power = 0.0
    wind = np.asarray(scene.wind_mps, dtype=float)

    for i, point in enumerate(scene.points):
        position, velocity = _point_state(state, i)
        del position
        forces[i, 2] -= point.mass_kg * scene.gravity_mps2
        if point.drag_area_m2 > 0 and scene.air_density_kgpm3 > 0 and scene.drag_coefficient > 0:
            relative_velocity = velocity - wind
            speed = float(np.linalg.norm(relative_velocity))
            forces[i] -= (
                0.5 * scene.air_density_kgpm3 * scene.drag_coefficient
                * point.drag_area_m2 * speed * relative_velocity
            )
        if scene.linear_damping_Nspm > 0:
            forces[i] -= scene.linear_damping_Nspm * velocity

    for i, spring in enumerate(scene.strings):
        pa, va = _endpoint(scene, state, spring, "a")
        pb, vb = _endpoint(scene, state, spring, "b")
        delta = pb - pa
        length = float(np.linalg.norm(delta))
        lengths[i] = length
        if length <= 1e-12:
            continue
        direction = delta / length
        relative_speed = 0.0 if va is None and vb is None else float(
            np.dot((vb if vb is not None else 0.0) - (va if va is not None else 0.0), direction)
        )
        tension = spring.stiffness_Npm * (length - spring.rest_length_m) + spring.damping_Nspm * relative_speed
        if spring.tensile_only:
            tension = max(0.0, tension) if length >= spring.rest_length_m else 0.0
        tensions[i] = tension
        force = tension * direction
        if spring.a is not None:
            forces[spring.a] += force
        if spring.b is not None:
            forces[spring.b] -= force

    for motor in scene.motors:
        _, velocity = _point_state(state, motor.target)
        force = motor.amplitude_N * math.sin(2 * math.pi * motor.frequency_hz * t + motor.phase_rad) * motor.unit_axis()
        forces[motor.target] += force
        motor_power += float(np.dot(force, velocity))

    return forces.reshape(-1), lengths, tensions, motor_power


def _derivative(scene: MechanicsScene, t: float, state: Vector) -> Vector:
    forces, _, _, _ = _forces_and_diagnostics(scene, t, state)
    derivative = np.zeros_like(state)
    for i, point in enumerate(scene.points):
        offset = i * 6
        derivative[offset : offset + 3] = state[offset + 3 : offset + 6]
        force_offset = i * 3
        derivative[offset + 3 : offset + 6] = forces[force_offset : force_offset + 3] / point.mass_kg
    return derivative


def _rk4_step(scene: MechanicsScene, t: float, state: Vector, dt: float) -> Vector:
    k1 = _derivative(scene, t, state)
    k2 = _derivative(scene, t + dt / 2, state + dt * k1 / 2)
    k3 = _derivative(scene, t + dt / 2, state + dt * k2 / 2)
    k4 = _derivative(scene, t + dt, state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def _energy(scene: MechanicsScene, state: Vector, lengths: np.ndarray) -> tuple[float, float]:
    kinetic = 0.0
    potential = 0.0
    for i, point in enumerate(scene.points):
        position, velocity = _point_state(state, i)
        kinetic += 0.5 * point.mass_kg * float(np.dot(velocity, velocity))
        potential += point.mass_kg * scene.gravity_mps2 * float(position[2])
    for spring, length in zip(scene.strings, lengths):
        extension = length - spring.rest_length_m
        if spring.tensile_only:
            extension = max(0.0, extension)
        potential += 0.5 * spring.stiffness_Npm * extension * extension
    return kinetic, potential


def simulate_scene(scene: MechanicsScene, duration_s: float, dt_s: float) -> SimulationResult:
    """Integrate a scene with fixed-step fourth-order Runge--Kutta."""

    if duration_s <= 0 or dt_s <= 0 or duration_s / dt_s > 120_000:
        raise ValueError("模拟时长或积分步长无效")
    count = int(math.floor(duration_s / dt_s)) + 1
    n = len(scene.points)
    state = np.zeros(n * 6, dtype=float)
    for i, point in enumerate(scene.points):
        offset = i * 6
        state[offset : offset + 3] = point.position_m
        state[offset + 3 : offset + 6] = point.velocity_mps

    time = np.arange(count, dtype=float) * dt_s
    positions = np.zeros((count, n, 3), dtype=float)
    velocities = np.zeros((count, n, 3), dtype=float)
    lengths = np.zeros((count, len(scene.strings)), dtype=float)
    tensions = np.zeros_like(lengths)
    kinetic = np.zeros(count, dtype=float)
    potential = np.zeros(count, dtype=float)
    motor_power = np.zeros(count, dtype=float)

    for frame, t in enumerate(time):
        positions[frame] = state.reshape(n, 6)[:, :3]
        velocities[frame] = state.reshape(n, 6)[:, 3:]
        _, lengths[frame], tensions[frame], motor_power[frame] = _forces_and_diagnostics(scene, float(t), state)
        kinetic[frame], potential[frame] = _energy(scene, state, lengths[frame])
        if frame + 1 < count:
            state = _rk4_step(scene, float(t), state, dt_s)

    return SimulationResult(
        time_s=time,
        positions_m=positions,
        velocities_mps=velocities,
        string_lengths_m=lengths,
        string_tensions_N=tensions,
        kinetic_energy_J=kinetic,
        potential_energy_J=potential,
        motor_power_W=motor_power,
        scene=scene,
        labels=tuple(point.name for point in scene.points),
    )


def simulate_y_pendulum(params: YPendulumParameters) -> SimulationResult:
    """Build and integrate the Y-pendulum scene."""

    params.validate()
    return simulate_scene(build_y_pendulum_scene(params), params.duration_s, params.dt_s)


__all__ = [
    "MechanicsScene",
    "MotorForce",
    "PointMass",
    "SimulationResult",
    "StringElement",
    "YPendulumParameters",
    "build_y_pendulum_scene",
    "simulate_scene",
    "simulate_y_pendulum",
]



