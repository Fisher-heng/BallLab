# BallLab 项目现状与技术说明

> 本文件供接手者（ChatGPT 或其他编码代理）快速理解现状。事实性结论均来自本机测试或已保存的验证文件；未验证的内容会明确标注。

## 1. 项目位置与数据位置

- 代码与文档：`D:\ChatgptWorkspace\projects\balllab`
- 独立 Python 环境：`D:\ChatgptWorkspace\projects\balllab\.venv`（迁移后新建）
- 原始实验视频（未随项目迁移，仍在原处）：
  - `C:\Users\zhou\Desktop\课业\物理实验导论\相位trail`（5 个 1080×1920、120 fps 的 HEVC 视频）
  - `C:\Users\zhou\Desktop\课业\物理实验导论\自主实验\非线性`（2 个后续新增视频，未验证）
- 参考资料（未迁移）：
  - `C:\Users\zhou\Desktop\课业\物理实验导论\自主实验\中期报告资料`
- 项目根目录有 `sample_videos`、`非线性`、`中期报告资料` 三个目录链接（junction）指向上述位置；它们被 `.gitignore` 忽略，复制/压缩项目后会失效。
- 视频、参考资料、`.venv`、构建缓存和发布 ZIP 都不应提交到 GitHub。

## 2. 功能概览

- 固定相机视频中的小球二维轨迹提取。
- 针对红白球＋彩色贴纸：默认自动寻找首帧紧凑高饱和色块，之后用色相、外观、形状、运动连续性跟踪。
- 手动框选运动区域与首帧球心；支持深色、亮色、彩色模式。
- 去头：从指定秒数开始分析，背景与颜色模型也以该起点初始化。
- 平面内坐标轴旋转，可在任意标定帧点选夹绳点定轴、单独用同高度标尺换算长度，也可同时定轴和标长。绿色夹线端点由用户复核。比例与轴参考各自按视频保存，不能校正透视。
- x(t)/y(t) 分量图、二维轨迹、时间着色、归一化、等宽比例、时间窗口拖动。
- 自动共同周期建议；数据不可靠时退回全时段，不强行配平。
- 单频相位拟合与按目标初相位差选窗。
- 本地人工标注工具与误差评估。
- 可选 OpenAI 兼容视觉接口，仅上传一张分析起始帧，需逐次确认；Key 仅保存在本次运行内存。
- 参数与策略导出为 JSON/CSV/PNG。

## 3. 关键数据结构和约定

### 3.1 跟踪

`TrackingConfig`（`balllab/tracking.py`）：

```text
mode: auto | dark | bright | color      默认 auto
roi: (x, y, w, h) 原图像素，固定区域
seed: (x, y) 原图像素，分析起始帧上的球心
sample_step: 每 N 帧处理一次
max_width: 处理图像最长边上限（默认 960，输出仍还原原图）
min_area / max_area_ratio: 前景连通域面积约束
start_seconds: 去头起始秒（非负，默认 0）
```

`TrackResult`：

```text
time, x, y, confidence, fps, width, height, source, fps_inferred,
tracking_strategy: generic | seeded_template | seeded_hue | auto_hue,
color_gate_enabled: bool,
auto_acquired: bool
ambiguous_samples: int  # 全段因身份存疑而留空的采样点数
```

坐标约定：`x` 向右，`y` 向下，均为原图像素；时间戳是从去头起点到视频结尾的原视频绝对时间 `帧号 / fps`。

### 3.2 自动彩色贴纸获取

- 无种子时，`auto`/`color` 模式尝试从分析起始帧获取一个紧凑高饱和连通域。
- 需满足面积、形状、亮度边缘、候选间隔等条件；候选不明确返回 `None`。
- `auto` 回退 `generic` 并在 GUI 标“需选点”；`color` 模式由 GUI 要求先手选。
- 自动获取输出的是色块质心，不保证等于整个球的几何中心。
- 失败风险：同色衣物/物体、遮挡、失饱和、贴纸过小、反光。

### 3.3 分析

- `dominant_frequency`：FFT、Hann 窗、去线性趋势；拒绝非均匀采样与不可靠峰。
- `choose_window`：在 x、y 各自整数周期附近寻找共同窗口；优先短窗口，边界误差 ≤0.04 周期。
- 仅对频率估计副本补 ≤0.10 s 短缺口；绘图与导出保留原始缺失。
- 主频/选窗结果不可靠时 `automatic=False`，界面显示全时段并提示手动选窗。
- 不修改真实频率，不强行让曲线闭合。

### 3.4 相位

`estimate_phase(t, x, y, start, end, reference_time)`：

- 输入须为数学坐标（y 向上）；GUI 会先取 `-result.y` 再旋转。
- 对每轴分别估计主频，拟合 `offset + linear drift + A cos(2πf(t-ref)+φ)`。
- 返回 `phase_difference_pi = (φy − φx)/π`，范围约 [-1, 1)，并返回 `fx, fy, r2_x, r2_y, observed_fraction`。
- 拒绝：区间过短、采样不均匀、缺失 >20%、连续分析段不足 2 周期、振幅过小、R²<0.5。
- **频率不同时普通相位差随时间变化，不是固定的 1:2 锁相量**。
- 相位是模型估计，不是直接测量。

`choose_phase_window(t, x, y, fit_start, fit_end, duration, target_pi, tolerance_pi=0.1)`：

- 在整段拟合区间内搜索实际采样起点，要求预测相位误差 ≤ 容差；找不到抛 `ValueError`。
- 起点对齐采样，参考时刻为起点；不插值、不改频率、不保证闭合。

`rotate_coordinates(x, y, angle_degrees)`：

- 输入数学坐标，坐标轴逆时针旋转角度；返回旋转后坐标；NaN 成对保留。
- GUI 在居中、归一化、平滑之前旋转；原始 CSV 不旋转。

## 4. GUI 与 AI 状态

- Tk 主界面，后台线程处理队列，主线程更新。
- 每个视频独立保存：配置、结果、去头、旋转角、选点来源、AI 状态。
- AI 状态：未调用 / 上传中 / 等待确认 / 已应用 / 取消 / 失败；结果详情显示实际策略与来源。
- AI 仅辅助一张分析起始帧；后续逐帧本地执行；无逐帧 AI 重定位。
- 更换去头起点会清除旧种子，避免把旧帧坐标用于新起点。
- 导出 `parameters.json` 记录实际策略、`color_gate_enabled`、`auto_acquired`、`seed_source`、`axes_rotation_degrees`。

## 5. 已验证结果（务必保留限定条件）

### 5.1 自动化测试

- 2026-12-02 全量 75 项通过。此前标记为预期失败的平行错位干扰场景已改为常规回归，并要求球再现后 40 帧全部恢复。
- GUI 冒烟、AI 模拟服务冒烟、独立 EXE 启动自检均通过。
- 测试通过不等于真实视频准确率。

### 5.2 真实视频抽样

标签来源：AI 代理查看放大网格后的**目视粗估**，不是独立人类标注；每轴经验不确定度约 ±6 px，不是置信区间；首帧参与初始化，不是独立测试。误跟阈值 >20 px。

| 视频/配置 | 对齐帧 | 漏检 | 误跟 | 中位误差 | p90 |
|---|---:|---:|---:|---:|---:|
| 51936 旧方法（同种子/ROI/step4） | 9 | 0 | 8 | 536.76 px | 624.52 px |
| 51936 新方法（同条件） | 9 | 0 | 0 | 3.55 px | 4.50 px |
| 51936 默认全画面无种子 step1 | 11 | 0 | 0 | 3.55 px | 5.30 px |
| 52013 新方法 step2 | 10 | 0 | 0 | 1.88 px | 3.69 px |
| 44709 新方法 step4 | 10 | 0 | 0 | 3.74 px | 5.12 px |
| 52219 新方法 step4 | 5 | 0 | 0 | 2.78 px | 3.95 px |

- 52321 首帧被手指部分遮挡，标为 uncertain，未跑整段。
- 这些是极少抽样，没有真实完全遮挡样本，不能外推全片。
- 旧 51936 结果中大量点集中在横杆附近，是错误的同条件对照。

### 5.3 速度

- 51936 单进程、OpenCV 单线程、同配置：旧 74.94 s，新 80.76 s（约慢 7.8%）。
- 另一默认全画面逐帧运行 128.54 s；并发测试/构建会影响计时，不能据此宣称提速。

### 5.4 遮挡期间的身份判别

旧版基线：理想固定背景下，球遮挡 15 帧，同色干扰物在真值路径上方 16 px 平行运动：

- 遮挡期间 15/15 帧输出干扰物；
- 球恢复后 40/40 帧仍跟干扰物，误差 16 px；
- 误跟时启发式置信度中位数约 0.986；
- 无干扰时恢复后 0/40 误跟、0/40 漏检。

本轮在相同场景下保留了全部 15 个缺失，恢复后 40 帧全部回到球上，误差 <1 px。稳定轨迹出现突跳时，跟踪器暂存竞争候选，避免其污染目标速度和外观。真实小球急转弯也可能触发留空。若同外观干扰物精确接替原路径，则仍会持续给出坐标。对默认配置的 51936 真实视频已重跑；11 个既有目视粗标点的中位误差仍为 3.55 px，未覆盖真实完全遮挡。

## 6. 三维力学模拟器

- `balllab/simulation.py` 提供通用质点—绳/弹簧—电机力场景和固定步长 RK4 积分器。
- `simulate_y_pendulum` 建立三维 Y 形摆场景，包含有质量中央节点、摆球、两根上绳、下绳、重力、二次空气阻力、线性阻尼和可选电机周期力。
- `balllab/simulation_ui.py` 提供参数输入、空气阻力和电机滑块、三维示意、俯视投影和场景器件开关。
- 桌面、斜面、导轨和小车当前作为可视化器件加入场景，电机已接入当前 Y 形摆动力学。
- 模拟器只使用界面输入参数，不读取或上传实验视频。

## 7. 验证边界与禁止事项

- 没有真实外部视觉模型调用记录；AI 接口仅对本地模拟 HTTP 服务验证。不得声称真实模型定位准确。
- 未保存/上传 API Key；不要把 Key 写入文件、日志、导出或仓库。
- 不得把 AI 目视粗标说成人类真值；不得把抽样指标说成全片准确率。
- 不得为让图好看而补线、插值、平滑原始测量或修改频率。
- 不得降低既有测试阈值来掩盖回归。
- 真实视频未随项目迁移；需要时从原路径只读访问，不要修改原压缩包。
- 透视矫正、相机标定、多目标身份识别、逐帧 AI 标注均未实现。

## 8. 常用命令

在 `D:\ChatgptWorkspace\projects\balllab`：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\smoke_gui.py
.\.venv\Scripts\python.exe tools\smoke_ai_gui.py
.\.venv\Scripts\python.exe main.py
```

打包：

```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --windowed --onedir --name BallLab --collect-data matplotlib main.py
.\.venv\Scripts\python.exe tools\smoke_executable.py
.\.venv\Scripts\python.exe tools\package_release.py
```

## 9. Git

- 远程：`https://github.com/Fisher-heng/BallLab.git`
- 最近提交：`ed47d21 Add 3-D mechanics simulator with motor drive`
- 本地提交身份：`Fisher-heng <Fisher-heng@users.noreply.github.com>`（仅仓库本地）
- `.gitignore` 已忽略视频、ZIP、EXE、`.venv`、`validation/`、`deliverables/`、课业资料和文档。

## 10. 建议的后续优先级

1. 收集真实遮挡、近距离交叉与急转弯样本，独立标注遮挡前后身份，分别统计错跟、漏检及恢复延迟。继续保留无干扰对照。
2. 用真实、用户授权的视觉模型验证首帧定位；记录费用与失败，不默认上传。
3. 增加真实人工标注，按帧计算真实误差、漏检、误跟和遮挡恢复；当前只有 AI 粗标抽样。
4. 性能：HEVC 解码、ROI、候选筛选；不能在未说明的情况下牺牲准确率。
5. GUI：大视频预览、批量进度、错误提示、相位/选窗的可解释性。
6. 为 `start_seconds` 与标注工具的采样对齐保留回归测试。
