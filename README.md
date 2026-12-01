# BallLab 小球轨迹实验室

Windows 桌面程序，用于从固定相机视频提取小球二维运动轨迹、查看 x(t)/y(t)、绘制二维轨迹并辅助选择李萨如共同周期窗口。

> 项目已迁移到 `D:\ChatgptWorkspace\projects\balllab`。原始视频与课业参考资料仍在原处，路径见 [数据与资料路径](数据与资料路径.md)。首次接手请先读 [PROJECT_STATE.md](PROJECT_STATE.md)；给 ChatGPT 的现成交接提示词见 [HANDOFF_PROMPT_CHATGPT.md](HANDOFF_PROMPT_CHATGPT.md)。

## 当前版本重点

- 对带彩色贴纸的小球，默认会尝试在分析起始帧寻找紧凑的高饱和彩色区域，并使用色相与运动连续性跟踪。
- 自动候选不明确时会回退到通用跟踪并在界面提示“需选点”；可手动框选运动区域并点击贴纸中心。
- 支持去头（从指定秒数开始分析）、平面坐标轴旋转、x(t)/y(t)、自动共同周期、单频相位差与按相位选窗。
- 缺失帧保留为 `NaN`，不会为了好看自动补线或修改真实频率。
- 导出包含原始像素坐标、选定窗口坐标、参数、实际跟踪策略、选点来源和旋转角。
- `tools/annotate_truth.py` 提供本地人工球心抽样和误差评估工具。

## 运行

推荐 Windows 10/11、Python 3.11 或 3.12：

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements-lock.txt
.\.venv\Scripts\python.exe main.py
```

也可以运行 `启动程序.bat`。需要无 Python 环境时，请使用发布的文件夹式 Windows 压缩包；解压整个目录后运行其中的 `BallLab.exe`，不要单独移动 EXE。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\smoke_gui.py
.\.venv\Scripts\python.exe tools\smoke_ai_gui.py
```

最近一次：73 项测试，72 通过、1 项预期失败。预期失败明确记录“遮挡后出现外观相同干扰物时，身份无法仅凭当前画面安全判定”的已知限制；高置信度或高有效率都不是准确率。

## 数据与隐私

本仓库不包含原始实验视频、`.venv`、构建缓存、EXE/ZIP 发布物或 API Key。视觉接口只有在用户确认后才上传单张分析起始帧；Key 仅保存在当前运行内存中，不写入配置、导出或日志。不要把个人视频或密钥提交到仓库。

## 验证边界

真实视频抽样、AI 目视粗标、已知负面结果和中文说明见 [验证说明](验证说明.md) 与 [PROJECT_STATE](PROJECT_STATE.md)。少量抽样不能替代逐帧人工真值；使用前请通过“视频核对”检查轨迹，尤其是手部接近、横杆交叉和遮挡恢复阶段。

项目用于实验辅助，不替代独立误差分析或物理模型验证。
