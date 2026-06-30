# TEM Nanoparticle Shell Analyzer

**TEM 纳米颗粒内核与外膜自动测量、标尺识别和人工校正工具**  
Automatic TEM nanoparticle core/shell measurement, scale-bar calibration, and manual review.

![Manual review interface](docs/screenshots/manual-review-ui.png)

## 中文说明

该工具用于分析 TEM 图像中的纳米颗粒，自动识别黑色内核、浅色外膜和图像标尺，并计算内核宽度、外膜宽度及单侧膜厚。识别结果可以在浏览器中逐张检查、拖动测量线、删除误检、补充漏检并重新标定。

### 主要功能

- 自动检测椭圆/棒状和方形颗粒。
- 自动读取每张图的标尺文字与标尺像素长度，逐图计算 `nm/px`。
- 测量内核宽度、外膜宽度和膜厚：`(outer - inner) / 2`。
- 测量线跟随颗粒自身方向，不依赖整张图片的水平/垂直方向。
- 支持“有膜”和“允许无膜”两类识别模式。
- 后台逐张识别；第一张完成后即可开始人工校正。
- 支持拖动端点、删除/恢复、手动新增两条线或无膜单线。
- 实时自动保存，支持打开历史标定任务。
- 导出 CSV、Excel 和膜厚分布结果。

### 技术实现

- **Python + OpenCV + NumPy**：图像预处理、轮廓提取、形态学操作和测量。
- **实例分割**：可选用 ImageDataExtractor `ParticleSegmenter` 辅助筛选颗粒区域。
- **几何拟合**：椭圆拟合、`minAreaRect` 旋转矩形和局部轮廓分析，用于确定颗粒自身方向。
- **灰度剖面采样**：沿内核短轴多位置采样，估计外膜边界并过滤不对称结果。
- **标尺识别**：底部标尺横线检测、文字模板匹配和逐图 `nm/px` 校准。
- **HTML5 Canvas + Vanilla JavaScript**：浏览器交互式标注、缩放和实时绘制。
- **Python ThreadingHTTPServer**：本地 API、文件服务和后台渐进式识别。
- **OpenPyXL**：生成包含最终结果、全部记录和统计摘要的 Excel 工作簿。

### 安装与运行

```powershell
cd AuNRs_SiO2_0430_0501_package
python -m pip install -r requirements.txt
python code/manual_review_app.py
```

然后打开：<http://127.0.0.1:8000>

Windows 也可以双击 `start_manual_review.bat`。

精准椭圆/混合模式需要 ImageDataExtractor 的 `ParticleSegmenter` 代码和模型放在：

```text
external_tools/imagedataextractor/imagedataextractor/
```

不使用该模型时，可使用快速方块检测及基础 OpenCV 测量流程。

### 使用流程

1. 选择一个或多个 `.tif/.tiff/.png/.jpg` 文件，或选择整个文件夹。
2. 选择识别模式并开始识别。
3. 后台逐张处理；在左侧打开已完成的图片。
4. 确认右侧每张图的 `scale_nm`、`scale_bar_px` 和 `nm_per_pixel`。
5. 拖动测量线端点，或手动新增/删除记录。
6. 导出最终 CSV/Excel 结果。

![Detection overlay](docs/screenshots/detection-overlay-small.png)

## English

This local application measures nanoparticle cores and shells in TEM images. It detects particles and scale bars, converts pixels to nanometers per image, estimates shell boundaries, and provides an interactive browser-based review workflow.

### Features

- Detects elliptical/rod-like and square particles.
- Calibrates every image independently from its scale-bar label and pixel length.
- Measures core width, outer width, and one-sided shell thickness.
- Aligns measurement lines with each particle's local orientation.
- Provides shell-only and optional no-shell detection modes.
- Processes images incrementally in the background.
- Supports endpoint dragging, deletion/restoration, and manual annotations.
- Autosaves edits and reopens previous review runs.
- Exports CSV, XLSX, and thickness-density results.

### Stack and methods

- Python, OpenCV, NumPy
- Optional ImageDataExtractor particle instance segmentation
- Ellipse fitting and rotated minimum-area rectangles
- Multi-profile grayscale edge sampling for shell estimation
- Scale-bar line detection and label template matching
- HTML5 Canvas and vanilla JavaScript
- Python `ThreadingHTTPServer` and background workers
- OpenPyXL report generation

### Data privacy

Raw TEM images, customer data, generated runs, archives, and large model files are intentionally excluded from this repository. The screenshots contain only representative examples of the workflow.

## Repository structure

```text
code/                    Python detection, measurement, and local server
manual_review/index.html Browser review interface
scale_templates/         Scale-label templates
docs/screenshots/        README screenshots
start_manual_review.bat  Windows launcher
```

## License

No license has been assigned yet. Contact the repository owner before commercial reuse.
