# 基于 OpenCV 的物体面积测量系统（硬币标定）

本项目使用“硬币参照物”进行像素标定，估算同一张图片中目标物体的实际面积（cm²）。

## 项目结构

```text
.
├─ src/area_measure/          # 核心算法（可复用）
├─ scripts/                   # 可直接运行的脚本（入口/示例）
├─ data/                      # 示例图片（请把 p1.jpg/p2.jpg 放这里并提交到 GitHub）
├─ outputs/                   # 输出目录（默认不提交）
├─ requirements.txt
└─ README.md
```

## 环境依赖

- Python 3.8+
- OpenCV（opencv-python）
- NumPy
- scikit-learn

安装：

```bash
pip install -r requirements.txt
```

## 准备图片

把图片放到 `data/` 下：

- `data/p1.jpg`
- `data/p2.jpg`

拍摄建议（越符合越稳定）：
- 同一张图中包含硬币与被测物体
- 背景尽量干净、光照均匀
- 硬币尽量不要与物体粘连（如果粘连，程序会尝试用圆检测兜底）

## 运行方式

### 1) 命令行入口（推荐）

```bash
python scripts/main.py
```

指定图片、关闭中间窗口：

```bash
python scripts/main.py -i data/p1.jpg --no-show
```

指定硬币真实面积（cm²）：

```bash
python scripts/main.py -i data/p2.jpg --coin-area 4.90 --no-show
```

### 2) 示例脚本

```bash
python scripts/demo_p1.py
```

## 输出说明

程序会打印：
- 硬币像素面积 `s0`
- 物体像素面积 `s1`
- 物体实际面积 `area_cm2`

换算公式：

\[
area\_{cm^2} = \frac{s1}{s0} \times coin\_area\_{cm^2}
\]

## 常见问题

### 只检测到 1 个轮廓怎么办？

当硬币与物体粘连、或分割把两者连成一块时，外轮廓可能不足 2 个。此时程序会尝试用 `HoughCircles` 检测硬币圆作为兜底。

