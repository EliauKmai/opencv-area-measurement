"""
示例脚本：直接调用 measure_area 处理单张图片。

适合你在调参/对比效果时快速运行，不走命令行解析。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from area_measure import measure_area  # noqa: E402


if __name__ == "__main__":
    # show_steps=True 会显示每一步的中间结果窗口，便于观察分割/形态学是否合适。
    measure_area("data/p1.jpg", show_steps=True)

