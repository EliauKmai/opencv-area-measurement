"""
命令行入口（从 src/ 载入核心算法）。

用法示例：
- 直接运行（会弹窗显示中间步骤）：python scripts/main.py
- 指定图片并关闭弹窗：python scripts/main.py -i data/p1.jpg --no-show
- 指定硬币真实面积：python scripts/main.py -i data/p2.jpg --coin-area 4.90
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许直接运行 scripts/ 下的脚本而无需安装包：把 <repo>/src 加入 sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from area_measure import main_cli  # noqa: E402


if __name__ == "__main__":
    main_cli()

