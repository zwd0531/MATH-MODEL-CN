"""问题2正式运行入口。"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 允许从项目根目录直接执行本文件。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from problems.problem2.analysis import main


if __name__ == "__main__":
    main()
