from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGE_OUTPUT = Path(__file__).resolve().parents[1] / "output"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from problems.problem2.analysis import main


if __name__ == "__main__":
    main(output_dir=STAGE_OUTPUT)
