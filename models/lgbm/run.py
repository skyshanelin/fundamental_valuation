r"""用法（專案根目錄）：.\.venv\Scripts\python.exe models\lgbm\run.py --stage tune|test [--target log_mcap]"""
import sys
from pathlib import Path

import model  # 同資料夾的 model.py

from fv.runner import run

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run(model, Path(__file__).resolve().parent)
