"""Run the full Claude pipeline from a clean checkout:  python claude_implementation/run_all.py"""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
for s in ["data_cleaning.py", "eda.py", "random_forest.py", "xgboost_model.py",
          "compare_models.py", "sensitivity.py", "../tests/verify_results.py"]:
    print(f"\n######## {s}", flush=True)
    subprocess.run([sys.executable, "-W", "ignore", str(here / s)], check=True, cwd=here.parent)
