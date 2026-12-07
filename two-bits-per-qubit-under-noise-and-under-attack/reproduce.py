"""Runs the four scripts of this folder in order and writes what they print to results/.

c1_sdp.py and c1_runs.py write data/; c1_check.py checks it against closed forms and
exact probabilities; c1_figures.py draws figures/.

Usage: python reproduce.py
"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
(here / "results").mkdir(exist_ok=True)
failed = False
for name in ("c1_sdp", "c1_runs", "c1_check", "c1_figures"):
    run = subprocess.run([sys.executable, str(here / f"{name}.py")], capture_output=True, text=True, encoding="utf-8", cwd=here)
    (here / "results" / f"{name}.log").write_text(run.stdout, encoding="utf-8", newline="\n")
    lines = [line for line in run.stdout.splitlines() if "checks passed" in line or line.startswith("saved ")]
    summary = ", ".join(lines) if lines else run.stderr.strip()[-300:]
    print(f"{name}: exit {run.returncode}; {summary}")
    failed = failed or run.returncode != 0
sys.exit(1 if failed else 0)
