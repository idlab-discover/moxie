"""Delegate the child tasks to the focused live-source family runner."""
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    family = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, family / 'tools/check.py', f'ridge_cv-{sys.argv[1]}'],
                   cwd=family, check=True)
