"""Small launcher: execute the shared tool at its declared local path."""
import argparse
from pathlib import Path
import subprocess
import sys


def consume(consumer, lock, tool):
    consumer, lock, tool = Path(consumer).resolve(), Path(lock).resolve(), Path(tool).resolve()
    subprocess.run([sys.executable, str(tool), '--consumer', str(consumer),
                    '--lock', str(lock), '--output', str(consumer / 'builds/deps')], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--consumer', required=True, type=Path)
    p.add_argument('--lock', required=True, type=Path)
    p.add_argument('--tool', required=True, type=Path)
    args = p.parse_args()
    consume(args.consumer, args.lock, args.tool)
