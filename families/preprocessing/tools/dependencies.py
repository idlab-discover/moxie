"""Run the shared assembler against a manifest's declared live source paths."""
from pathlib import Path
import sys

ASSEMBLER = Path(__file__).resolve().parents[3] / 'shared/assembly/tools/assemble_family.py'


def assembly_command(consumer, lock=None):
    consumer = Path(consumer).resolve()
    manifest = Path(lock).resolve() if lock else consumer / 'DEPENDENCIES.json'
    return [sys.executable, str(ASSEMBLER), '--consumer', str(consumer),
            '--lock', str(manifest), '--output', str(consumer / 'builds/deps')]
