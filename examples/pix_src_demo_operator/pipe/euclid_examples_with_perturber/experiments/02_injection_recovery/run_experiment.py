"""Blind recovery at three positions plus a smooth-only fit at C."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import run

FITS = [('Original', 'refined'), ('A_arc_center', 'refined'), ('B_arc_peak', 'refined')]

if __name__ == '__main__':
    run(__file__, FITS, compare_residuals=True)
