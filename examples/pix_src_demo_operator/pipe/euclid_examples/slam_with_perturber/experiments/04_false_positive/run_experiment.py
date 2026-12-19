"""Run the positive and zero-strength controls independently with wide gamma."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import run

FITS = [('B_arc_peak', 'wide'), ('D_no_subhalo', 'wide')]

if __name__ == '__main__':
    run(__file__, FITS)
