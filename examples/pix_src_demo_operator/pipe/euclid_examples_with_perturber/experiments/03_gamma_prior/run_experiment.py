"""Compare two gamma priors on the same B image and upstream checkpoints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import run

FITS = [('B_arc_peak', 'refined'), ('B_arc_peak', 'wide')]

if __name__ == '__main__':
    run(__file__, FITS)
