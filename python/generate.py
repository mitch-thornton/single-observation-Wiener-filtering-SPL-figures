#!/usr/bin/env python3
"""
generate.py
===========

User-facing wrapper around make_data.py for generating new data with custom
parameters. Same effect as running make_data.py with arguments, but with a
shorter and more discoverable interface for users who only want to vary one
parameter at a time.

Examples:
    python generate.py                   # canonical run, all four figures
    python generate.py --seed 31         # different seed
    python generate.py --trials 5000     # more trials, smoother curves
    python generate.py --fig 2 --quick   # only Fig 2, fast iteration

Output: writes new CSVs to ../data/results/, overwriting the canonical files.
If you want to keep the originals, copy them first or pass --data-root.
"""

import sys
import os

# Delegate everything to make_data.main()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_data import main  # noqa: E402

if __name__ == "__main__":
    main()
