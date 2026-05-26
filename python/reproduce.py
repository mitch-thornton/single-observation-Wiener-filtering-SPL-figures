#!/usr/bin/env python3
"""
reproduce.py
============

Reads the shipped CSVs in ../data/results/ and produces the four figures of
the paper as PDF and PNG files in ./figures_out/. This is the simplest path
for a reader who wants to see the canonical figures from the canonical data
without running the full simulation.

Usage:
    python reproduce.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot import main  # noqa: E402

if __name__ == "__main__":
    main()
