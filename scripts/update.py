#!/usr/bin/env python3
"""Fetch what changed, refit if a gameweek has finished, write the projections.

    python3 scripts/update.py           # what `fpl` runs before opening the app
    python3 scripts/update.py --refit   # refit even if no new gameweek
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import pipeline  # noqa: E402

if __name__ == "__main__":
    pipeline.run(force_refit="--refit" in sys.argv)
