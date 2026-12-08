"""Entrada de compatibilidade para :mod:`src.evaluation.select_recall_thresholds`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.evaluation.select_recall_thresholds", run_name="__main__", alter_sys=True)
else:
    from src.evaluation import select_recall_thresholds as implementation

    sys.modules[__name__] = implementation
