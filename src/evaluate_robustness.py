"""Entrada de compatibilidade para :mod:`src.evaluation.evaluate_robustness`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.evaluation.evaluate_robustness", run_name="__main__", alter_sys=True)
else:
    from src.evaluation import evaluate_robustness as implementation

    sys.modules[__name__] = implementation
