"""Entrada de compatibilidade para :mod:`src.evaluation.evaluate_temporal_generalization`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.evaluation.evaluate_temporal_generalization", run_name="__main__", alter_sys=True)
else:
    from src.evaluation import evaluate_temporal_generalization as implementation

    sys.modules[__name__] = implementation
