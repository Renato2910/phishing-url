"""Entrada de compatibilidade para :mod:`src.evaluation.evaluate_official_test`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.evaluation.evaluate_official_test", run_name="__main__", alter_sys=True)
else:
    from src.evaluation import evaluate_official_test as implementation

    sys.modules[__name__] = implementation
