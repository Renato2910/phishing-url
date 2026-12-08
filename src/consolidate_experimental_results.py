"""Entrada de compatibilidade para :mod:`src.evaluation.consolidate_experimental_results`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.evaluation.consolidate_experimental_results", run_name="__main__", alter_sys=True)
else:
    from src.evaluation import consolidate_experimental_results as implementation

    sys.modules[__name__] = implementation
