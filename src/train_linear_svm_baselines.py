"""Entrada de compatibilidade para :mod:`src.training.train_linear_svm_baselines`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.training.train_linear_svm_baselines", run_name="__main__", alter_sys=True)
else:
    from src.training import train_linear_svm_baselines as implementation

    sys.modules[__name__] = implementation
