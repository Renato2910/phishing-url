"""Entrada de compatibilidade para :mod:`src.datasets.data_loader`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.data_loader", run_name="__main__", alter_sys=True)
else:
    from src.datasets import data_loader as implementation

    sys.modules[__name__] = implementation
