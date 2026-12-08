"""Entrada de compatibilidade para :mod:`src.datasets.split_data`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.split_data", run_name="__main__", alter_sys=True)
else:
    from src.datasets import split_data as implementation

    sys.modules[__name__] = implementation
