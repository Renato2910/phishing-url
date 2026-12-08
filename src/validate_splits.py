"""Entrada de compatibilidade para :mod:`src.datasets.validate_splits`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.validate_splits", run_name="__main__", alter_sys=True)
else:
    from src.datasets import validate_splits as implementation

    sys.modules[__name__] = implementation
