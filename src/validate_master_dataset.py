"""Entrada de compatibilidade para :mod:`src.datasets.validate_master_dataset`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.validate_master_dataset", run_name="__main__", alter_sys=True)
else:
    from src.datasets import validate_master_dataset as implementation

    sys.modules[__name__] = implementation
