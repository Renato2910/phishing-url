"""Entrada de compatibilidade para :mod:`src.datasets.prepare_temporal_recent_dataset`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.prepare_temporal_recent_dataset", run_name="__main__", alter_sys=True)
else:
    from src.datasets import prepare_temporal_recent_dataset as implementation

    sys.modules[__name__] = implementation
