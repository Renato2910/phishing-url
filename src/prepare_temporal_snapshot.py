"""Entrada de compatibilidade para :mod:`src.datasets.prepare_temporal_snapshot`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.datasets.prepare_temporal_snapshot", run_name="__main__", alter_sys=True)
else:
    from src.datasets import prepare_temporal_snapshot as implementation

    sys.modules[__name__] = implementation
