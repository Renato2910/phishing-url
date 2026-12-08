"""Entrada de compatibilidade para :mod:`src.features.validate_lexical_features`."""

import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("src.features.validate_lexical_features", run_name="__main__", alter_sys=True)
else:
    from src.features import validate_lexical_features as implementation

    sys.modules[__name__] = implementation
