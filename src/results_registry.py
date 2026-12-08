"""Entrada de compatibilidade para :mod:`src.training.results_registry`."""

import sys

from src.training import results_registry as implementation

sys.modules[__name__] = implementation
