"""Entrada de compatibilidade para :mod:`src.evaluation.threshold_selection`."""

import sys

from src.evaluation import threshold_selection as implementation

sys.modules[__name__] = implementation
