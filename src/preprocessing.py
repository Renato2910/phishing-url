"""Entrada de compatibilidade para :mod:`src.datasets.preprocessing`."""

import sys

from src.datasets import preprocessing as implementation

sys.modules[__name__] = implementation
