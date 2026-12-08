"""Entrada de compatibilidade para :mod:`src.features.lexical_features`."""

import sys

from src.features import lexical_features as implementation

sys.modules[__name__] = implementation
