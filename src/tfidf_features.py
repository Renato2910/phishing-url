"""Entrada de compatibilidade para :mod:`src.features.tfidf_features`."""

import sys

from src.features import tfidf_features as implementation

sys.modules[__name__] = implementation
