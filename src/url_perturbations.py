"""Entrada de compatibilidade para :mod:`src.evaluation.url_perturbations`."""

import sys

from src.evaluation import url_perturbations as implementation

sys.modules[__name__] = implementation
