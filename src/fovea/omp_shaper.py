"""Compatibility facade re-exporting the clean modular `fovea.shaper` package."""
from fovea import shaper as _shaper
from fovea.shaper import *  # noqa: F401, F403

__all__ = list(_shaper.__all__)
