"""
V17 Tick Data Upgrade Pipeline

A standalone module for upgrading 47-column tick data to 126-column V17 schema.

Key features:
- Future leakage prevention via shift(1) and closed='right'
- S_* features: Second-based time-window features
- T_* features: Tick-based variable-window features
- Unified naming: 'midprice' only, 'S_max_cancel_1s_proxy' standard

Usage:
    python -m v17_upgrade.cli upgrade --in INPUT.csv --out OUTPUT.csv
"""

__version__ = '17.0.0'
__author__ = 'V17 Pipeline Team'

from . import schema
from . import time_windows
from . import s_features
from . import t_features
from . import quality

__all__ = [
    'schema',
    'time_windows',
    's_features',
    't_features',
    'quality'
]
