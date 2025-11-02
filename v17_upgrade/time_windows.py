"""
Time window utilities for V17 upgrade pipeline

Provides EMA, resampling, and tick window estimation functions.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def ema(series: pd.Series, halflife: float = 8) -> pd.Series:
    """
    Exponential moving average with specified halflife

    Args:
        series: Input series
        halflife: EMA halflife parameter

    Returns:
        Smoothed series
    """
    return series.ewm(halflife=halflife, adjust=False).mean()


def resample_1s(gdf: pd.DataFrame) -> pd.DataFrame:
    """
    Resample symbol group to 1-second intervals

    Args:
        gdf: DataFrame for single symbol (with DatetimeIndex)

    Returns:
        1-second resampled DataFrame with shift(1) applied for future leakage prevention
    """
    if not isinstance(gdf.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    # Resample to 1s, closed='right' prevents future leakage
    resampled = gdf.resample('1s', closed='right', label='right').agg({
        'midprice': 'last',
        'volume': 'sum',
        'spread': 'mean',
        'bid1_qty': 'mean',
        'ask1_qty': 'mean',
        'bid2_qty': 'mean',
        'ask2_qty': 'mean',
        'bid3_qty': 'mean',
        'ask3_qty': 'mean',
        'up_tape_ratio': 'mean',
        'imbalance_1s': 'mean'
    })

    # Forward fill to propagate last known values
    resampled = resampled.ffill()

    # Apply shift(1) to prevent same-second look-ahead bias
    # This ensures we only use confirmed past values
    resampled = resampled.shift(1)

    return resampled


def estimate_tick_window(
    df: pd.DataFrame,
    seconds: int,
    halflife: float = 8,
    cap: Tuple[int, int] = (1, 4000)
) -> pd.Series:
    """
    Estimate tick window size based on ticks_per_sec

    Args:
        df: Input DataFrame with 'ticks_per_sec' column
        seconds: Window size in seconds
        halflife: EMA halflife for smoothing
        cap: (min, max) bounds for tick window

    Returns:
        Integer series of estimated tick counts per window
    """
    if 'ticks_per_sec' not in df.columns:
        raise ValueError("DataFrame must contain 'ticks_per_sec' column")

    # Smooth ticks_per_sec using EMA
    smoothed = ema(df['ticks_per_sec'], halflife=halflife)

    # Calculate tick window: ticks/sec × seconds
    tick_window = (smoothed * seconds).round().astype(int)

    # Clip to valid range
    tick_window = tick_window.clip(lower=cap[0], upper=cap[1])

    return tick_window
