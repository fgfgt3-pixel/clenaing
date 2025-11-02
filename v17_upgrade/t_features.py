"""
T_* (Tick-based) feature generation for V17 upgrade pipeline

Generates variable tick window features using deque-based single-pass algorithm.
IMPORTANT: Only use 'midprice' column name (never 'mid_price').
"""

import pandas as pd
import numpy as np
from collections import deque
from typing import List
from . import time_windows


def compute_t_features(df: pd.DataFrame, windows: List[int] = [5, 10, 30, 45], halflife: float = 8) -> pd.DataFrame:
    """
    Generate all T_* features for given time windows

    Args:
        df: Input DataFrame (DatetimeIndex, symbol, midprice, ticks_per_sec required)
        windows: List of window sizes in seconds
        halflife: EMA halflife for tick window estimation

    Returns:
        DataFrame with T_* features added
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    if 'symbol' not in df.columns:
        raise ValueError("DataFrame must have 'symbol' column")

    if 'midprice' not in df.columns:
        raise ValueError("DataFrame must have 'midprice' column")

    if 'ticks_per_sec' not in df.columns:
        raise ValueError("DataFrame must have 'ticks_per_sec' column for tick window estimation")

    result = df.copy()

    # Process each symbol separately
    def process_symbol(gdf):
        for w in windows:
            gdf = _add_t_features_window(gdf, w, halflife)
        return gdf

    result = result.groupby('symbol', group_keys=False).apply(process_symbol)

    return result


def _add_t_features_window(df: pd.DataFrame, w: int, halflife: float) -> pd.DataFrame:
    """
    Add T_* features for specific time window using variable tick window

    Args:
        df: DataFrame for single symbol
        w: Window size in seconds
        halflife: EMA halflife

    Returns:
        DataFrame with T_*_{w}s features added
    """
    # Estimate tick window size for this time window
    tick_window = time_windows.estimate_tick_window(df, w, halflife=halflife)

    n = len(df)

    # Initialize feature arrays
    features = {
        f'T_levels_touched_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_uptick_streak_len_{w}s': np.zeros(n, dtype=np.int32),
        f'T_depth_depletion_L1_3_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_sweep_ratio_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_trade_size_entropy_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_intertrade_time_CV_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_cancel_to_trade_ratio_proxy_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_imbalance_persistence_L1_3_{w}s': np.full(n, np.nan, dtype=np.float32),
        f'T_spread_change_{w}s': np.full(n, np.nan, dtype=np.float32)
    }

    # Extract arrays for faster access
    midprice = df['midprice'].to_numpy()
    volume = df['volume'].to_numpy() if 'volume' in df.columns else None
    spread = df['spread'].to_numpy() if 'spread' in df.columns else None
    bid1_qty = df['bid1_qty'].to_numpy() if 'bid1_qty' in df.columns else None
    ask1_qty = df['ask1_qty'].to_numpy() if 'ask1_qty' in df.columns else None
    imbalance = df['imbalance_1s'].to_numpy() if 'imbalance_1s' in df.columns else None

    # Deques for sliding window
    price_window = deque()
    volume_window = deque() if volume is not None else None
    spread_window = deque() if spread is not None else None
    depth_window = deque() if bid1_qty is not None and ask1_qty is not None else None
    imbalance_window = deque() if imbalance is not None else None

    # Single-pass computation
    for i in range(n):
        window_size = tick_window.iloc[i]

        # Add current values
        price_window.append(midprice[i])
        if volume_window is not None and not np.isnan(volume[i]):
            volume_window.append(volume[i])
        if spread_window is not None and not np.isnan(spread[i]):
            spread_window.append(spread[i])
        if depth_window is not None and not np.isnan(bid1_qty[i]) and not np.isnan(ask1_qty[i]):
            depth_window.append(bid1_qty[i] + ask1_qty[i])
        if imbalance_window is not None and not np.isnan(imbalance[i]):
            imbalance_window.append(imbalance[i])

        # Maintain window size
        while len(price_window) > window_size:
            price_window.popleft()
            if volume_window is not None and len(volume_window) > 0:
                volume_window.popleft()
            if spread_window is not None and len(spread_window) > 0:
                spread_window.popleft()
            if depth_window is not None and len(depth_window) > 0:
                depth_window.popleft()
            if imbalance_window is not None and len(imbalance_window) > 0:
                imbalance_window.popleft()

        # Compute features
        if len(price_window) > 0:
            # 1. T_levels_touched: unique price levels (tick-snapping + nunique)
            prices = np.array(price_window)
            diffs = np.diff(prices)
            tick_size = np.percentile(np.abs(diffs[diffs != 0]), 10) if len(diffs[diffs != 0]) >= 10 else 1.0
            if tick_size > 0:
                snapped = np.round(prices / tick_size)
                features[f'T_levels_touched_{w}s'][i] = len(np.unique(snapped))
            else:
                features[f'T_levels_touched_{w}s'][i] = len(np.unique(prices))

            # 2. T_uptick_streak_len: consecutive upward ticks
            streak = 0
            for j in range(len(prices) - 1, 0, -1):
                if prices[j] > prices[j-1]:
                    streak += 1
                else:
                    break
            features[f'T_uptick_streak_len_{w}s'][i] = streak

        # 3. T_depth_depletion_L1_3
        if depth_window is not None and len(depth_window) > 1:
            depths = np.array(depth_window)
            depth_changes = np.abs(np.diff(depths)) / (depths[:-1] + 1e-6)
            features[f'T_depth_depletion_L1_3_{w}s'][i] = np.mean(depth_changes)

        # 4. T_sweep_ratio
        if volume_window is not None and depth_window is not None and len(volume_window) > 0 and len(depth_window) > 0:
            vols = np.array(volume_window)
            depths = np.array(depth_window)
            sweep = vols / (depths + 1e-6)
            features[f'T_sweep_ratio_{w}s'][i] = np.mean(sweep)

        # 5. T_trade_size_entropy (std as proxy)
        if volume_window is not None and len(volume_window) > 1:
            vols = np.array(volume_window)
            features[f'T_trade_size_entropy_{w}s'][i] = np.std(vols)

        # 6. T_intertrade_time_CV (approximation)
        if len(price_window) > 1:
            # Use window size as proxy for time span
            avg_interval = window_size / len(price_window)
            cv = 1.0 / np.sqrt(len(price_window))  # Simplified CV
            features[f'T_intertrade_time_CV_{w}s'][i] = cv

        # 7. T_cancel_to_trade_ratio_proxy
        if volume_window is not None and len(volume_window) > 1:
            vols = np.array(volume_window)
            ratio = np.std(vols) / (np.mean(vols) + 1e-6)
            features[f'T_cancel_to_trade_ratio_proxy_{w}s'][i] = ratio

        # 8. T_imbalance_persistence_L1_3
        if imbalance_window is not None and len(imbalance_window) > 0:
            imbs = np.array(imbalance_window)
            features[f'T_imbalance_persistence_L1_3_{w}s'][i] = np.mean(np.abs(imbs))

        # 9. T_spread_change
        if spread_window is not None and len(spread_window) > 1:
            spreads = np.array(spread_window)
            spread_changes = np.abs(np.diff(spreads)) / (spreads[:-1] + 1e-6)
            features[f'T_spread_change_{w}s'][i] = np.mean(spread_changes)

    # Add features to DataFrame
    for feat_name, feat_vals in features.items():
        df[feat_name] = feat_vals

    return df
