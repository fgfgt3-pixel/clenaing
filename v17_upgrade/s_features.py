"""
S_* (Second-based) feature generation for V17 upgrade pipeline

Generates time-window features based on 1-second resampled data.
Implements future leakage prevention via shift(1) pipeline.
"""

import pandas as pd
import numpy as np
from typing import List
from . import time_windows


def compute_s_features(df: pd.DataFrame, windows: List[int] = [5, 10, 30, 45]) -> pd.DataFrame:
    """
    Generate all S_* features for given time windows

    Args:
        df: Input DataFrame (DatetimeIndex, symbol column required)
        windows: List of window sizes in seconds

    Returns:
        DataFrame with S_* features added
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    if 'symbol' not in df.columns:
        raise ValueError("DataFrame must have 'symbol' column")

    result = df.copy()

    # Process each symbol separately
    def process_symbol(gdf):
        # Resample to 1-second (with shift(1) applied)
        sec_df = time_windows.resample_1s(gdf)

        # Generate features for each window
        for w in windows:
            gdf = _add_s_features_window(gdf, sec_df, w)

        # Add 1-second extreme features
        gdf = _add_s_extremes(gdf, sec_df)

        return gdf

    result = result.groupby('symbol', group_keys=False).apply(process_symbol)

    return result


def _add_s_features_window(tick_df: pd.DataFrame, sec_df: pd.DataFrame, w: int) -> pd.DataFrame:
    """
    Add S_* features for specific time window

    Args:
        tick_df: Original tick DataFrame
        sec_df: 1-second resampled DataFrame (already shifted)
        w: Window size in seconds

    Returns:
        DataFrame with S_*_{w}s features added
    """
    # Helper: rolling aggregation with time-based window
    def roll_mean(col):
        return sec_df[col].rolling(f'{w}s', min_periods=1, closed='right').mean()

    def roll_std(col):
        return sec_df[col].rolling(f'{w}s', min_periods=2, closed='right').std()

    def roll_sum(col):
        return sec_df[col].rolling(f'{w}s', min_periods=1, closed='right').sum()

    # 1. S_levels_touched: unique price levels (tick-size snapping + nunique)
    if 'midprice' in sec_df.columns:
        # Estimate tick size
        diffs = sec_df['midprice'].diff().abs().replace(0, pd.NA).dropna()
        tick_size = float(diffs.quantile(0.10)) if len(diffs) >= 10 else 1.0

        # Snap to grid
        if pd.notna(tick_size) and tick_size > 0:
            snapped = (sec_df['midprice'] / tick_size).round()
        else:
            snapped = sec_df['midprice']

        # Count unique levels in window
        levels = snapped.rolling(f'{w}s', min_periods=1, closed='right').apply(
            lambda x: pd.Series(x).nunique(), raw=False
        )

        # Align back to tick timeline
        tick_df[f'S_levels_touched_{w}s'] = levels.reindex(tick_df.index, method='ffill')

    # 2. S_uptick_streak_len: run-length of consecutive upward seconds
    if 'midprice' in sec_df.columns:
        from datetime import timedelta

        price = sec_df['midprice'].to_numpy()
        up = (np.diff(price, prepend=price[0]) > 0).astype(np.int8)
        times = sec_df.index.to_pydatetime()

        # Calculate full run-length
        run = np.zeros(len(up), dtype=np.int32)
        for i in range(1, len(up)):
            run[i] = run[i-1] + 1 if up[i] else 0

        # Truncate runs to window
        run_w = run.copy()
        for i in range(len(run)):
            if run_w[i] == 0:
                continue
            start = i - run_w[i] + 1
            while start <= i and (times[i] - times[start]) > timedelta(seconds=w):
                start += 1
            run_w[i] = max(0, i - start + 1)

        streak = pd.Series(run_w, index=sec_df.index, dtype='int32')
        tick_df[f'S_uptick_streak_len_{w}s'] = streak.reindex(tick_df.index, method='ffill')

    # 3. S_depth_depletion_L1_3: average depth change rate
    depth_cols = ['bid1_qty', 'ask1_qty', 'bid2_qty', 'ask2_qty', 'bid3_qty', 'ask3_qty']
    if all(c in sec_df.columns for c in depth_cols):
        total_depth = sum(sec_df[c] for c in depth_cols)
        depth_change = total_depth.pct_change().abs()
        depletion = roll_mean(depth_change)
        tick_df[f'S_depth_depletion_L1_3_{w}s'] = depletion.reindex(tick_df.index, method='ffill')

    # 4. S_sweep_ratio: volume / depth ratio
    if 'volume' in sec_df.columns and 'bid1_qty' in sec_df.columns and 'ask1_qty' in sec_df.columns:
        depth_L1 = sec_df['bid1_qty'] + sec_df['ask1_qty']
        sweep = sec_df['volume'] / (depth_L1 + 1e-6)
        sweep_ratio = roll_mean(sweep)
        tick_df[f'S_sweep_ratio_{w}s'] = sweep_ratio.reindex(tick_df.index, method='ffill')

    # 5. S_trade_size_entropy: volume standard deviation as entropy proxy
    if 'volume' in sec_df.columns:
        entropy = roll_std('volume')
        tick_df[f'S_trade_size_entropy_{w}s'] = entropy.reindex(tick_df.index, method='ffill')

    # 6. S_intertrade_time_CV: coefficient of variation of tick intervals
    # Approximate using time gaps
    time_gaps = sec_df.index.to_series().diff().dt.total_seconds()
    cv_mean = time_gaps.rolling(f'{w}s', min_periods=1, closed='right').mean()
    cv_std = time_gaps.rolling(f'{w}s', min_periods=2, closed='right').std()
    cv = cv_std / (cv_mean + 1e-6)
    tick_df[f'S_intertrade_time_CV_{w}s'] = cv.reindex(tick_df.index, method='ffill')

    # 7. S_cancel_to_trade_ratio_proxy: use volume change as proxy
    if 'volume' in sec_df.columns:
        vol_change = sec_df['volume'].rolling(f'{w}s', min_periods=1, closed='right').apply(
            lambda x: x.std() / (x.mean() + 1e-6) if len(x) > 1 else 0, raw=False
        )
        tick_df[f'S_cancel_to_trade_ratio_proxy_{w}s'] = vol_change.reindex(tick_df.index, method='ffill')

    # 8. S_imbalance_persistence_L1_3: average absolute imbalance
    if 'imbalance_1s' in sec_df.columns:
        imb_persist = sec_df['imbalance_1s'].abs().rolling(f'{w}s', min_periods=1, closed='right').mean()
        tick_df[f'S_imbalance_persistence_L1_3_{w}s'] = imb_persist.reindex(tick_df.index, method='ffill')

    # 9. S_spread_change: spread change rate
    if 'spread' in sec_df.columns:
        spread_ch = sec_df['spread'].pct_change().abs()
        spread_change = roll_mean(spread_ch)
        tick_df[f'S_spread_change_{w}s'] = spread_change.reindex(tick_df.index, method='ffill')

    return tick_df


def _add_s_extremes(tick_df: pd.DataFrame, sec_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 1-second extreme features

    Args:
        tick_df: Original tick DataFrame
        sec_df: 1-second resampled DataFrame

    Returns:
        DataFrame with extreme features added
    """
    # S_max_upr_1s: maximum upward price ratio
    if 'up_tape_ratio' in sec_df.columns:
        tick_df['S_max_upr_1s'] = sec_df['up_tape_ratio'].reindex(tick_df.index, method='ffill')

    # S_min_depth_L1_3_1s: minimum depth
    depth_cols = ['bid1_qty', 'ask1_qty', 'bid2_qty', 'ask2_qty', 'bid3_qty', 'ask3_qty']
    if all(c in sec_df.columns for c in depth_cols):
        total_depth = sum(sec_df[c] for c in depth_cols)
        tick_df['S_min_depth_L1_3_1s'] = total_depth.reindex(tick_df.index, method='ffill')

    # S_max_cancel_1s_proxy: use volume as proxy (ALWAYS use _proxy suffix)
    if 'volume' in sec_df.columns:
        tick_df['S_max_cancel_1s_proxy'] = sec_df['volume'].reindex(tick_df.index, method='ffill')

    return tick_df
