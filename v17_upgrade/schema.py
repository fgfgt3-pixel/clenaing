"""
Schema management for V17 upgrade pipeline

Handles column renaming, validation, and reordering to 126-column target schema.
"""

import pandas as pd
from typing import Tuple, Dict

# Column rename mapping
RENAME_MAP = {
    "time": "ts",
    "stock_code": "symbol",
    "mid_price": "midprice"
}

# Target 126 columns in exact order
TARGET_COLUMNS = [
    "ts", "symbol", "current_price", "volume", "ma5", "rsi14", "disparity", "stoch_k",
    "stoch_d", "vol_ratio", "z_vol", "obv_delta", "spread", "bid_ask_imbalance",
    "accel_delta", "ret_1s", "ask1", "ask2", "ask3", "ask4", "ask5", "bid1", "bid2",
    "bid3", "bid4", "bid5", "ask1_qty", "ask2_qty", "ask3_qty", "ask4_qty", "ask5_qty",
    "bid1_qty", "bid2_qty", "bid3_qty", "bid4_qty", "bid5_qty", "z_vol_1s", "midprice",
    "ticks_per_sec", "inter_trade_time", "microprice", "microprice_slope", "up_tape_ratio",
    "imbalance_1s", "spread_narrowing", "OFI_1s", "ret_accel", "is_halt", "is_missing",
    "quality_flag",
    # S_* features (4 windows × 9 metrics + 3 extremes)
    "S_levels_touched_5s", "S_uptick_streak_len_5s", "S_depth_depletion_L1_3_5s",
    "S_sweep_ratio_5s", "S_trade_size_entropy_5s", "S_intertrade_time_CV_5s",
    "S_cancel_to_trade_ratio_proxy_5s", "S_imbalance_persistence_L1_3_5s", "S_spread_change_5s",
    "S_levels_touched_10s", "S_uptick_streak_len_10s", "S_depth_depletion_L1_3_10s",
    "S_sweep_ratio_10s", "S_trade_size_entropy_10s", "S_intertrade_time_CV_10s",
    "S_cancel_to_trade_ratio_proxy_10s", "S_imbalance_persistence_L1_3_10s", "S_spread_change_10s",
    "S_levels_touched_30s", "S_uptick_streak_len_30s", "S_depth_depletion_L1_3_30s",
    "S_sweep_ratio_30s", "S_trade_size_entropy_30s", "S_intertrade_time_CV_30s",
    "S_cancel_to_trade_ratio_proxy_30s", "S_imbalance_persistence_L1_3_30s", "S_spread_change_30s",
    "S_levels_touched_45s", "S_uptick_streak_len_45s", "S_depth_depletion_L1_3_45s",
    "S_sweep_ratio_45s", "S_trade_size_entropy_45s", "S_intertrade_time_CV_45s",
    "S_cancel_to_trade_ratio_proxy_45s", "S_imbalance_persistence_L1_3_45s", "S_spread_change_45s",
    "S_max_upr_1s", "S_min_depth_L1_3_1s", "S_max_cancel_1s_proxy",
    # T_* features (4 windows × 9 metrics)
    "T_levels_touched_5s", "T_uptick_streak_len_5s", "T_depth_depletion_L1_3_5s",
    "T_sweep_ratio_5s", "T_trade_size_entropy_5s", "T_intertrade_time_CV_5s",
    "T_cancel_to_trade_ratio_proxy_5s", "T_imbalance_persistence_L1_3_5s", "T_spread_change_5s",
    "T_levels_touched_10s", "T_uptick_streak_len_10s", "T_depth_depletion_L1_3_10s",
    "T_sweep_ratio_10s", "T_trade_size_entropy_10s", "T_intertrade_time_CV_10s",
    "T_cancel_to_trade_ratio_proxy_10s", "T_imbalance_persistence_L1_3_10s", "T_spread_change_10s",
    "T_levels_touched_30s", "T_uptick_streak_len_30s", "T_depth_depletion_L1_3_30s",
    "T_sweep_ratio_30s", "T_trade_size_entropy_30s", "T_intertrade_time_CV_30s",
    "T_cancel_to_trade_ratio_proxy_30s", "T_imbalance_persistence_L1_3_30s", "T_spread_change_30s",
    "T_levels_touched_45s", "T_uptick_streak_len_45s", "T_depth_depletion_L1_3_45s",
    "T_sweep_ratio_45s", "T_trade_size_entropy_45s", "T_intertrade_time_CV_45s",
    "T_cancel_to_trade_ratio_proxy_45s", "T_imbalance_persistence_L1_3_45s", "T_spread_change_45s",
    "ret_1tick"
]


def apply_rename(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply column renaming according to RENAME_MAP

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with renamed columns
    """
    return df.rename(columns=RENAME_MAP)


def ensure_base_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure quality/status flags exist, create if missing

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with guaranteed flag columns
    """
    if 'is_halt' not in df.columns:
        df['is_halt'] = 0
    if 'is_missing' not in df.columns:
        df['is_missing'] = 0
    if 'quality_flag' not in df.columns:
        df['quality_flag'] = 0

    return df


def reorder_to_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Reorder columns to match TARGET_COLUMNS and generate report

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (reordered DataFrame, report dict)
    """
    report = {
        'total_columns': len(df.columns),
        'target_columns': len(TARGET_COLUMNS),
        'missing_columns': [],
        'extra_columns': [],
        'matched_columns': 0
    }

    # Find missing and extra columns
    current_cols = set(df.columns)
    target_cols = set(TARGET_COLUMNS)

    report['missing_columns'] = sorted(target_cols - current_cols)
    report['extra_columns'] = sorted(current_cols - target_cols)
    report['matched_columns'] = len(target_cols & current_cols)

    # Reorder: keep only TARGET_COLUMNS that exist, in target order
    existing_target_cols = [c for c in TARGET_COLUMNS if c in df.columns]
    df_reordered = df[existing_target_cols].copy()

    return df_reordered, report


def validate_basic(df: pd.DataFrame) -> Dict:
    """
    Basic validation: check for NaN, inf, and value ranges

    Args:
        df: Input DataFrame

    Returns:
        Validation report dictionary
    """
    report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'nan_counts': {},
        'inf_counts': {},
        'numeric_ranges': {}
    }

    # NaN counts per column
    nan_counts = df.isna().sum()
    report['nan_counts'] = nan_counts[nan_counts > 0].to_dict()

    # Inf counts for numeric columns
    numeric_cols = df.select_dtypes(include=['float', 'int']).columns
    for col in numeric_cols:
        inf_count = (~df[col].isna() & (df[col].abs() == float('inf'))).sum()
        if inf_count > 0:
            report['inf_counts'][col] = inf_count

    # Basic range statistics for numeric columns (sample)
    sample_cols = ['midprice', 'volume', 'spread'] if all(c in df.columns for c in ['midprice', 'volume', 'spread']) else []
    for col in sample_cols:
        if col in df.columns:
            report['numeric_ranges'][col] = {
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': float(df[col].mean())
            }

    return report
