"""
T_* 지표 생성 (틱 기반)

틱 단위 파생 후 시간창 롤링
S_*와 동일 항목을 틱 관점에서 계산
"""

from typing import List, Optional
import pandas as pd
import numpy as np

from time_windows import (
    rolling_sum_secs,
    rolling_mean_secs,
    rolling_std_secs,
    rolling_max_secs,
    rolling_min_secs,
    rolling_count_secs
)


# --- Helper functions for tick size estimation and snapping ---
def _estimate_tick_size(series: pd.Series) -> float:
    """
    Estimate tick size from price series

    Args:
        series: Price series

    Returns:
        Estimated tick size (10th percentile of non-zero differences)
    """
    diffs = pd.to_numeric(series, errors="coerce").diff().abs().replace(0, pd.NA).dropna()
    return float(diffs.quantile(0.10)) if len(diffs) >= 10 else float("nan")


def _snap(series: pd.Series, tick_size: float) -> pd.Series:
    """
    Snap prices to tick size grid

    Args:
        series: Price series
        tick_size: Tick size

    Returns:
        Snapped price series
    """
    s = pd.to_numeric(series, errors="coerce")
    if not (pd.notna(tick_size) and tick_size > 0):
        return s  # fallback: no snapping
    return (s / tick_size).round()


# 컬럼 매핑 딕셔너리 (S_features와 동일)
COLUMN_MAP = {
    'trade_volume': 'volume',
    'trade_qty': 'volume',
    'cancel_qty': None,
    'depth_L1': ['bid1_qty', 'ask1_qty'],
    'depth_L2': ['bid2_qty', 'ask2_qty'],
    'depth_L3': ['bid3_qty', 'ask3_qty'],
    'imbalance': 'bid_ask_imbalance',
    'upr': 'up_tape_ratio',
    'midprice': 'mid_price',
}


def get_col(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """
    컬럼 이름 매핑을 통한 안전한 컬럼 접근

    Args:
        df: DataFrame
        name: 논리적 컬럼명 (예: 'trade_volume')

    Returns:
        매핑된 컬럼 Series (없으면 None)
    """
    src = COLUMN_MAP.get(name, name)
    if src is None:
        return None

    if isinstance(src, list):
        # 여러 컬럼 합산
        available = [c for c in src if c in df.columns]
        if not available:
            return None
        return df[available].sum(axis=1).astype('float32')

    # 단일 컬럼
    if src in df.columns:
        return df[src].astype('float32')

    return None


def compute_t_features(
    df: pd.DataFrame,
    windows: List[int] = [5, 10, 30, 45]
) -> pd.DataFrame:
    """
    T_* 지표 전체 생성 (틱 기반)

    Args:
        df: 입력 DataFrame (DatetimeIndex, 원본 API 컬럼 포함)
        windows: 시간창 리스트 (초 단위)

    Returns:
        T_* 컬럼들이 추가된 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    result = df.copy()

    # 틱 베이스 지표 생성
    tick_base = _create_tick_base(df)

    # 각 시간창별 T_* 지표 생성
    for w in windows:
        result = _add_t_features_window(result, tick_base, w)

    return result


def _create_tick_base(df: pd.DataFrame) -> pd.DataFrame:
    """
    틱 단위 베이스 지표 생성

    Args:
        df: 입력 DataFrame

    Returns:
        베이스 지표가 추가된 DataFrame
    """
    base = pd.DataFrame(index=df.index)

    # midprice 확보 및 tick_size 추정
    mid = df.get("midprice", df.get("mid_price", df.get("current_price")))
    if mid is not None:
        base["midprice"] = pd.to_numeric(mid, errors="coerce")
        tick_size = _estimate_tick_size(base["midprice"])
        base["midprice_snapped"] = _snap(base["midprice"], tick_size)
        base["_tick_size"] = tick_size

    # 1. 가격 변화 (틱 단위)
    if 'midprice' in base.columns:
        base['ret_tick'] = base['midprice'].pct_change().fillna(0.0).astype('float32')
        base['price_diff'] = base['midprice'].diff().fillna(0.0).astype('float32')

        # 상승/하락 플래그
        base['is_uptick'] = (base['ret_tick'] > 0).astype('int8')
        base['is_downtick'] = (base['ret_tick'] < 0).astype('int8')

        # 가격 레벨 변화 (고유 가격 터치)
        base['price_level_change'] = (base['price_diff'] != 0).astype('int8')

    # 2. 거래 관련 (매핑 적용)
    trade_vol = get_col(df, 'trade_volume')
    if trade_vol is not None:
        base['has_trade'] = (trade_vol > 0).astype('int8')
        base['trade_volume'] = trade_vol.fillna(0.0).astype('float32')

    # 3. 취소 관련 (매핑 적용)
    cancel_qty = get_col(df, 'cancel_qty')
    if cancel_qty is not None:
        base['has_cancel'] = (cancel_qty > 0).astype('int8')
        base['cancel_qty'] = cancel_qty.fillna(0.0).astype('float32')
    else:
        # cancel_qty가 없으면 프록시 생성
        from s_features import _compute_cancel_proxy
        cancel_proxy = _compute_cancel_proxy(df)
        base['has_cancel'] = (cancel_proxy > 0).astype('int8')
        base['cancel_qty_proxy'] = cancel_proxy

    # 4. 호가 깊이 (매핑 적용)
    for level in ['L1', 'L2', 'L3']:
        depth_col = get_col(df, f'depth_{level}')
        if depth_col is not None:
            base[f'depth_{level}'] = depth_col.astype('float32')
            base[f'depth_{level}_change'] = depth_col.pct_change().abs().fillna(0.0).astype('float32')

    # 5. 스프레드
    if 'spread' in df.columns:
        base['spread'] = df['spread'].astype('float32')
        base['spread_change'] = df['spread'].pct_change().abs().fillna(0.0).astype('float32')

    # 6. 호가 불균형 (매핑 적용)
    imbalance = get_col(df, 'imbalance')
    if imbalance is not None:
        base['imbalance'] = imbalance.astype('float32')
        base['imbalance_abs'] = imbalance.abs().astype('float32')

    # 7. 틱 간격 (초 단위)
    time_diff = df.index.to_series().diff().dt.total_seconds().fillna(0.0)
    base['intertick_time'] = time_diff.astype('float32')

    return base


def _add_t_features_window(
    df: pd.DataFrame,
    tick_base: pd.DataFrame,
    w: int
) -> pd.DataFrame:
    """
    특정 시간창에 대한 T_* 지표 추가

    Args:
        df: 결과 DataFrame
        tick_base: 틱 베이스 지표 DataFrame
        w: 시간창 (초)

    Returns:
        T_*_{w}s 컬럼들이 추가된 DataFrame
    """
    # 1. levels_touched: snapped midprice의 윈도우 nunique
    if "midprice_snapped" in tick_base.columns:
        df[f"T_levels_touched_{w}s"] = (
            tick_base["midprice_snapped"]
            .rolling(f"{w}s", min_periods=1)
            .apply(lambda x: pd.Series(x).nunique(), raw=False)
        )

    # 2. uptick_streak_len: 연속상승 길이를 창 내부로 truncate
    if "midprice" in tick_base.columns:
        from datetime import timedelta
        p = tick_base["midprice"]
        up = (p.diff() > 0).astype("int8").to_numpy()
        run = np.zeros(len(up), dtype=np.int32)
        for i in range(1, len(up)):
            run[i] = run[i-1] + 1 if up[i] else 0
        times = df.index.to_pydatetime()
        run_w = run.copy()
        for i in range(len(run)):
            if run_w[i] == 0:
                continue
            start = i - run_w[i] + 1
            while start <= i and (times[i] - times[start]) > timedelta(seconds=w):
                start += 1
            run_w[i] = max(0, i - start + 1)
        df[f"T_uptick_streak_len_{w}s"] = pd.Series(run_w, index=df.index, dtype="int32")

    # 3. depth_depletion_L1_3 (L1~L3 호가 깊이 고갈률)
    depth_changes = []
    for level in ['L1', 'L2', 'L3']:
        col = f'depth_{level}_change'
        if col in tick_base.columns:
            depth_changes.append(tick_base[col])

    if depth_changes:
        total_depth_change = sum(depth_changes) / len(depth_changes)
        df[f'T_depth_depletion_L1_3_{w}s'] = rolling_mean_secs(total_depth_change, w)

    # 4. sweep_ratio (스윕 비율)
    if 'trade_volume' in tick_base.columns and 'depth_L1' in tick_base.columns:
        sweep = (tick_base['trade_volume'] /
                 (tick_base['depth_L1'] + 1e-6))
        df[f'T_sweep_ratio_{w}s'] = rolling_mean_secs(sweep, w)

    # 5. trade_size_entropy (거래 크기 엔트로피 근사 - 표준편차)
    if 'trade_volume' in tick_base.columns:
        df[f'T_trade_size_entropy_{w}s'] = rolling_std_secs(
            tick_base['trade_volume'], w
        )

    # 6. intertrade_time_CV (틱 간격 변동성)
    if 'intertick_time' in tick_base.columns:
        mean_time = rolling_mean_secs(tick_base['intertick_time'], w)
        std_time = rolling_std_secs(tick_base['intertick_time'], w)
        cv = std_time / (mean_time + 1e-6)
        df[f'T_intertrade_time_CV_{w}s'] = cv

    # 7. cancel_to_trade_ratio (취소/거래 비율)
    if 'cancel_qty' in tick_base.columns and 'trade_volume' in tick_base.columns:
        sum_cancel = rolling_sum_secs(tick_base['cancel_qty'], w)
        sum_trade = rolling_sum_secs(tick_base['trade_volume'], w)
        ctr = sum_cancel / (sum_trade + 1e-6)
        df[f'T_cancel_to_trade_ratio_{w}s'] = ctr
    elif 'cancel_qty_proxy' in tick_base.columns and 'trade_volume' in tick_base.columns:
        sum_cancel_proxy = rolling_sum_secs(tick_base['cancel_qty_proxy'], w)
        sum_trade = rolling_sum_secs(tick_base['trade_volume'], w)
        ctr_proxy = sum_cancel_proxy / (sum_trade + 1e-6)
        df[f'T_cancel_to_trade_ratio_proxy_{w}s'] = ctr_proxy

    # 8. imbalance_persistence_L1_3 (호가 불균형 지속성)
    if 'imbalance_abs' in tick_base.columns:
        df[f'T_imbalance_persistence_L1_3_{w}s'] = rolling_mean_secs(
            tick_base['imbalance_abs'], w
        )

    # 9. spread_change (스프레드 변화율)
    if 'spread_change' in tick_base.columns:
        df[f'T_spread_change_{w}s'] = rolling_mean_secs(
            tick_base['spread_change'], w
        )

    return df


def compute_ret_1tick(df: pd.DataFrame) -> pd.Series:
    """
    1틱 수익률 계산

    Args:
        df: 입력 DataFrame (midprice 컬럼 필요)

    Returns:
        ret_1tick 시리즈
    """
    if 'midprice' not in df.columns:
        raise ValueError("'midprice' 컬럼이 필요합니다")

    ret_1tick = df['midprice'].pct_change().fillna(0.0).astype('float32')

    return ret_1tick
