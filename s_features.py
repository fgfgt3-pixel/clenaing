"""
S_* 지표 생성 (1초 기반)

1초 리샘플 → 틱 타임라인 정렬 → 시간창 롤링
동초 미래 누설 방지: resample('1s', closed='right') + reindex(method='ffill')
"""

from typing import List, Optional
import pandas as pd
import numpy as np
from scipy.stats import entropy

from time_windows import (
    rolling_sum_secs,
    rolling_mean_secs,
    rolling_std_secs,
    rolling_max_secs,
    rolling_min_secs,
    resample_1s_safe,
    align_to_tick_timeline
)


# 컬럼 매핑 딕셔너리 (실제 CSV 컬럼 → 코드 내부 사용명)
COLUMN_MAP = {
    'trade_volume': 'volume',  # volume 컬럼을 trade_volume으로 매핑
    'trade_qty': 'volume',     # 동일하게 취급
    'cancel_qty': None,        # 없으면 스킵
    'depth_L1': ['bid1_qty', 'ask1_qty'],      # 합산
    'depth_L2': ['bid2_qty', 'ask2_qty'],      # 합산
    'depth_L3': ['bid3_qty', 'ask3_qty'],      # 합산
    'imbalance': 'bid_ask_imbalance',          # 호가 불균형
    'upr': 'up_tape_ratio',                     # 상승 압력 (up tape ratio로 대체)
    'midprice': 'mid_price',                    # 중간가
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


def compute_s_features(
    df: pd.DataFrame,
    windows: List[int] = [5, 10, 30, 45]
) -> pd.DataFrame:
    """
    S_* 지표 전체 생성 (1초 기반)

    Args:
        df: 입력 DataFrame (DatetimeIndex, 원본 API 컬럼 포함)
        windows: 시간창 리스트 (초 단위)

    Returns:
        S_* 컬럼들이 추가된 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    result = df.copy()

    # 1초 기준 베이스 지표 생성
    sec_base = _create_1s_base(df)

    # --- CRITICAL: shift(1) to prevent look-ahead on 1s base ---
    # 이전 초까지의 확정된 값만 사용하여 미래 누설 방지
    shifted = sec_base.copy()
    for c in shifted.columns:
        shifted[c] = shifted[c].shift(1)

    # 틱 타임라인으로 정렬 (과거 값만 ffill)
    sec_aligned = align_to_tick_timeline(shifted, df.index, method='ffill')

    # 각 시간창별 S_* 지표 생성
    for w in windows:
        result = _add_s_features_window(result, sec_aligned, w)

    # 1초 극값 보강 (게이트 강화용)
    result = _add_s_extremes(result, sec_aligned)

    return result


def _compute_cancel_proxy(df: pd.DataFrame) -> pd.Series:
    """
    취소 프록시 계산 (같은 가격 유지 + 수량 감소만 취소로 간주)

    Args:
        df: 입력 DataFrame (호가 정보 포함)

    Returns:
        cancel_qty_proxy Series (틱별 취소 추정량)
    """
    cancel_proxy = pd.Series(0.0, index=df.index, dtype='float32')

    # 매수/매도 각 레벨 (L1~L3)
    bid_levels = ['bid1', 'bid2', 'bid3']
    ask_levels = ['ask1', 'ask2', 'ask3']
    bid_qty_levels = ['bid1_qty', 'bid2_qty', 'bid3_qty']
    ask_qty_levels = ['ask1_qty', 'ask2_qty', 'ask3_qty']

    # 각 레벨별로 처리
    for i in range(3):
        # 매수 사이드
        if bid_levels[i] in df.columns and bid_qty_levels[i] in df.columns:
            price = df[bid_levels[i]]
            qty = df[bid_qty_levels[i]]

            # 같은 가격이 유지된 경우만
            same_price = (price == price.shift(1))
            qty_decrease = (qty.shift(1) - qty).clip(lower=0)

            cancel_proxy += (same_price * qty_decrease).fillna(0.0)

        # 매도 사이드
        if ask_levels[i] in df.columns and ask_qty_levels[i] in df.columns:
            price = df[ask_levels[i]]
            qty = df[ask_qty_levels[i]]

            # 같은 가격이 유지된 경우만
            same_price = (price == price.shift(1))
            qty_decrease = (qty.shift(1) - qty).clip(lower=0)

            cancel_proxy += (same_price * qty_decrease).fillna(0.0)

    return cancel_proxy.astype('float32')


def _create_1s_base(df: pd.DataFrame) -> pd.DataFrame:
    """
    1초 단위 베이스 지표 생성

    Args:
        df: 입력 DataFrame (틱 단위)

    Returns:
        1초 그리드 DataFrame
    """
    # 매핑된 컬럼으로 임시 DataFrame 생성
    mapped_df = df.copy()

    # 필수 컬럼 매핑 적용
    trade_vol = get_col(df, 'trade_volume')
    if trade_vol is not None:
        mapped_df['trade_volume'] = trade_vol

    cancel_qty = get_col(df, 'cancel_qty')
    if cancel_qty is not None:
        mapped_df['cancel_qty'] = cancel_qty
    else:
        # cancel_qty가 없으면 프록시 생성
        mapped_df['cancel_qty_proxy'] = _compute_cancel_proxy(df)

    depth_L1 = get_col(df, 'depth_L1')
    if depth_L1 is not None:
        mapped_df['depth_L1'] = depth_L1

    depth_L2 = get_col(df, 'depth_L2')
    if depth_L2 is not None:
        mapped_df['depth_L2'] = depth_L2

    depth_L3 = get_col(df, 'depth_L3')
    if depth_L3 is not None:
        mapped_df['depth_L3'] = depth_L3

    # 호가 불균형 매핑
    imbalance = get_col(df, 'imbalance')
    if imbalance is not None:
        mapped_df['imbalance'] = imbalance

    # 상승 압력 매핑
    upr = get_col(df, 'upr')
    if upr is not None:
        mapped_df['upr'] = upr

    # 기본 집계
    agg_dict = {}

    # 거래 관련
    if 'trade_volume' in mapped_df.columns:
        agg_dict['trade_volume'] = 'sum'
    if 'trade_qty' in mapped_df.columns:
        agg_dict['trade_qty'] = 'sum'

    # 취소 관련
    if 'cancel_qty' in mapped_df.columns:
        agg_dict['cancel_qty'] = 'sum'
    elif 'cancel_qty_proxy' in mapped_df.columns:
        agg_dict['cancel_qty_proxy'] = 'sum'

    # 가격 관련
    if 'midprice' in mapped_df.columns:
        agg_dict['midprice'] = 'last'
    if 'spread' in mapped_df.columns:
        agg_dict['spread'] = 'mean'

    # 호가 불균형
    if 'imbalance' in mapped_df.columns:
        agg_dict['imbalance'] = 'mean'

    # 깊이 관련
    for col in ['depth_L1', 'depth_L2', 'depth_L3']:
        if col in mapped_df.columns:
            agg_dict[col] = 'mean'

    # 상승 압력
    if 'upr' in mapped_df.columns:
        agg_dict['upr'] = 'max'

    # 1초 리샘플 (closed='right' - 현재까지만 반영)
    sec_df = resample_1s_safe(mapped_df, agg_dict, label='right', closed='right')

    # 파생 지표
    if 'trade_volume' in sec_df.columns:
        sec_df['S_trade_count_1s'] = (~sec_df['trade_volume'].isna()).astype('float32')
    else:
        sec_df['S_trade_count_1s'] = 0.0

    # 틱 카운트 (1초당 틱 수)
    tick_count = df.resample('1s', label='right', closed='right').size()
    sec_df['S_tick_count_1s'] = tick_count.astype('float32')

    # 가격 터치된 레벨 수 (1초 내 고유 가격 수)
    if 'midprice' in df.columns:
        unique_prices = (df['midprice']
                         .resample('1s', label='right', closed='right')
                         .apply(lambda x: x.nunique()))
        sec_df['S_price_levels_1s'] = unique_prices.astype('float32')

    # NaN 채우기 (0으로)
    sec_df = sec_df.fillna(0.0)

    return sec_df


def _add_s_features_window(
    df: pd.DataFrame,
    sec_aligned: pd.DataFrame,
    w: int
) -> pd.DataFrame:
    """
    특정 시간창에 대한 S_* 지표 추가

    Args:
        df: 결과 DataFrame (틱 단위)
        sec_aligned: 1초 베이스가 틱 타임라인으로 정렬된 DataFrame
        w: 시간창 (초)

    Returns:
        S_*_{w}s 컬럼들이 추가된 DataFrame
    """
    # 1. levels_touched: per-second last midprice를 스냅 → 윈도우 nunique → ffill
    if 'midprice' in sec_aligned.columns:
        def _estimate_ts(series):
            diffs = series.diff().abs().replace(0, pd.NA).dropna()
            return float(diffs.quantile(0.10)) if len(diffs) >= 10 else float("nan")

        # sec_aligned는 이미 틱 타임라인이므로, 원래 sec_base로부터 시작
        # sec_aligned.index가 틱 인덱스이므로, 1초 그리드로 다시 추출
        from time_windows import resample_1s_safe
        midprice_1s = df['midprice'].resample('1s', label='right', closed='right').last()
        tsz = _estimate_ts(midprice_1s)
        snapped_last = (midprice_1s / (tsz if pd.notna(tsz) and tsz > 0 else 1)).round()
        nuniq = snapped_last.rolling(f"{w}s", min_periods=1).apply(lambda x: pd.Series(x).nunique(), raw=False)

        # shift(1) 적용
        nuniq_shifted = nuniq.shift(1)

        # 틱 타임라인으로 ffill
        nuniq_aligned = align_to_tick_timeline(nuniq_shifted.to_frame('nuniq'), df.index, method='ffill')
        df[f"S_levels_touched_{w}s"] = nuniq_aligned['nuniq']

    # 2. uptick_streak_len: 연속 길이 + 창 truncate
    if 'midprice' in sec_aligned.columns:
        from datetime import timedelta
        # 1초 그리드로 다시 추출
        midprice_1s = df['midprice'].resample('1s', label='right', closed='right').last()
        p = midprice_1s
        up_sec = (p.diff() > 0).astype('int8').to_numpy()
        run = np.zeros(len(up_sec), dtype=np.int32)
        for i in range(1, len(up_sec)):
            run[i] = run[i-1] + 1 if up_sec[i] else 0
        times = midprice_1s.index.to_pydatetime()
        run_w = run.copy()
        for i in range(len(run)):
            if run_w[i] == 0:
                continue
            start = i - run_w[i] + 1
            while start <= i and (times[i] - times[start]) > timedelta(seconds=w):
                start += 1
            run_w[i] = max(0, i - start + 1)
        series_sec = pd.Series(run_w, index=midprice_1s.index)

        # shift(1) 적용
        series_sec_shifted = series_sec.shift(1)

        # 틱 타임라인으로 ffill
        series_aligned = align_to_tick_timeline(series_sec_shifted.to_frame('streak'), df.index, method='ffill')
        df[f"S_uptick_streak_len_{w}s"] = series_aligned['streak']

    # 3. depth_depletion_L1_3 (L1~L3 호가 깊이 고갈률)
    depth_cols = ['depth_L1', 'depth_L2', 'depth_L3']
    if all(c in sec_aligned.columns for c in depth_cols):
        total_depth = sum(sec_aligned[c] for c in depth_cols)
        depth_change = total_depth.pct_change().abs().fillna(0.0)
        df[f'S_depth_depletion_L1_3_{w}s'] = rolling_mean_secs(depth_change, w)

    # 4. sweep_ratio (스윕 비율 - 거래량/깊이)
    if 'trade_volume' in sec_aligned.columns and 'depth_L1' in sec_aligned.columns:
        sweep = (sec_aligned['trade_volume'] /
                 (sec_aligned['depth_L1'] + 1e-6)).fillna(0.0)
        df[f'S_sweep_ratio_{w}s'] = rolling_mean_secs(sweep, w)

    # 5. trade_size_entropy (거래 크기 엔트로피)
    if 'trade_volume' in sec_aligned.columns:
        # 엔트로피 계산은 복잡하므로 단순 표준편차로 근사
        df[f'S_trade_size_entropy_{w}s'] = rolling_std_secs(
            sec_aligned['trade_volume'], w
        )

    # 6. intertrade_time_CV (틱 간격 변동성)
    if 'S_tick_count_1s' in sec_aligned.columns:
        tick_cv = rolling_std_secs(sec_aligned['S_tick_count_1s'], w) / (
            rolling_mean_secs(sec_aligned['S_tick_count_1s'], w) + 1e-6
        )
        df[f'S_intertrade_time_CV_{w}s'] = tick_cv

    # 7. cancel_to_trade_ratio (취소/거래 비율)
    if 'cancel_qty' in sec_aligned.columns and 'trade_volume' in sec_aligned.columns:
        ctr = (rolling_sum_secs(sec_aligned['cancel_qty'], w) /
               (rolling_sum_secs(sec_aligned['trade_volume'], w) + 1e-6))
        df[f'S_cancel_to_trade_ratio_{w}s'] = ctr
    elif 'cancel_qty_proxy' in sec_aligned.columns and 'trade_volume' in sec_aligned.columns:
        ctr_proxy = (rolling_sum_secs(sec_aligned['cancel_qty_proxy'], w) /
                     (rolling_sum_secs(sec_aligned['trade_volume'], w) + 1e-6))
        df[f'S_cancel_to_trade_ratio_proxy_{w}s'] = ctr_proxy

    # 8. imbalance_persistence_L1_3 (호가 불균형 지속성)
    if 'imbalance' in sec_aligned.columns:
        imb_abs = sec_aligned['imbalance'].abs()
        df[f'S_imbalance_persistence_L1_3_{w}s'] = rolling_mean_secs(imb_abs, w)

    # 9. spread_change (스프레드 변화율)
    if 'spread' in sec_aligned.columns:
        spread_pct = sec_aligned['spread'].pct_change().abs().fillna(0.0)
        df[f'S_spread_change_{w}s'] = rolling_mean_secs(spread_pct, w)

    return df


def _add_s_extremes(
    df: pd.DataFrame,
    sec_aligned: pd.DataFrame
) -> pd.DataFrame:
    """
    1초 극값 보강 지표 추가 (게이트 강화용)

    Args:
        df: 결과 DataFrame
        sec_aligned: 1초 베이스 DataFrame

    Returns:
        극값 컬럼이 추가된 DataFrame
    """
    # S_max_upr_1s (최근 1초 최대 상승 압력)
    if 'upr' in sec_aligned.columns:
        df['S_max_upr_1s'] = sec_aligned['upr']

    # S_min_depth_L1_3_1s (최근 1초 최소 깊이)
    depth_cols = ['depth_L1', 'depth_L2', 'depth_L3']
    if all(c in sec_aligned.columns for c in depth_cols):
        total_depth = sum(sec_aligned[c] for c in depth_cols)
        df['S_min_depth_L1_3_1s'] = total_depth

    # S_max_cancel_1s (최근 1초 최대 취소량)
    if 'cancel_qty' in sec_aligned.columns:
        df['S_max_cancel_1s'] = sec_aligned['cancel_qty']
    elif 'cancel_qty_proxy' in sec_aligned.columns:
        df['S_max_cancel_1s_proxy'] = sec_aligned['cancel_qty_proxy']

    return df


def compute_ret_1s(df: pd.DataFrame) -> pd.Series:
    """
    1초 수익률 계산 (동초 누설 방지)

    Args:
        df: 입력 DataFrame (DatetimeIndex, midprice 컬럼 필요)

    Returns:
        ret_1s 시리즈 (틱 타임라인)
    """
    if 'midprice' not in df.columns:
        raise ValueError("'midprice' 컬럼이 필요합니다")

    # 1초 종가
    mid_1s = df['midprice'].resample('1s', label='right', closed='right').last()

    # 틱 타임라인으로 정렬 (과거 값만)
    mid_1s_aligned = mid_1s.reindex(df.index, method='ffill')

    # 1초 수익률
    ret_1s = mid_1s_aligned.pct_change().fillna(0.0).astype('float32')

    return ret_1s
