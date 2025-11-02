"""
시간창 기반 롤링 연산 공통 유틸리티

미래 데이터 누설 방지를 위한 핵심 원칙:
1. 절대 rolling(window=int) 사용 금지
2. 반드시 rolling('Xs') 시간창 형식 사용
3. closed='right' 고정 (현재 시점 포함, 미래 제외)
4. 세션/일자 경계에서 상태 리셋
"""

from typing import Callable, Optional
import pandas as pd
import numpy as np


def rolling_sum_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 1,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 합계 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수
        closed: 창 닫힘 방향 ('right' 고정 - 현재 포함, 미래 제외)

    Returns:
        시간창 합계 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series.astype('float32')
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .sum()
        .astype('float32')
    )


def rolling_mean_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 1,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 평균 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수
        closed: 창 닫힘 방향 ('right' 고정)

    Returns:
        시간창 평균 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series.astype('float32')
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .mean()
        .astype('float32')
    )


def rolling_std_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 2,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 표준편차 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수 (표준편차는 최소 2개 필요)
        closed: 창 닫힘 방향 ('right' 고정)

    Returns:
        시간창 표준편차 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series.astype('float32')
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .std()
        .astype('float32')
    )


def rolling_max_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 1,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 최댓값 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수
        closed: 창 닫힘 방향 ('right' 고정)

    Returns:
        시간창 최댓값 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series.astype('float32')
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .max()
        .astype('float32')
    )


def rolling_min_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 1,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 최솟값 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수
        closed: 창 닫힘 방향 ('right' 고정)

    Returns:
        시간창 최솟값 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series.astype('float32')
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .min()
        .astype('float32')
    )


def rolling_count_secs(
    series: pd.Series,
    w_sec: int,
    min_periods: int = 0,
    closed: str = 'right'
) -> pd.Series:
    """
    시간창 기반 카운트 (누설 방지)

    Args:
        series: 입력 시리즈 (DatetimeIndex 필수)
        w_sec: 창 크기 (초 단위)
        min_periods: 최소 관측치 수
        closed: 창 닫힘 방향 ('right' 고정)

    Returns:
        시간창 카운트 시리즈 (float32)
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("시리즈는 DatetimeIndex를 가져야 합니다")

    return (
        series
        .rolling(f'{w_sec}s', min_periods=min_periods, closed=closed)
        .count()
        .astype('float32')
    )


def apply_with_boundary_reset(
    df: pd.DataFrame,
    func: Callable[[pd.DataFrame], pd.DataFrame],
    boundary_col: Optional[str] = None
) -> pd.DataFrame:
    """
    세션/일자 경계에서 상태 리셋하며 함수 적용

    Args:
        df: 입력 DataFrame (DatetimeIndex)
        func: 각 그룹에 적용할 함수
        boundary_col: 경계 컬럼 (session_id, dt 등). None이면 일자 자동 검출

    Returns:
        경계별로 처리된 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    if boundary_col is None:
        # 일자 경계 자동 검출
        df = df.copy()
        df['_boundary'] = df.index.date
        boundary_col = '_boundary'
        auto_boundary = True
    else:
        auto_boundary = False

    # 경계별 그룹 처리
    result = df.groupby(boundary_col, group_keys=False).apply(func)

    # 자동 생성한 경계 컬럼 제거
    if auto_boundary and '_boundary' in result.columns:
        result = result.drop(columns=['_boundary'])

    return result


def resample_1s_safe(
    df: pd.DataFrame,
    agg_dict: dict,
    label: str = 'right',
    closed: str = 'right'
) -> pd.DataFrame:
    """
    1초 리샘플 (미래 누설 방지)

    Args:
        df: 입력 DataFrame (DatetimeIndex)
        agg_dict: 리샘플 집계 딕셔너리 {'column': 'sum', ...}
        label: 리샘플 레이블 ('right' 권장)
        closed: 리샘플 닫힘 ('right' 고정 - 현재까지만 반영)

    Returns:
        1초 그리드 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    resampler = df.resample('1s', label=label, closed=closed)
    result = resampler.agg(agg_dict)

    return result


def align_to_tick_timeline(
    sec_df: pd.DataFrame,
    tick_index: pd.DatetimeIndex,
    method: str = 'ffill'
) -> pd.DataFrame:
    """
    1초 그리드 데이터를 틱 타임라인으로 정렬 (과거 값만 사용)

    Args:
        sec_df: 1초 그리드 DataFrame
        tick_index: 틱 타임스탬프 인덱스
        method: 정렬 방법 ('ffill' 고정 - 과거 값만 채움)

    Returns:
        틱 타임라인에 정렬된 DataFrame
    """
    if not isinstance(sec_df.index, pd.DatetimeIndex):
        raise ValueError("sec_df는 DatetimeIndex를 가져야 합니다")

    if not isinstance(tick_index, pd.DatetimeIndex):
        raise ValueError("tick_index는 DatetimeIndex여야 합니다")

    # 과거 값만 채우기 (미래 누설 방지)
    aligned = sec_df.reindex(tick_index, method=method)

    return aligned
