"""
원본 틱 데이터 로딩 및 전처리

API 직취득 38개 컬럼을 로드하고 타임스탬프 정규화, 정렬, 품질 플래그 생성
"""

from pathlib import Path
from typing import Union, List, Optional
import pandas as pd
import numpy as np


# API 직취득 필수 38개 컬럼 (예시 - 실제 컬럼명에 맞게 조정 필요)
REQUIRED_API_COLUMNS = [
    'ts',  # 타임스탬프 (ms 또는 ns)
    'symbol',  # 종목코드
    'midprice',  # 중간가
    'bid_price', 'ask_price',  # 최우선 호가
    'bid_qty', 'ask_qty',  # 최우선 호가 수량
    'bid_price_L2', 'ask_price_L2',  # L2 호가
    'bid_qty_L2', 'ask_qty_L2',
    'bid_price_L3', 'ask_price_L3',  # L3 호가
    'bid_qty_L3', 'ask_qty_L3',
    'trade_price', 'trade_volume', 'trade_qty',  # 체결
    'cancel_qty',  # 취소 수량
    'spread',  # 스프레드
    'imbalance',  # 호가 불균형
    'depth_L1', 'depth_L2', 'depth_L3',  # 호가 깊이
    'upr',  # 상승 압력 지표
    'is_halt',  # 거래 정지 플래그
    'is_missing',  # 결측 플래그
    'quality_flag',  # 품질 플래그
    # ... 나머지 컬럼 (총 38개 맞춤)
]


def load_tick_data(
    path: Union[str, Path],
    validate_columns: bool = True
) -> pd.DataFrame:
    """
    원본 틱 데이터 로드 및 전처리

    Args:
        path: CSV/Parquet 파일 경로
        validate_columns: 필수 컬럼 검증 여부

    Returns:
        전처리된 DataFrame (ts가 DatetimeIndex, 정렬됨)

    Raises:
        ValueError: 필수 컬럼 누락 시
        FileNotFoundError: 파일 없을 시
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

    # 확장자에 따라 로드
    if path.suffix.lower() == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix.lower() in ['.csv', '.txt']:
        df = pd.read_csv(path)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {path.suffix}")

    # 필수 컬럼 검증 (선택적)
    if validate_columns:
        _validate_required_columns(df)

    # 타임스탬프 컬럼명 자동 감지 및 정규화
    df = _auto_detect_timestamp_column(df)
    df = _normalize_timestamp(df)

    # 표준 컬럼명 매핑
    df = _standardize_column_names(df)

    # 틱 순서 정렬
    df = df.sort_values('ts').reset_index(drop=True)

    # 타임스탬프를 인덱스로 설정
    df = df.set_index('ts')

    # 품질 플래그 보완 (없으면 생성)
    df = _ensure_quality_flags(df)

    return df


def _validate_required_columns(df: pd.DataFrame) -> None:
    """
    필수 API 컬럼 존재 여부 확인

    Args:
        df: 입력 DataFrame

    Raises:
        ValueError: 필수 컬럼 누락 시
    """
    missing = set(REQUIRED_API_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"필수 컬럼 누락: {sorted(missing)}\n"
            f"현재 컬럼: {sorted(df.columns.tolist())}"
        )


def _auto_detect_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    타임스탬프 컬럼 자동 감지 및 'ts'로 리네임

    Args:
        df: 입력 DataFrame

    Returns:
        'ts' 컬럼을 가진 DataFrame
    """
    # 이미 'ts' 컬럼이 있으면 그대로 반환
    if 'ts' in df.columns:
        return df

    # 타임스탬프 후보 컬럼명
    timestamp_candidates = [
        'time', 'timestamp', 'datetime', 'date', 'Time', 'Timestamp',
        'DateTime', 'Date', 'TIME', 'TIMESTAMP', 'DATETIME', 'DATE'
    ]

    # 후보 중 첫 번째 발견된 컬럼을 'ts'로 리네임
    for candidate in timestamp_candidates:
        if candidate in df.columns:
            df = df.rename(columns={candidate: 'ts'})
            return df

    # 숫자형 컬럼 중 큰 값을 가진 컬럼 찾기 (ms/ns 타임스탬프)
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            if df[col].iloc[0] > 1e12:  # 2001년 이후 ms 타임스탬프
                df = df.rename(columns={col: 'ts'})
                return df

    raise ValueError(
        "타임스탬프 컬럼을 찾을 수 없습니다. "
        "컬럼명을 'ts' 또는 'time'으로 지정하거나, "
        f"현재 컬럼: {df.columns.tolist()}"
    )


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    표준 컬럼명으로 매핑

    Args:
        df: 입력 DataFrame

    Returns:
        표준 컬럼명이 적용된 DataFrame
    """
    # 컬럼명 매핑 딕셔너리
    column_mapping = {
        'mid_price': 'midprice',
        'MidPrice': 'midprice',
        'Mid_Price': 'midprice',
        'symbol': 'symbol',
        'stock_code': 'symbol',
        'code': 'symbol',
    }

    # 매핑 적용 (기존 컬럼이 없을 때만)
    for old_name, new_name in column_mapping.items():
        if old_name in df.columns and new_name not in df.columns:
            df = df.rename(columns={old_name: new_name})

    return df


def _normalize_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    타임스탬프 정규화 (ms/ns → datetime64[ns], UTC)

    Args:
        df: 입력 DataFrame (ts 컬럼 필요)

    Returns:
        타임스탬프가 정규화된 DataFrame
    """
    if 'ts' not in df.columns:
        raise ValueError("'ts' 컬럼이 필요합니다")

    # 이미 datetime이면 UTC 변환만
    if pd.api.types.is_datetime64_any_dtype(df['ts']):
        if df['ts'].dt.tz is None:
            df['ts'] = pd.to_datetime(df['ts'], utc=True)
        else:
            df['ts'] = df['ts'].dt.tz_convert('UTC')
    else:
        # 숫자형이면 ms/ns 단위로 변환
        # (ns 단위는 매우 큰 숫자이므로 자동 판별)
        if df['ts'].dtype in ['int64', 'float64']:
            # ns 단위 판별 (2000년 이후 ns는 1.5e18 이상)
            if df['ts'].iloc[0] > 1e15:
                df['ts'] = pd.to_datetime(df['ts'], unit='ns', utc=True)
            else:
                df['ts'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
        else:
            # 문자열이면 파싱
            df['ts'] = pd.to_datetime(df['ts'], utc=True)

    return df


def _ensure_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    품질 플래그 보완 (없으면 기본값 생성)

    Args:
        df: 입력 DataFrame

    Returns:
        품질 플래그가 추가된 DataFrame
    """
    # is_halt (거래 정지)
    if 'is_halt' not in df.columns:
        df['is_halt'] = 0

    # is_missing (결측)
    if 'is_missing' not in df.columns:
        # 주요 컬럼 결측 여부로 판단 (있는 컬럼만 사용)
        key_cols = ['midprice', 'bid_price', 'ask_price', 'current_price']
        available_cols = [c for c in key_cols if c in df.columns]

        if available_cols:
            df['is_missing'] = df[available_cols].isnull().any(axis=1).astype('int8')
        else:
            df['is_missing'] = 0  # 결측 판단 불가, 모두 정상으로 간주

    # quality_flag (0=정상, 1=경고, 2=불량)
    if 'quality_flag' not in df.columns:
        df['quality_flag'] = 0
        df.loc[df['is_missing'] == 1, 'quality_flag'] = 2
        df.loc[df['is_halt'] == 1, 'quality_flag'] = 1

    # 타입 최적화
    df['is_halt'] = df['is_halt'].astype('int8')
    df['is_missing'] = df['is_missing'].astype('int8')
    df['quality_flag'] = df['quality_flag'].astype('int8')

    return df


def load_multiple_files(
    paths: List[Union[str, Path]],
    validate_columns: bool = True
) -> pd.DataFrame:
    """
    여러 파일 병합 로드 (일자별/종목별)

    Args:
        paths: 파일 경로 리스트
        validate_columns: 필수 컬럼 검증 여부

    Returns:
        병합된 DataFrame
    """
    dfs = []

    for path in paths:
        df = load_tick_data(path, validate_columns=validate_columns)
        dfs.append(df)

    # 전체 병합 후 재정렬
    merged = pd.concat(dfs, axis=0)
    merged = merged.sort_index()

    return merged


def add_session_boundary(
    df: pd.DataFrame,
    session_col: Optional[str] = None
) -> pd.DataFrame:
    """
    세션 경계 컬럼 추가 (일자 또는 커스텀 세션)

    Args:
        df: 입력 DataFrame (DatetimeIndex)
        session_col: 기존 세션 컬럼명 (None이면 일자로 자동 생성)

    Returns:
        session_id 컬럼이 추가된 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    if session_col is None:
        # 일자 기준 세션 생성
        df['session_id'] = df.index.date.astype(str)
    else:
        # 기존 세션 컬럼 사용
        if session_col not in df.columns:
            raise ValueError(f"세션 컬럼 '{session_col}'이 없습니다")
        df['session_id'] = df[session_col]

    return df


def get_sample_data_schema() -> dict:
    """
    샘플 데이터 스키마 반환 (테스트/문서용)

    Returns:
        컬럼명 → 타입 딕셔너리
    """
    return {
        'ts': 'datetime64[ns]',
        'symbol': 'object',
        'midprice': 'float64',
        'bid_price': 'float64',
        'ask_price': 'float64',
        'bid_qty': 'float64',
        'ask_qty': 'float64',
        'trade_volume': 'float64',
        'cancel_qty': 'float64',
        'spread': 'float64',
        'imbalance': 'float64',
        'is_halt': 'int8',
        'is_missing': 'int8',
        'quality_flag': 'int8',
    }
