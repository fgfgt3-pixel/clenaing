"""
스키마 정의, 타입 최적화, 메타데이터 관리

실수는 float32, 플래그는 int8, 카테고리는 category로 최적화
"""

from typing import Dict, Any
import pandas as pd
import numpy as np
import json


FEATURE_VERSION = "v17_full"


def get_feature_schema() -> Dict[str, Dict[str, Any]]:
    """
    전체 컬럼 스키마 정의

    Returns:
        컬럼명 → {type, window, description, calculation} 딕셔너리
    """
    schema = {}

    # 원본 API 컬럼
    api_cols = {
        'ts': {'type': 'datetime64[ns]', 'description': '타임스탬프 (ms 정밀)'},
        'symbol': {'type': 'category', 'description': '종목코드'},
        'midprice': {'type': 'float32', 'description': '중간가'},
        'bid_price': {'type': 'float32', 'description': '매수 최우선 호가'},
        'ask_price': {'type': 'float32', 'description': '매도 최우선 호가'},
        'bid_qty': {'type': 'float32', 'description': '매수 최우선 수량'},
        'ask_qty': {'type': 'float32', 'description': '매도 최우선 수량'},
        'trade_volume': {'type': 'float32', 'description': '체결 거래량'},
        'cancel_qty': {'type': 'float32', 'description': '취소 수량'},
        'spread': {'type': 'float32', 'description': '매수-매도 스프레드'},
        'imbalance': {'type': 'float32', 'description': '호가 불균형'},
        'depth_L1': {'type': 'float32', 'description': 'L1 호가 깊이'},
        'depth_L2': {'type': 'float32', 'description': 'L2 호가 깊이'},
        'depth_L3': {'type': 'float32', 'description': 'L3 호가 깊이'},
        'upr': {'type': 'float32', 'description': '상승 압력 지표'},
        'is_halt': {'type': 'int8', 'description': '거래 정지 플래그'},
        'is_missing': {'type': 'int8', 'description': '결측 플래그'},
        'quality_flag': {'type': 'int8', 'description': '품질 플래그 (0=정상, 1=경고, 2=불량)'},
    }
    schema.update(api_cols)

    # 수익률
    ret_cols = {
        'ret_1tick': {'type': 'float32', 'description': '1틱 수익률'},
        'ret_1s': {'type': 'float32', 'description': '1초 수익률'},
    }
    schema.update(ret_cols)

    # S_* 지표 (1초 기반)
    s_features = [
        ('levels_touched', '가격 레벨 터치 수'),
        ('uptick_streak_len', '연속 상승 초 수'),
        ('depth_depletion_L1_3', 'L1~L3 호가 깊이 고갈률'),
        ('sweep_ratio', '스윕 비율 (거래량/깊이)'),
        ('trade_size_entropy', '거래 크기 변동성'),
        ('intertrade_time_CV', '틱 간격 변동계수'),
        ('cancel_to_trade_ratio', '취소/거래 비율'),
        ('imbalance_persistence_L1_3', '호가 불균형 지속성'),
        ('spread_change', '스프레드 변화율'),
    ]

    windows = [5, 10, 30, 45]
    for feat_name, desc in s_features:
        for w in windows:
            col_name = f'S_{feat_name}_{w}s'
            schema[col_name] = {
                'type': 'float32',
                'window': f'{w}s',
                'description': f'{desc} (최근 {w}초, 1초 기반)',
                'calculation': f'1초 리샘플 후 {w}초 시간창 롤링'
            }

    # S_* 극값
    s_extremes = {
        'S_max_upr_1s': {'type': 'float32', 'window': '1s', 'description': '최근 1초 최대 상승 압력'},
        'S_min_depth_L1_3_1s': {'type': 'float32', 'window': '1s', 'description': '최근 1초 최소 깊이'},
        'S_max_cancel_1s': {'type': 'float32', 'window': '1s', 'description': '최근 1초 최대 취소량'},
    }
    schema.update(s_extremes)

    # T_* 지표 (틱 기반)
    t_features = [
        ('levels_touched', '가격 레벨 터치 수'),
        ('uptick_streak_len', '연속 상승 틱 수'),
        ('depth_depletion_L1_3', 'L1~L3 호가 깊이 고갈률'),
        ('sweep_ratio', '스윕 비율'),
        ('trade_size_entropy', '거래 크기 변동성'),
        ('intertrade_time_CV', '틱 간격 변동계수'),
        ('cancel_to_trade_ratio', '취소/거래 비율'),
        ('imbalance_persistence_L1_3', '호가 불균형 지속성'),
        ('spread_change', '스프레드 변화율'),
    ]

    for feat_name, desc in t_features:
        for w in windows:
            col_name = f'T_{feat_name}_{w}s'
            schema[col_name] = {
                'type': 'float32',
                'window': f'{w}s',
                'description': f'{desc} (최근 {w}초, 틱 기반)',
                'calculation': f'틱 단위 계산 후 {w}초 시간창 롤링'
            }

    return schema


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    데이터 타입 최적화 (메모리 절약 및 성능 향상)

    Args:
        df: 입력 DataFrame

    Returns:
        타입이 최적화된 DataFrame
    """
    df = df.copy()

    schema = get_feature_schema()

    for col in df.columns:
        if col not in schema:
            continue

        target_type = schema[col]['type']

        try:
            if target_type == 'float32':
                df[col] = df[col].astype('float32')
            elif target_type == 'int8':
                df[col] = df[col].astype('int8')
            elif target_type == 'uint8':
                df[col] = df[col].astype('uint8')
            elif target_type == 'category':
                df[col] = df[col].astype('category')
            # datetime은 이미 인덱스로 처리됨
        except Exception as e:
            print(f"경고: '{col}' 컬럼 타입 변환 실패 ({target_type}): {e}")

    return df


def add_metadata(
    df: pd.DataFrame,
    version: str = FEATURE_VERSION,
    custom_meta: dict = None
) -> pd.DataFrame:
    """
    DataFrame에 메타데이터 추가 (attrs 속성 사용)

    Args:
        df: 입력 DataFrame
        version: 피처 버전
        custom_meta: 추가 메타데이터

    Returns:
        메타데이터가 추가된 DataFrame
    """
    meta = {
        'feature_version': version,
        'schema_version': '1.0',
        'description': 'V17 실전동형 틱 데이터 (미래 차단 · 시간창 일관화)',
        'time_window_method': "rolling('Xs')",
        'leakage_prevention': 'closed=right, resample+ffill',
    }

    if custom_meta:
        meta.update(custom_meta)

    df.attrs.update(meta)

    return df


def save_schema_json(output_path: str) -> None:
    """
    스키마를 JSON 파일로 저장

    Args:
        output_path: 저장 경로
    """
    schema = get_feature_schema()

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    print(f"스키마 저장 완료: {output_path}")


def print_schema_summary():
    """스키마 요약 출력 (디버깅/확인용)"""
    schema = get_feature_schema()

    print(f"총 컬럼 수: {len(schema)}")
    print("\n=== 컬럼 타입 분포 ===")

    type_counts = {}
    for col, info in schema.items():
        dtype = info['type']
        type_counts[dtype] = type_counts.get(dtype, 0) + 1

    for dtype, count in sorted(type_counts.items()):
        print(f"  {dtype}: {count}개")

    print("\n=== S_* 지표 ===")
    s_cols = [c for c in schema.keys() if c.startswith('S_')]
    print(f"  총 {len(s_cols)}개")

    print("\n=== T_* 지표 ===")
    t_cols = [c for c in schema.keys() if c.startswith('T_')]
    print(f"  총 {len(t_cols)}개")


def get_column_list_by_prefix(prefix: str) -> list:
    """
    특정 접두사로 시작하는 컬럼 리스트 반환

    Args:
        prefix: 컬럼 접두사 (예: 'S_', 'T_')

    Returns:
        컬럼명 리스트
    """
    schema = get_feature_schema()
    return [col for col in schema.keys() if col.startswith(prefix)]
