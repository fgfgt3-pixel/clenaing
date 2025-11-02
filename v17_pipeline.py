"""
V17 통합 파이프라인 (단일 파일)

미래 차단 · 시간창 일관화 · 실전 동형
S_*/T_* 지표 자동 생성 (컬럼 매핑 지원)

사용법:
    python v17_pipeline.py --input raw/data.csv --output cleaned/result.parquet
"""

import sys
import os
import argparse
from pathlib import Path
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime

# UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# =============================================================================
# 컬럼 매핑 설정
# =============================================================================

COLUMN_MAP = {
    'trade_volume': 'volume',
    'trade_qty': 'volume',
    'cancel_qty': None,  # 없음 → 스킵
    'depth_L1': ['bid1_qty', 'ask1_qty'],
    'depth_L2': ['bid2_qty', 'ask2_qty'],
    'depth_L3': ['bid3_qty', 'ask3_qty'],
}

def get_col(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """
    컬럼 매핑을 통해 안전하게 컬럼 가져오기

    Args:
        df: DataFrame
        name: 요청 컬럼명

    Returns:
        Series 또는 None (없으면)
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

    if src in df.columns:
        return df[src].astype('float32')

    return None

# =============================================================================
# 데이터 로딩
# =============================================================================

def load_data(path: str) -> pd.DataFrame:
    """
    데이터 로드 및 전처리

    Args:
        path: 입력 파일 경로

    Returns:
        전처리된 DataFrame (DatetimeIndex)
    """
    print(f"[1/5] 데이터 로딩: {path}")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"파일 없음: {path}")

    # 파일 형식에 따라 로드
    if path.suffix.lower() == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix.lower() in ['.csv', '.txt']:
        df = pd.read_csv(path)
    else:
        raise ValueError(f"지원하지 않는 형식: {path.suffix}")

    print(f"  ✓ {len(df):,}행, {len(df.columns)}개 컬럼 로드")

    # 타임스탬프 자동 감지
    df = _detect_timestamp(df)

    # 컬럼명 표준화
    df = _standardize_columns(df)

    # 정렬 및 인덱스 설정
    df = df.sort_values('ts').reset_index(drop=True)
    df = df.set_index('ts')

    # 품질 플래그 추가
    df = _add_quality_flags(df)

    print(f"  ✓ 전처리 완료")
    return df


def _detect_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """타임스탬프 컬럼 자동 감지 및 변환"""
    if 'ts' in df.columns:
        return df

    # 후보 컬럼명
    candidates = ['time', 'timestamp', 'datetime', 'Time', 'Timestamp']

    for col in candidates:
        if col in df.columns:
            df = df.rename(columns={col: 'ts'})
            break

    if 'ts' not in df.columns:
        raise ValueError(f"타임스탬프 컬럼 없음. 현재 컬럼: {df.columns.tolist()}")

    # datetime 변환
    if not pd.api.types.is_datetime64_any_dtype(df['ts']):
        if df['ts'].dtype in ['int64', 'float64']:
            # ms 단위 판별
            if df['ts'].iloc[0] > 1e15:
                df['ts'] = pd.to_datetime(df['ts'], unit='ns', utc=True)
            else:
                df['ts'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
        else:
            df['ts'] = pd.to_datetime(df['ts'], utc=True)
    else:
        if df['ts'].dt.tz is None:
            df['ts'] = pd.to_datetime(df['ts'], utc=True)

    return df


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼명 표준화"""
    mapping = {
        'mid_price': 'midprice',
        'stock_code': 'symbol',
        'code': 'symbol',
    }

    for old, new in mapping.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    return df


def _add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """품질 플래그 추가"""
    if 'is_halt' not in df.columns:
        df['is_halt'] = 0

    if 'is_missing' not in df.columns:
        key_cols = ['midprice', 'current_price']
        available = [c for c in key_cols if c in df.columns]
        if available:
            df['is_missing'] = df[available].isnull().any(axis=1).astype('int8')
        else:
            df['is_missing'] = 0

    if 'quality_flag' not in df.columns:
        df['quality_flag'] = 0

    df['is_halt'] = df['is_halt'].astype('int8')
    df['is_missing'] = df['is_missing'].astype('int8')
    df['quality_flag'] = df['quality_flag'].astype('int8')

    return df

# =============================================================================
# 시간창 롤링 유틸
# =============================================================================

def rolling_sum_secs(series: pd.Series, w_sec: int) -> pd.Series:
    """시간창 합계"""
    return (series.astype('float32')
            .rolling(f'{w_sec}s', min_periods=1, closed='right')
            .sum().astype('float32'))


def rolling_mean_secs(series: pd.Series, w_sec: int) -> pd.Series:
    """시간창 평균"""
    return (series.astype('float32')
            .rolling(f'{w_sec}s', min_periods=1, closed='right')
            .mean().astype('float32'))


def rolling_std_secs(series: pd.Series, w_sec: int) -> pd.Series:
    """시간창 표준편차"""
    return (series.astype('float32')
            .rolling(f'{w_sec}s', min_periods=2, closed='right')
            .std().astype('float32'))


def rolling_max_secs(series: pd.Series, w_sec: int) -> pd.Series:
    """시간창 최댓값"""
    return (series.astype('float32')
            .rolling(f'{w_sec}s', min_periods=1, closed='right')
            .max().astype('float32'))


def rolling_min_secs(series: pd.Series, w_sec: int) -> pd.Series:
    """시간창 최솟값"""
    return (series.astype('float32')
            .rolling(f'{w_sec}s', min_periods=1, closed='right')
            .min().astype('float32'))

# =============================================================================
# S_* 지표 생성 (1초 기반)
# =============================================================================

def build_s_features(df: pd.DataFrame, windows: List[int], log: List[str]) -> pd.DataFrame:
    """
    S_* 지표 생성 (1초 리샘플 → 시간창)

    Args:
        df: 입력 DataFrame
        windows: 시간창 리스트
        log: 로그 메시지 리스트

    Returns:
        S_* 지표가 추가된 DataFrame
    """
    print("[2/5] S_* 지표 생성 중 (1초 기반)...")

    result = df.copy()

    # 1초 베이스 생성
    sec_base = _create_1s_base(df, log)

    if sec_base is None:
        log.append("  ! S_* 생성 실패: 필수 컬럼 부족")
        print("  ! S_* 건너뜀 (필수 컬럼 부족)")
        return result

    # 틱 타임라인으로 정렬
    sec_aligned = sec_base.reindex(df.index, method='ffill').fillna(0)

    # 각 창별 지표 생성
    s_count = 0
    for w in windows:
        s_count += _add_s_window(result, sec_aligned, w, log)

    # 극값 추가
    s_count += _add_s_extremes(result, sec_aligned, log)

    # ret_1s
    if 'ret_1s' not in result.columns:
        midprice = get_col(df, 'midprice')
        if midprice is not None:
            mid_1s = midprice.resample('1s', label='right', closed='right').last()
            mid_1s_aligned = mid_1s.reindex(df.index, method='ffill')
            result['ret_1s'] = mid_1s_aligned.pct_change().fillna(0).astype('float32')
            s_count += 1

    log.append(f"  ✓ S_* {s_count}개 생성")
    print(f"  ✓ {s_count}개 S_* 지표 생성")
    return result


def _create_1s_base(df: pd.DataFrame, log: List[str]) -> Optional[pd.DataFrame]:
    """1초 베이스 생성"""
    agg_dict = {}

    # 거래량
    vol = get_col(df, 'trade_volume')
    if vol is not None:
        agg_dict['volume'] = 'sum'

    # 가격
    midprice = get_col(df, 'midprice')
    if midprice is not None:
        agg_dict['midprice'] = 'last'

    # 스프레드
    if 'spread' in df.columns:
        agg_dict['spread'] = 'mean'

    # 불균형
    if 'imbalance' in df.columns or 'bid_ask_imbalance' in df.columns:
        imb_col = 'imbalance' if 'imbalance' in df.columns else 'bid_ask_imbalance'
        agg_dict[imb_col] = 'mean'

    if not agg_dict:
        return None

    # 리샘플
    sec_df = df.resample('1s', label='right', closed='right').agg(agg_dict)
    sec_df['tick_count'] = df.resample('1s', label='right', closed='right').size()

    return sec_df.fillna(0).astype('float32')


def _add_s_window(df: pd.DataFrame, sec_aligned: pd.DataFrame, w: int, log: List[str]) -> int:
    """특정 창의 S_* 지표 추가"""
    count = 0

    # 1. levels_touched
    if 'tick_count' in sec_aligned.columns:
        df[f'S_levels_touched_{w}s'] = rolling_sum_secs(sec_aligned['tick_count'], w)
        count += 1

    # 2. uptick_streak
    if 'midprice' in sec_aligned.columns:
        ret = sec_aligned['midprice'].pct_change().fillna(0)
        uptick = (ret > 0).astype('float32')
        df[f'S_uptick_streak_len_{w}s'] = rolling_sum_secs(uptick, w)
        count += 1

    # 3-5는 depth 필요 (스킵 가능)

    # 6. intertrade_time_CV
    if 'tick_count' in sec_aligned.columns:
        cv = (rolling_std_secs(sec_aligned['tick_count'], w) /
              (rolling_mean_secs(sec_aligned['tick_count'], w) + 1e-6))
        df[f'S_intertrade_time_CV_{w}s'] = cv
        count += 1

    # 7. cancel_to_trade (cancel_qty 없으면 스킵)

    # 8. imbalance_persistence
    imb_col = 'imbalance' if 'imbalance' in sec_aligned.columns else 'bid_ask_imbalance'
    if imb_col in sec_aligned.columns:
        df[f'S_imbalance_persistence_L1_3_{w}s'] = rolling_mean_secs(
            sec_aligned[imb_col].abs(), w
        )
        count += 1

    # 9. spread_change
    if 'spread' in sec_aligned.columns:
        spread_chg = sec_aligned['spread'].pct_change().abs().fillna(0)
        df[f'S_spread_change_{w}s'] = rolling_mean_secs(spread_chg, w)
        count += 1

    return count


def _add_s_extremes(df: pd.DataFrame, sec_aligned: pd.DataFrame, log: List[str]) -> int:
    """1초 극값 추가"""
    count = 0

    # 간단한 극값만 추가 (upr, depth 등은 데이터 없으면 스킵)
    if 'volume' in sec_aligned.columns:
        df['S_max_volume_1s'] = sec_aligned['volume']
        count += 1

    return count

# =============================================================================
# T_* 지표 생성 (틱 기반)
# =============================================================================

def build_t_features(df: pd.DataFrame, windows: List[int], log: List[str]) -> pd.DataFrame:
    """
    T_* 지표 생성 (틱 단위 → 시간창)

    Args:
        df: 입력 DataFrame
        windows: 시간창 리스트
        log: 로그 메시지 리스트

    Returns:
        T_* 지표가 추가된 DataFrame
    """
    print("[3/5] T_* 지표 생성 중 (틱 기반)...")

    result = df.copy()

    # 틱 베이스 생성
    tick_base = _create_tick_base(df, log)

    t_count = 0
    for w in windows:
        t_count += _add_t_window(result, tick_base, w, log)

    # ret_1tick
    if 'ret_1tick' not in result.columns:
        midprice = get_col(df, 'midprice')
        if midprice is not None:
            result['ret_1tick'] = midprice.pct_change().fillna(0).astype('float32')
            t_count += 1

    log.append(f"  ✓ T_* {t_count}개 생성")
    print(f"  ✓ {t_count}개 T_* 지표 생성")
    return result


def _create_tick_base(df: pd.DataFrame, log: List[str]) -> pd.DataFrame:
    """틱 베이스 생성"""
    base = pd.DataFrame(index=df.index)

    # 가격 변화
    midprice = get_col(df, 'midprice')
    if midprice is not None:
        base['ret_tick'] = midprice.pct_change().fillna(0).astype('float32')
        base['is_uptick'] = (base['ret_tick'] > 0).astype('int8')
        base['price_change'] = (base['ret_tick'] != 0).astype('int8')

    # 거래량
    vol = get_col(df, 'trade_volume')
    if vol is not None:
        base['volume'] = vol

    # 스프레드
    if 'spread' in df.columns:
        base['spread'] = df['spread'].astype('float32')
        base['spread_change'] = df['spread'].pct_change().abs().fillna(0).astype('float32')

    # 불균형
    imb_col = 'imbalance' if 'imbalance' in df.columns else 'bid_ask_imbalance'
    if imb_col in df.columns:
        base['imbalance_abs'] = df[imb_col].abs().astype('float32')

    return base


def _add_t_window(df: pd.DataFrame, tick_base: pd.DataFrame, w: int, log: List[str]) -> int:
    """특정 창의 T_* 지표 추가"""
    count = 0

    # 1. levels_touched
    if 'price_change' in tick_base.columns:
        df[f'T_levels_touched_{w}s'] = rolling_sum_secs(tick_base['price_change'], w)
        count += 1

    # 2. uptick_streak
    if 'is_uptick' in tick_base.columns:
        df[f'T_uptick_streak_len_{w}s'] = rolling_sum_secs(tick_base['is_uptick'], w)
        count += 1

    # 6. intertrade_time_CV는 스킵 (복잡)

    # 8. imbalance_persistence
    if 'imbalance_abs' in tick_base.columns:
        df[f'T_imbalance_persistence_L1_3_{w}s'] = rolling_mean_secs(
            tick_base['imbalance_abs'], w
        )
        count += 1

    # 9. spread_change
    if 'spread_change' in tick_base.columns:
        df[f'T_spread_change_{w}s'] = rolling_mean_secs(tick_base['spread_change'], w)
        count += 1

    return count

# =============================================================================
# 타입 최적화
# =============================================================================

def optimize_dtypes(df: pd.DataFrame, log: List[str]) -> pd.DataFrame:
    """타입 최적화 (float32, int8)"""
    print("[4/5] 타입 최적화 중...")

    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
        elif df[col].dtype == 'int64':
            # 플래그류는 int8
            if col.startswith('is_') or col.endswith('_flag'):
                df[col] = df[col].astype('int8')

    log.append(f"  ✓ 타입 최적화 완료")
    print(f"  ✓ 타입 최적화 완료")
    return df

# =============================================================================
# 저장
# =============================================================================

def save_output(df: pd.DataFrame, output_path: str, output_format: str, log: List[str]):
    """결과 저장"""
    print(f"[5/5] 저장 중: {output_path}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 인덱스 리셋
    df_save = df.reset_index()

    if output_format == 'parquet':
        if not str(output_path).endswith('.parquet'):
            output_path = output_path.with_suffix('.parquet')
        df_save.to_parquet(output_path, compression='zstd', index=False)
    else:
        if not str(output_path).endswith('.csv'):
            output_path = output_path.with_suffix('.csv')
        df_save.to_csv(output_path, index=False, encoding='utf-8-sig')

    log.append(f"  ✓ 저장 완료: {output_path}")
    print(f"  ✓ 저장 완료: {output_path}")
    print(f"  최종 행: {len(df):,}")
    print(f"  최종 컬럼: {len(df.columns)}")

# =============================================================================
# 메인 파이프라인
# =============================================================================

def run_pipeline(input_path: str, output_path: str, windows: List[int],
                 output_format: str = 'parquet', add_features: bool = True):
    """
    메인 파이프라인 실행

    Args:
        input_path: 입력 파일
        output_path: 출력 파일
        windows: 시간창 리스트
        output_format: 출력 형식
        add_features: S_/T_* 지표 생성 여부
    """
    log = []

    print("=" * 60)
    print("V17 파이프라인 시작")
    print("=" * 60)
    print(f"입력: {input_path}")
    print(f"출력: {output_path}")
    print(f"시간창: {windows}")
    print(f"지표 생성: {add_features}")
    print("=" * 60)

    try:
        # 1. 로드
        df = load_data(input_path)
        log.append(f"로드: {len(df)}행, {len(df.columns)}컬럼")

        # 2-3. 지표 생성
        if add_features:
            df = build_s_features(df, windows, log)
            df = build_t_features(df, windows, log)
        else:
            print("[2/5] 지표 생성 건너뜀")
            print("[3/5] 지표 생성 건너뜀")

        # 4. 타입 최적화
        df = optimize_dtypes(df, log)

        # 5. 저장
        save_output(df, output_path, output_format, log)

        # 요약
        print("\n" + "=" * 60)
        print("✓ 완료")
        print("=" * 60)

        # S/T 컬럼 통계
        s_cols = [c for c in df.columns if c.startswith('S_')]
        t_cols = [c for c in df.columns if c.startswith('T_')]
        print(f"S_* 지표: {len(s_cols)}개")
        print(f"T_* 지표: {len(t_cols)}개")
        print(f"전체 컬럼: {len(df.columns)}개")

        # 샘플 미리보기
        print("\n샘플 (처음 3행, 처음 10컬럼):")
        print(df.reset_index().head(3).iloc[:, :10])

        # 로그 저장
        log_path = Path(output_path).with_suffix('.log')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(log))
        print(f"\n로그 저장: {log_path}")

        return True

    except Exception as e:
        print(f"\n✗ 오류: {e}")
        import traceback
        traceback.print_exc()
        return False

# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI 진입점"""
    parser = argparse.ArgumentParser(
        description='V17 통합 파이프라인',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--input', required=True, help='입력 파일')
    parser.add_argument('--output', required=True, help='출력 파일')
    parser.add_argument('--windows', default='5,10,30,45', help='시간창 (쉼표 구분)')
    parser.add_argument('--format', default='parquet', choices=['parquet', 'csv'])
    parser.add_argument('--add-features', action='store_true', default=True,
                       help='S_/T_* 지표 생성')
    parser.add_argument('--no-features', dest='add_features', action='store_false',
                       help='지표 생성 건너뛰기')

    args = parser.parse_args()

    windows = [int(w.strip()) for w in args.windows.split(',')]

    success = run_pipeline(
        args.input,
        args.output,
        windows,
        args.format,
        args.add_features
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
