"""
출력 저장 (Parquet/CSV)

Parquet: ZSTD 압축, 파티셔닝 지원
CSV: 옵션으로 제공
"""

from pathlib import Path
from typing import Optional, List
import pandas as pd


def save_parquet(
    df: pd.DataFrame,
    output_path: str,
    partition_cols: Optional[List[str]] = None,
    compression: str = 'zstd'
) -> None:
    """
    Parquet 형식으로 저장

    Args:
        df: 저장할 DataFrame
        output_path: 출력 경로 (파일 또는 디렉토리)
        partition_cols: 파티션 컬럼 리스트 (예: ['dt', 'symbol'])
        compression: 압축 방식 ('zstd', 'snappy', 'gzip', None)
    """
    output_path = Path(output_path)

    # 파티션 사용 시
    if partition_cols:
        # 파티션 컬럼 존재 여부 확인
        missing = set(partition_cols) - set(df.columns)
        if missing:
            print(f"경고: 파티션 컬럼 누락 {missing}, 파티션 없이 저장합니다")
            partition_cols = None

    # 인덱스 리셋 (Parquet 저장 시 인덱스를 컬럼으로)
    df_to_save = df.reset_index()

    if partition_cols:
        # 파티션 저장 (디렉토리 구조)
        output_path.mkdir(parents=True, exist_ok=True)

        df_to_save.to_parquet(
            output_path,
            engine='pyarrow',
            compression=compression,
            partition_cols=partition_cols,
            index=False
        )
        print(f"Parquet 저장 완료 (파티션): {output_path}")
    else:
        # 단일 파일 저장
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 확장자 확인
        if output_path.suffix != '.parquet':
            output_path = output_path.with_suffix('.parquet')

        df_to_save.to_parquet(
            output_path,
            engine='pyarrow',
            compression=compression,
            index=False
        )
        print(f"Parquet 저장 완료: {output_path}")


def save_csv(
    df: pd.DataFrame,
    output_path: str,
    sep: str = ',',
    encoding: str = 'utf-8'
) -> None:
    """
    CSV 형식으로 저장

    Args:
        df: 저장할 DataFrame
        output_path: 출력 경로
        sep: 구분자
        encoding: 인코딩
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 확장자 확인
    if output_path.suffix != '.csv':
        output_path = output_path.with_suffix('.csv')

    # 인덱스 리셋 (타임스탬프를 컬럼으로)
    df_to_save = df.reset_index()

    df_to_save.to_csv(
        output_path,
        sep=sep,
        encoding=encoding,
        index=False
    )
    print(f"CSV 저장 완료: {output_path}")


def save_data(
    df: pd.DataFrame,
    output_path: str,
    output_format: str = 'parquet',
    partition_cols: Optional[List[str]] = None,
    compression: str = 'zstd',
    save_csv_also: bool = True
) -> None:
    """
    지정된 형식으로 데이터 저장 (통합 인터페이스)

    Args:
        df: 저장할 DataFrame
        output_path: 출력 경로
        output_format: 출력 형식 ('parquet' 또는 'csv')
        partition_cols: 파티션 컬럼 (Parquet 전용)
        compression: 압축 방식 (Parquet 전용)
        save_csv_also: Parquet과 함께 CSV도 저장할지 여부 (기본 True)
    """
    if output_format.lower() == 'parquet':
        save_parquet(df, output_path, partition_cols, compression)

        # CSV도 함께 저장
        if save_csv_also:
            csv_path = Path(output_path).with_suffix('.csv')
            save_csv(df, str(csv_path))

    elif output_format.lower() == 'csv':
        save_csv(df, output_path)
    else:
        raise ValueError(f"지원하지 않는 출력 형식: {output_format}")


def add_dt_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    일자 컬럼 추가 (파티션용)

    Args:
        df: 입력 DataFrame (DatetimeIndex)

    Returns:
        'dt' 컬럼이 추가된 DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame은 DatetimeIndex를 가져야 합니다")

    df = df.copy()
    df['dt'] = df.index.date.astype(str)

    return df


def prepare_for_export(
    df: pd.DataFrame,
    add_date_partition: bool = True
) -> pd.DataFrame:
    """
    내보내기 전 최종 준비

    Args:
        df: 입력 DataFrame
        add_date_partition: 일자 파티션 컬럼 추가 여부

    Returns:
        내보내기 준비된 DataFrame
    """
    df = df.copy()

    # 일자 파티션 컬럼 추가
    if add_date_partition and 'dt' not in df.columns:
        df = add_dt_column(df)

    # NaN/Inf 처리
    df = df.replace([float('inf'), float('-inf')], float('nan'))

    return df
