"""
간단 실행 스크립트

raw/ 폴더의 파일을 읽어서 지표를 적용하고 cleaned/ 폴더에 저장
"""

import os
import sys
import glob
from pathlib import Path

# UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

import io_loader
import s_features
import t_features
import schema
import export


def process_file(input_path, output_dir='cleaned', windows=[5, 10, 30, 45], add_features=True):
    """
    단일 파일 처리

    Args:
        input_path: 입력 파일 경로
        output_dir: 출력 디렉토리
        windows: 시간창 리스트
        add_features: 지표 추가 여부 (False면 기존 데이터만 정리)
    """
    print(f"\n처리 중: {input_path}")
    print("=" * 60)

    # 1. 데이터 로드
    print("[1/5] 데이터 로딩...")
    df = io_loader.load_tick_data(input_path, validate_columns=False)
    print(f"  ✓ {len(df):,}개 틱 로드")
    print(f"  ✓ 기존 컬럼 {len(df.columns)}개")

    # 2. S_* 지표 생성 (옵션)
    if add_features:
        print("[2/5] S_* 지표 생성 중 (1초 기반)...")
        try:
            df = s_features.compute_s_features(df, windows=windows)
            if 'ret_1s' not in df.columns:
                df['ret_1s'] = s_features.compute_ret_1s(df)
            s_cols = [c for c in df.columns if c.startswith('S_')]
            print(f"  ✓ {len(s_cols)}개 S_* 지표 생성")
        except Exception as e:
            print(f"  ! S_* 지표 생성 건너뜀 (필수 컬럼 없음): {e}")
    else:
        print("[2/5] 지표 생성 건너뜀 (기존 데이터 사용)")

    # 3. T_* 지표 생성 (옵션)
    if add_features:
        print("[3/5] T_* 지표 생성 중 (틱 기반)...")
        try:
            df = t_features.compute_t_features(df, windows=windows)
            if 'ret_1tick' not in df.columns:
                df['ret_1tick'] = t_features.compute_ret_1tick(df)
            t_cols = [c for c in df.columns if c.startswith('T_')]
            print(f"  ✓ {len(t_cols)}개 T_* 지표 생성")
        except Exception as e:
            print(f"  ! T_* 지표 생성 건너뜀 (필수 컬럼 없음): {e}")
    else:
        print("[3/5] 지표 생성 건너뜀 (기존 데이터 사용)")

    # 4. 타입 최적화
    print("[4/5] 타입 최적화 중...")
    df = schema.optimize_dtypes(df)
    df = schema.add_metadata(df)
    print(f"  ✓ 최종 {len(df.columns)}개 컬럼")

    # 5. 저장
    print("[5/5] 저장 중...")
    df = export.prepare_for_export(df, add_date_partition=False)

    # 출력 파일명 생성
    input_filename = Path(input_path).stem
    output_path = Path(output_dir) / f"{input_filename}_cleaned.csv"

    # CSV로 저장 (pyarrow 없을 경우 대비)
    try:
        output_parquet = Path(output_dir) / f"{input_filename}_cleaned.parquet"
        export.save_data(df, str(output_parquet), output_format='parquet', compression='zstd', save_csv_also=True)
    except ImportError:
        print("  ! Parquet 저장 실패 (pyarrow 없음), CSV만 저장")
        export.save_data(df, str(output_path), output_format='csv', save_csv_also=False)

    print("=" * 60)
    print(f"✓ 완료: {output_path}")
    print(f"  최종 행: {len(df):,}")
    print(f"  최종 컬럼: {len(df.columns)}")
    print()


def process_all_files(input_dir='raw', output_dir='cleaned', windows=[5, 10, 30, 45], add_features=False):
    """
    raw/ 폴더의 모든 파일 처리

    Args:
        input_dir: 입력 디렉토리
        output_dir: 출력 디렉토리
        windows: 시간창 리스트
        add_features: 지표 추가 여부 (기본 False - 기존 데이터만 정리)
    """
    # 입력 파일 찾기
    input_files = []
    for ext in ['*.parquet', '*.csv']:
        input_files.extend(glob.glob(os.path.join(input_dir, ext)))

    if not input_files:
        print(f"\n경고: {input_dir}/ 폴더에 파일이 없습니다.")
        print("파일을 raw/ 폴더에 넣고 다시 실행하세요.")
        return

    print("\n" + "=" * 60)
    print(f"V17 데이터 처리 시작")
    print("=" * 60)
    print(f"입력 폴더: {input_dir}/")
    print(f"출력 폴더: {output_dir}/")
    print(f"파일 수: {len(input_files)}개")
    print(f"시간창: {windows}")
    print("=" * 60)

    # 출력 폴더 생성
    Path(output_dir).mkdir(exist_ok=True)

    # 각 파일 처리
    for i, file_path in enumerate(input_files, 1):
        print(f"\n[{i}/{len(input_files)}] {os.path.basename(file_path)}")
        try:
            process_file(file_path, output_dir, windows, add_features)
        except Exception as e:
            print(f"✗ 오류: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("✓ 전체 처리 완료")
    print("=" * 60)


if __name__ == '__main__':
    # raw/ 폴더의 모든 파일 처리
    process_all_files(
        input_dir='raw',
        output_dir='cleaned',
        windows=[5, 10, 30, 45],
        add_features=True  # S_*/T_* 지표 생성
    )
