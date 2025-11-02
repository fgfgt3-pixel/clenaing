"""
V17 파이프라인 CLI

사용자 인터페이스 (기존 호환):
python main.py --input data/raw/file.parquet --output data/v17/ --windows 5,10,30,45
"""

import argparse
import sys
from pathlib import Path
from typing import List

import io_loader
import s_features
import t_features
import schema
import export


def parse_args():
    """CLI 인자 파싱"""
    parser = argparse.ArgumentParser(
        description='V17 틱 데이터 파이프라인 (미래 차단 · 시간창 일관화)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 필수 인자
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='입력 파일 경로 (CSV/Parquet)'
    )

    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='출력 경로 (파일 또는 디렉토리)'
    )

    # 선택 인자
    parser.add_argument(
        '--windows',
        type=str,
        default='5,10,30,45',
        help='시간창 리스트 (쉼표 구분, 초 단위)'
    )

    parser.add_argument(
        '--output-format',
        type=str,
        choices=['parquet', 'csv'],
        default='parquet',
        help='출력 형식'
    )

    parser.add_argument(
        '--compress',
        type=str,
        choices=['zstd', 'snappy', 'gzip', 'none'],
        default='zstd',
        help='압축 방식 (Parquet 전용)'
    )

    parser.add_argument(
        '--partition-cols',
        type=str,
        default=None,
        help='파티션 컬럼 (쉼표 구분, 예: dt,symbol)'
    )

    parser.add_argument(
        '--include-labels',
        action='store_true',
        help='라벨/평가 메타 포함 (있는 경우)'
    )

    parser.add_argument(
        '--no-validate-columns',
        action='store_true',
        help='필수 컬럼 검증 건너뛰기'
    )

    parser.add_argument(
        '--save-schema',
        type=str,
        default=None,
        help='스키마 JSON 저장 경로 (선택)'
    )

    return parser.parse_args()


def main():
    """메인 파이프라인 실행"""
    args = parse_args()

    print("=" * 60)
    print("V17 틱 데이터 파이프라인")
    print("미래 차단 · 시간창 일관화 · 실전 동형")
    print("=" * 60)

    # 1. 시간창 파싱
    try:
        windows = [int(w.strip()) for w in args.windows.split(',')]
    except ValueError:
        print(f"오류: 시간창 형식 오류 ({args.windows})")
        sys.exit(1)

    print(f"\n설정:")
    print(f"  입력: {args.input}")
    print(f"  출력: {args.output}")
    print(f"  시간창: {windows}")
    print(f"  출력 형식: {args.output_format}")
    print(f"  압축: {args.compress}")

    # 2. 데이터 로드
    print(f"\n[1/6] 데이터 로딩 중...")
    try:
        df = io_loader.load_tick_data(
            args.input,
            validate_columns=not args.no_validate_columns
        )
        print(f"  ✓ 로드 완료: {len(df):,}개 틱")
    except Exception as e:
        print(f"  ✗ 로드 실패: {e}")
        sys.exit(1)

    # 3. S_* 지표 생성
    print(f"\n[2/6] S_* 지표 생성 중 (1초 기반)...")
    try:
        df = s_features.compute_s_features(df, windows=windows)

        # ret_1s 추가
        df['ret_1s'] = s_features.compute_ret_1s(df)

        s_cols = [c for c in df.columns if c.startswith('S_')]
        print(f"  ✓ S_* 지표 생성 완료: {len(s_cols)}개 컬럼")
    except Exception as e:
        print(f"  ✗ S_* 생성 실패: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 4. T_* 지표 생성
    print(f"\n[3/6] T_* 지표 생성 중 (틱 기반)...")
    try:
        df = t_features.compute_t_features(df, windows=windows)

        # ret_1tick 추가
        df['ret_1tick'] = t_features.compute_ret_1tick(df)

        t_cols = [c for c in df.columns if c.startswith('T_')]
        print(f"  ✓ T_* 지표 생성 완료: {len(t_cols)}개 컬럼")
    except Exception as e:
        print(f"  ✗ T_* 생성 실패: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 5. 타입 최적화 및 메타데이터
    print(f"\n[4/6] 타입 최적화 및 메타데이터 추가 중...")
    try:
        df = schema.optimize_dtypes(df)
        df = schema.add_metadata(df, version=schema.FEATURE_VERSION)
        print(f"  ✓ 최적화 완료")
    except Exception as e:
        print(f"  경고: 타입 최적화 실패 (계속 진행): {e}")

    # 6. 내보내기 준비
    print(f"\n[5/6] 내보내기 준비 중...")
    try:
        df = export.prepare_for_export(df, add_date_partition=True)
        print(f"  ✓ 준비 완료: {len(df.columns)}개 컬럼")
    except Exception as e:
        print(f"  ✗ 준비 실패: {e}")
        sys.exit(1)

    # 7. 저장
    print(f"\n[6/6] 저장 중...")
    try:
        # 파티션 컬럼 파싱
        partition_cols = None
        if args.partition_cols:
            partition_cols = [c.strip() for c in args.partition_cols.split(',')]

        # 압축 설정
        compression = None if args.compress == 'none' else args.compress

        # 저장
        export.save_data(
            df,
            args.output,
            output_format=args.output_format,
            partition_cols=partition_cols,
            compression=compression
        )
    except Exception as e:
        print(f"  ✗ 저장 실패: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 8. 스키마 저장 (선택)
    if args.save_schema:
        print(f"\n[추가] 스키마 JSON 저장 중...")
        try:
            schema.save_schema_json(args.save_schema)
        except Exception as e:
            print(f"  경고: 스키마 저장 실패: {e}")

    # 완료
    print("\n" + "=" * 60)
    print("✓ 파이프라인 완료")
    print(f"  최종 컬럼 수: {len(df.columns)}")
    print(f"  최종 행 수: {len(df):,}")
    print(f"  출력: {args.output}")
    print("=" * 60)


if __name__ == '__main__':
    main()
