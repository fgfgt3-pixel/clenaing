"""
CLI entry point for V17 upgrade pipeline

Usage:
    python -m v17_upgrade.cli upgrade --in INPUT.csv --out OUTPUT.csv
"""

import argparse
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

from . import schema
from . import s_features
from . import t_features
from . import quality


def upgrade_command(args):
    """
    Execute V17 upgrade pipeline

    Pipeline:
    1. Load CSV
    2. Apply rename + ensure base flags
    3. Generate S_* features
    4. Generate T_* features
    5. Calculate ret_1tick
    6. Reorder to target schema
    7. Generate quality report
    8. Save output CSV
    """
    print("\n" + "=" * 60)
    print("V17 Upgrade Pipeline")
    print("=" * 60)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"S_* windows: {args.s_windows}")
    print(f"T_* windows: {args.t_windows}")
    print(f"Tick halflife: {args.tick_halflife}")
    print("=" * 60 + "\n")

    try:
        # Step 1: Load CSV
        print("[1/8] Loading CSV...")
        df = pd.read_csv(args.input, parse_dates=['time'] if 'time' in pd.read_csv(args.input, nrows=0).columns else [])

        # Set index to datetime if available
        if 'time' in df.columns:
            df = df.set_index('time')
        elif 'ts' in df.columns:
            df['ts'] = pd.to_datetime(df['ts'])
            df = df.set_index('ts')
        else:
            print("  ! Warning: No time/ts column found, using default index")

        print(f"  OK Loaded {len(df):,} rows, {len(df.columns)} columns")

        # Step 2: Rename + base flags
        print("[2/8] Applying schema transformations...")
        df = schema.apply_rename(df)
        df = schema.ensure_base_flags(df)
        print(f"  OK Schema standardized")

        # Step 3: Generate S_* features
        print("[3/8] Generating S_* features (second-based)...")
        s_start = datetime.now()
        df = s_features.compute_s_features(df, windows=args.s_windows)
        s_duration = (datetime.now() - s_start).total_seconds()
        s_cols = [c for c in df.columns if c.startswith('S_')]
        print(f"  OK Generated {len(s_cols)} S_* features ({s_duration:.1f}s)")

        # Step 4: Generate T_* features
        print("[4/8] Generating T_* features (tick-based)...")
        t_start = datetime.now()
        df = t_features.compute_t_features(df, windows=args.t_windows, halflife=args.tick_halflife)
        t_duration = (datetime.now() - t_start).total_seconds()
        t_cols = [c for c in df.columns if c.startswith('T_')]
        print(f"  OK Generated {len(t_cols)} T_* features ({t_duration:.1f}s)")

        # Step 5: Calculate ret_1tick
        print("[5/8] Calculating ret_1tick...")
        if 'symbol' in df.columns:
            df['ret_1tick'] = df.groupby('symbol')['midprice'].pct_change().fillna(0.0)
        else:
            df['ret_1tick'] = df['midprice'].pct_change().fillna(0.0)
        print(f"  OK ret_1tick calculated")

        # Step 6: Reorder to target schema
        print("[6/8] Reordering columns to target schema...")
        df, report_dict = schema.reorder_to_target(df)
        print(f"  OK Final: {len(df.columns)} columns (target: {report_dict['target_columns']})")

        if report_dict['missing_columns']:
            print(f"  ! Warning: {len(report_dict['missing_columns'])} columns missing")

        # Step 7: Generate quality report
        print("[7/8] Generating quality report...")

        must_include = [
            "ts", "symbol", "midprice", "is_halt", "is_missing", "quality_flag",
            "S_levels_touched_5s", "S_uptick_streak_len_10s", "S_trade_size_entropy_30s", "S_spread_change_45s",
            "T_levels_touched_5s", "T_uptick_streak_len_10s", "T_trade_size_entropy_30s", "T_spread_change_45s",
            "S_max_upr_1s", "S_min_depth_L1_3_1s", "S_max_cancel_1s_proxy",
            "ret_1s", "ret_1tick"
        ]

        # Create reports directory
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"upgrade_{timestamp}.md"

        quality.generate_report(df, report_dict, must_include, output_path=str(report_path))
        print(f"  OK Report saved: {report_path}")

        # Step 8: Save output CSV
        print("[8/8] Saving output CSV...")

        # Reset index to include timestamp as column
        df_output = df.reset_index()

        df_output.to_csv(args.output, index=False, encoding='utf-8')
        print(f"  OK Saved: {args.output}")

        # Final summary
        print("\n" + "=" * 60)
        print("✓ V17 Upgrade Complete")
        print("=" * 60)
        print(f"Final rows: {len(df):,}")
        print(f"Final columns: {len(df.columns)}")
        print(f"S_* features: {len(s_cols)}")
        print(f"T_* features: {len(t_cols)}")
        print(f"Total time: S_*={s_duration:.1f}s, T_*={t_duration:.1f}s")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="V17 Tick Data Upgrade Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Upgrade command
    upgrade_parser = subparsers.add_parser('upgrade', help='Upgrade CSV to V17 schema')
    upgrade_parser.add_argument('--in', dest='input', required=True, help='Input CSV file path')
    upgrade_parser.add_argument('--out', dest='output', required=True, help='Output CSV file path')
    upgrade_parser.add_argument(
        '--s-windows',
        type=int,
        nargs='+',
        default=[5, 10, 30, 45],
        help='S_* time windows (seconds)'
    )
    upgrade_parser.add_argument(
        '--t-windows',
        type=int,
        nargs='+',
        default=[5, 10, 30, 45],
        help='T_* time windows (seconds)'
    )
    upgrade_parser.add_argument(
        '--tick-halflife',
        type=float,
        default=8,
        help='EMA halflife for tick window estimation'
    )

    args = parser.parse_args()

    if args.command == 'upgrade':
        upgrade_command(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
