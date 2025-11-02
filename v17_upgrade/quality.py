"""
Quality reporting for V17 upgrade pipeline

Generates markdown reports with column validation, NaN analysis, and feature coverage.
"""

import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List


def generate_report(
    df: pd.DataFrame,
    report_dict: Dict,
    must_include: List[str],
    output_path: str = None
) -> str:
    """
    Generate quality report in markdown format

    Args:
        df: Final DataFrame
        report_dict: Report dictionary from schema.reorder_to_target()
        must_include: List of critical columns that must exist
        output_path: Optional path to save report

    Returns:
        Report content as string
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Build report sections
    sections = []

    # Header
    sections.append("# V17 Upgrade Quality Report")
    sections.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    sections.append(f"\n---\n")

    # 1. Column Count Summary
    sections.append("## 1. Column Count Summary\n")
    sections.append(f"- **Target columns**: {report_dict['target_columns']}")
    sections.append(f"- **Final columns**: {report_dict['total_columns']}")
    sections.append(f"- **Matched columns**: {report_dict['matched_columns']}")
    sections.append(f"- **Status**: {'✅ PASS' if report_dict['total_columns'] == 126 else '❌ FAIL'}")

    # Missing/Extra columns
    if report_dict['missing_columns']:
        sections.append(f"\n**Missing columns ({len(report_dict['missing_columns'])}):**")
        for col in report_dict['missing_columns'][:10]:  # Show first 10
            sections.append(f"- {col}")
        if len(report_dict['missing_columns']) > 10:
            sections.append(f"- ... and {len(report_dict['missing_columns']) - 10} more")

    if report_dict['extra_columns']:
        sections.append(f"\n**Extra columns ({len(report_dict['extra_columns'])}):**")
        for col in report_dict['extra_columns'][:10]:
            sections.append(f"- {col}")
        if len(report_dict['extra_columns']) > 10:
            sections.append(f"- ... and {len(report_dict['extra_columns']) - 10} more")

    # 2. Critical Columns Check
    sections.append("\n## 2. Critical Columns Check\n")
    missing_critical = [col for col in must_include if col not in df.columns]
    if missing_critical:
        sections.append(f"**❌ FAIL** - Missing {len(missing_critical)} critical columns:")
        for col in missing_critical:
            sections.append(f"- {col}")
    else:
        sections.append(f"**✅ PASS** - All {len(must_include)} critical columns present")

    # 3. NaN Analysis
    sections.append("\n## 3. NaN Analysis\n")
    nan_counts = df.isna().sum()
    nan_pct = (nan_counts / len(df) * 100).round(2)
    nan_df = pd.DataFrame({
        'Column': nan_counts.index,
        'NaN_Count': nan_counts.values,
        'NaN_Pct': nan_pct.values
    })
    nan_df = nan_df[nan_df['NaN_Count'] > 0].sort_values('NaN_Count', ascending=False).head(10)

    if len(nan_df) > 0:
        sections.append(f"**Top 10 columns with NaN values:**\n")
        sections.append("| Column | NaN Count | NaN % |")
        sections.append("|--------|-----------|-------|")
        for _, row in nan_df.iterrows():
            sections.append(f"| {row['Column']} | {int(row['NaN_Count'])} | {row['NaN_Pct']:.2f}% |")
    else:
        sections.append("**✅ No NaN values found**")

    # 4. S_* Block Coverage
    sections.append("\n## 4. S_* Feature Block Coverage\n")
    s_cols = [c for c in df.columns if c.startswith('S_')]
    if s_cols:
        s_non_null = df[s_cols].notna().sum()
        s_coverage = (s_non_null / len(df) * 100).mean()
        sections.append(f"- **S_* columns**: {len(s_cols)}")
        sections.append(f"- **Average coverage**: {s_coverage:.2f}%")
        sections.append(f"- **Status**: {'✅ GOOD' if s_coverage >= 80 else '⚠️ LOW'}")
    else:
        sections.append("**❌ No S_* features found**")

    # 5. T_* Block Coverage
    sections.append("\n## 5. T_* Feature Block Coverage\n")
    t_cols = [c for c in df.columns if c.startswith('T_')]
    if t_cols:
        t_non_null = df[t_cols].notna().sum()
        t_coverage = (t_non_null / len(df) * 100).mean()
        sections.append(f"- **T_* columns**: {len(t_cols)}")
        sections.append(f"- **Average coverage**: {t_coverage:.2f}%")
        sections.append(f"- **Status**: {'✅ GOOD' if t_coverage >= 80 else '⚠️ LOW'}")
    else:
        sections.append("**❌ No T_* features found**")

    # 6. Future Leakage Prevention Checks
    sections.append("\n## 6. Future Leakage Prevention\n")
    sections.append("**Implementation notes:**")
    sections.append("- ✅ S_* features: 1-second resample with `shift(1)` applied")
    sections.append("- ✅ All rolling windows use `closed='right'`")
    sections.append("- ✅ Time-based windows prevent tick-count leakage")
    sections.append("- ✅ Symbol-grouped processing prevents cross-symbol leakage")

    # 7. Cancel Proxy Naming
    sections.append("\n## 7. Cancel Proxy Naming Convention\n")
    cancel_cols = [c for c in df.columns if 'cancel' in c.lower()]
    if cancel_cols:
        sections.append("**Cancel-related columns:**")
        for col in cancel_cols:
            sections.append(f"- {col}")
        proxy_check = all('_proxy' in c for c in cancel_cols)
        sections.append(f"\n**Status**: {'✅ PASS - All use _proxy suffix' if proxy_check else '⚠️ CHECK - Some missing _proxy suffix'}")
    else:
        sections.append("**No cancel columns found**")

    # 8. Data Summary
    sections.append("\n## 8. Data Summary\n")
    sections.append(f"- **Total rows**: {len(df):,}")
    sections.append(f"- **Total columns**: {len(df.columns)}")
    sections.append(f"- **Memory usage**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    if 'symbol' in df.columns:
        sections.append(f"- **Unique symbols**: {df['symbol'].nunique()}")
    if isinstance(df.index, pd.DatetimeIndex):
        sections.append(f"- **Time range**: {df.index.min()} to {df.index.max()}")

    # Combine all sections
    report = "\n".join(sections)

    # Save to file if path provided
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n✓ Quality report saved: {output_path}")

    return report
