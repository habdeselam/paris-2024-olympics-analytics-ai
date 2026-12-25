"""Run Step 1 data cleaning, enrichment, validation, and export pipeline."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.config import (
    EXTERNAL_DATA_DIR,
    PROCESSED_CSV_DIR,
    PROCESSED_DATA_DIR,
    PROCESSED_PARQUET_DIR,
    RAW_DATA_DIR,
)
from src.data.enrich import build_all_tables, generate_data_dictionary, validate_outputs


def _export_tables(
    tables: dict[str, pd.DataFrame],
    parquet_dir: Path,
    csv_dir: Path,
    label: str,
) -> None:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    for name, df in tables.items():
        pq_path = parquet_dir / f"{name}.parquet"
        csv_path = csv_dir / f"{name}.csv"
        df.to_parquet(pq_path, index=False)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        pq_kb = pq_path.stat().st_size / 1024
        csv_kb = csv_path.stat().st_size / 1024
        print(
            f"  [{label:9s}] {name:20s} {len(df):6,d} rows x {len(df.columns):2d} cols "
            f"| parquet={pq_kb:7.1f} KB | csv={csv_kb:8.1f} KB"
        )


def main() -> None:
    print("Building cleaned & enriched Paris 2024 tables...")
    main_tables, secondary_tables, audit_summary = build_all_tables(
        RAW_DATA_DIR, EXTERNAL_DATA_DIR
    )
    print("Running strict data quality assertions...")
    validate_outputs(main_tables, secondary_tables, audit_summary)
    print("All validation assertions PASSED.")

    print("\nExporting tables (Parquet + UTF-8-SIG CSV):")
    _export_tables(main_tables, PROCESSED_PARQUET_DIR, PROCESSED_CSV_DIR, "main")
    _export_tables(
        secondary_tables,
        PROCESSED_PARQUET_DIR / "secondary",
        PROCESSED_CSV_DIR / "secondary",
        "secondary",
    )

    dict_path = PROCESSED_DATA_DIR / "data_dictionary.md"
    generate_data_dictionary(main_tables, secondary_tables, audit_summary, dict_path)
    print(f"\nGenerated data dictionary: {dict_path}")

    pq_total_mb = sum(
        p.stat().st_size for p in PROCESSED_PARQUET_DIR.rglob("*.parquet")
    ) / (1024 * 1024)
    csv_total_mb = sum(
        p.stat().st_size for p in PROCESSED_CSV_DIR.rglob("*.csv")
    ) / (1024 * 1024)
    print(
        f"Total size | parquet: {pq_total_mb:.2f} MB | csv: {csv_total_mb:.2f} MB"
    )
    if audit_summary["medal_discrepancies"]:
        print("Medal audit discrepancies:", audit_summary["medal_discrepancies"])


if __name__ == "__main__":
    main()
