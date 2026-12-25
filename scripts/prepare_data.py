"""Run Step 1 data cleaning, enrichment, validation, export, and optional W&B logging."""

import argparse
import sys
from pathlib import Path
from typing import Any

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
) -> list[dict[str, Any]]:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    inventory: list[dict[str, Any]] = []

    for name, df in tables.items():
        pq_path = parquet_dir / f"{name}.parquet"
        csv_path = csv_dir / f"{name}.csv"
        df.to_parquet(pq_path, index=False)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        pq_kb = round(pq_path.stat().st_size / 1024, 1)
        csv_kb = round(csv_path.stat().st_size / 1024, 1)
        print(
            f"  [{label:9s}] {name:20s} {len(df):6,d} rows x {len(df.columns):2d} cols "
            f"| parquet={pq_kb:7.1f} KB | csv={csv_kb:8.1f} KB"
        )
        inventory.append(
            {
                "tier": label,
                "table_name": name,
                "rows": int(len(df)),
                "cols": int(len(df.columns)),
                "parquet_kb": pq_kb,
                "csv_kb": csv_kb,
            }
        )
    return inventory


def _log_to_wandb(
    run_name: str,
    artifact_alias: str,
    main_tables: dict[str, pd.DataFrame],
    inventory: list[dict[str, Any]],
    audit_summary: dict[str, Any],
    dict_path: Path,
    pq_total_mb: float,
) -> None:
    import wandb

    from src.mlops.wandb_registry import init_named_run, log_dataset_artifact

    config = {
        "pipeline": "step1-data-cleaning-enrichment",
        "source_dataset": "piterfm/paris-2024-olympic-summer-games",
        "raw_csv_count": 58,
        "main_table_count": len(main_tables),
        "secondary_table_count": len(inventory) - len(main_tables),
        "skipped_raw_files": ["schedules_preliminary.csv"],
        "output_formats": ["parquet", "csv"],
        "outlier_policy": "flag-sport-relative-zscore-keep-real-athletes",
        "imputation_policy": "deterministic-only-no-global-ml-leakage",
    }
    run = init_named_run(
        name=run_name,
        job_type="dataset-build",
        group="step1-data-pipeline",
        tags=["step1", "dataset", "deep-clean", "paris-2024", "parquet"],
        config=config,
        notes="Deep-cleaned Paris 2024 tables: deterministic backfills, IRM harmonization, invalid durations nulled, sport-relative outlier flags.",
    )
    try:
        metrics = {
            "data/athletes_rows": int(len(main_tables["athletes"])),
            "data/countries_rows": int(len(main_tables["countries"])),
            "data/medals_rows": int(len(main_tables["medals"])),
            "data/schedules_rows": int(len(main_tables["schedules"])),
            "data/results_rows": int(len(main_tables["results"])),
            "data/total_parquet_mb": round(pq_total_mb, 3),
            "data/schedule_dups_removed": int(audit_summary["schedule_dups_removed"]),
            "data/schedules_duration_nulled": int(
                audit_summary["schedules_zero_or_cancelled_duration_nulled"]
            ),
            "data/historical_teams_removed": int(audit_summary["historical_teams_removed"]),
            "data/paris2024_teams_rows": int(audit_summary["paris2024_teams_rows"]),
            "data/medals_code_backfilled": int(audit_summary["medals_code_backfilled"]),
            "data/results_venues_backfilled": int(audit_summary["results_venues_backfilled"]),
            "data/results_venues_still_null": int(audit_summary["results_venues_still_null"]),
            "data/athletes_age_extreme_count": int(audit_summary["athletes_age_extreme_count"]),
            "data/athletes_height_extreme_count": int(audit_summary["athletes_height_extreme_count"]),
            "data/venue_aliases_applied": int(audit_summary["venue_aliases_applied"]),
            "data/noc_geo_count": int(audit_summary["noc_geo_count"]),
            "data/venues_coords_count": int(audit_summary["venues_coords_count"]),
        }
        table = wandb.Table(
            columns=["tier", "table_name", "rows", "cols", "parquet_kb", "csv_kb"]
        )
        for item in inventory:
            table.add_data(
                item["tier"],
                item["table_name"],
                item["rows"],
                item["cols"],
                item["parquet_kb"],
                item["csv_kb"],
            )
        run.log({**metrics, "data/table_inventory": table})

        aliases = ["latest", artifact_alias]
        artifact = log_dataset_artifact(
            run=run,
            artifact_name="paris-2024-clean-dataset",
            parquet_dir=PROCESSED_PARQUET_DIR,
            external_dir=EXTERNAL_DATA_DIR,
            data_dictionary_path=dict_path,
            metadata={
                "source": "piterfm/paris-2024-olympic-summer-games",
                "main_tables": list(main_tables.keys()),
                "total_parquet_mb": round(pq_total_mb, 3),
                "medal_discrepancies": audit_summary["medal_discrepancies"],
                "historical_teams_removed": int(audit_summary["historical_teams_removed"]),
                "paris2024_teams_rows": int(audit_summary["paris2024_teams_rows"]),
                "results_venues_backfilled": int(audit_summary["results_venues_backfilled"]),
                "athletes_age_extreme_count": int(audit_summary["athletes_age_extreme_count"]),
                "athletes_height_extreme_count": int(audit_summary["athletes_height_extreme_count"]),
            },
            description=(
                "Deep-cleaned & enriched Paris 2024 dataset: 5 main + 5 secondary Parquet tables, "
                "deterministic backfills, IRM harmonization, sport-relative outlier flags, and data dictionary."
            ),
            aliases=aliases,
        )
        print(f"\nW&B run URL: {run.url}")
        print(f"W&B artifact logged: {artifact.name} (aliases: {', '.join(aliases)})")
    finally:
        run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-wandb",
        action="store_true",
        help="Log metrics, table inventory, and cleaned dataset artifact to W&B.",
    )
    parser.add_argument(
        "--run-name",
        default="dataset-v3-step1-final",
        help="Explicit descriptive W&B run name (never auto-generated).",
    )
    parser.add_argument(
        "--artifact-alias",
        default="v3-step1-final",
        help="Version alias for the W&B dataset artifact (paired with 'latest').",
    )
    args = parser.parse_args()

    print("Building cleaned & enriched Paris 2024 tables...")
    main_tables, secondary_tables, audit_summary = build_all_tables(
        RAW_DATA_DIR, EXTERNAL_DATA_DIR
    )
    print("Running strict data quality assertions...")
    validate_outputs(main_tables, secondary_tables, audit_summary)
    print("All validation assertions PASSED.")

    print("\nExporting tables (Parquet + UTF-8-SIG CSV):")
    inventory = _export_tables(main_tables, PROCESSED_PARQUET_DIR, PROCESSED_CSV_DIR, "main")
    inventory.extend(
        _export_tables(
            secondary_tables,
            PROCESSED_PARQUET_DIR / "secondary",
            PROCESSED_CSV_DIR / "secondary",
            "secondary",
        )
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

    if args.log_wandb:
        _log_to_wandb(
            run_name=args.run_name,
            artifact_alias=args.artifact_alias,
            main_tables=main_tables,
            inventory=inventory,
            audit_summary=audit_summary,
            dict_path=dict_path,
            pq_total_mb=pq_total_mb,
        )


if __name__ == "__main__":
    main()
