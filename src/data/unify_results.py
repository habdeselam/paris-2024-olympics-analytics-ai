"""Harmonize sport-level result CSVs into one canonical table."""

from pathlib import Path

import pandas as pd

CORE_COLUMNS = [
    "date",
    "discipline_code",
    "discipline_name",
    "event_code",
    "event_name",
    "event_stage",
    "stage",
    "stage_code",
    "gender",
    "participant_code",
    "participant_name",
    "participant_type",
    "participant_country_code",
    "participant_country",
    "iso3",
    "continent",
    "venue_raw",
    "venue_canonical",
    "latitude",
    "longitude",
    "city",
    "region",
    "rank",
    "rank_num",
    "result",
    "result_type",
    "result_WLT",
    "result_IRM",
    "result_diff",
    "qualification_mark",
    "start_order",
    "start_order_num",
    "bib",
    "is_matched_participant",
    "source_file",
]


def _clean_code_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.str.replace(r"\.0$", "", regex=True).replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def unify_results(
    raw_dir: Path,
    noc_geo: pd.DataFrame,
    venue_aliases: pd.DataFrame,
    venues_coords: pd.DataFrame,
    known_participant_codes: set[str],
) -> pd.DataFrame:
    """Stack all sport CSVs in data/raw/results into one enriched DataFrame."""
    result_files = sorted((raw_dir / "results").glob("*.csv"))
    if not result_files:
        raise FileNotFoundError(f"No result CSVs found in {raw_dir / 'results'}")

    frames: list[pd.DataFrame] = []
    for path in result_files:
        df = pd.read_csv(path, low_memory=False)
        df["source_file"] = path.name
        frames.append(df)

    results = pd.concat(frames, ignore_index=True)

    # Standardize text identifiers & timestamps
    results["participant_code"] = _clean_code_series(results["participant_code"])
    results["participant_country_code"] = results["participant_country_code"].astype("string").str.strip()
    results["date"] = pd.to_datetime(results["date"], utc=True, errors="coerce")

    for col in ("rank", "start_order", "result", "result_type", "result_WLT", "result_IRM", "result_diff", "qualification_mark", "bib"):
        if col not in results.columns:
            results[col] = pd.NA

    results["rank_num"] = pd.to_numeric(results["rank"], errors="coerce")
    results["start_order_num"] = pd.to_numeric(results["start_order"], errors="coerce")

    # Convert mixed object columns (e.g. float scores + time strings like "3:10.61") to string
    for col in ("rank", "start_order", "bib"):
        results[col] = _clean_code_series(results[col])
    for col in results.select_dtypes(include=["object"]).columns:
        results[col] = results[col].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    # Standardize venue names & attach coordinates
    results = results.rename(columns={"venue": "venue_raw"})
    results["venue_raw"] = results["venue_raw"].astype("string").str.strip()
    alias_map = dict(zip(venue_aliases["raw_venue"], venue_aliases["canonical_venue"]))
    results["venue_canonical"] = results["venue_raw"].map(lambda v: alias_map.get(v, v) if pd.notna(v) else pd.NA)
    results = results.merge(
        venues_coords[["venue", "latitude", "longitude", "city", "region"]],
        left_on="venue_canonical",
        right_on="venue",
        how="left",
    ).drop(columns=["venue"])

    # Attach ISO-3 and continent
    results = results.merge(
        noc_geo[["noc_code", "iso3", "continent"]],
        left_on="participant_country_code",
        right_on="noc_code",
        how="left",
    ).drop(columns=["noc_code"])

    results["is_matched_participant"] = results["participant_code"].isin(known_participant_codes)

    ordered_cols = [c for c in CORE_COLUMNS if c in results.columns]
    extra_cols = [c for c in results.columns if c not in ordered_cols]
    results = results[ordered_cols + extra_cols]

    return results
