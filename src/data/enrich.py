"""Enrich datasets with geographic lookups, cross-table metrics, validation, and data dictionary."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.clean import (
    clean_athletes,
    clean_medallists,
    clean_medals,
    clean_schedules,
    clean_secondary_tables,
    parse_list_str,
    strip_object_columns,
)
from src.data.unify_results import unify_results


def _load_external_lookups(
    external_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    noc_geo = pd.read_csv(external_dir / "noc_geo.csv", keep_default_na=False)
    noc_geo["noc_code"] = noc_geo["noc_code"].astype("string").str.strip()
    noc_geo["iso3"] = noc_geo["iso3"].astype("string").str.strip().replace({"": pd.NA})
    noc_geo["continent"] = noc_geo["continent"].astype("string").str.strip()

    venues_coords = pd.read_csv(external_dir / "venues_coords.csv")
    venues_coords["venue"] = venues_coords["venue"].astype("string").str.strip()

    venue_aliases = pd.read_csv(external_dir / "venue_aliases.csv")
    venue_aliases["raw_venue"] = venue_aliases["raw_venue"].astype("string").str.strip()
    venue_aliases["canonical_venue"] = venue_aliases["canonical_venue"].astype("string").str.strip()

    return noc_geo, venues_coords, venue_aliases


def _enrich_athletes(
    athletes: pd.DataFrame,
    noc_geo: pd.DataFrame,
    medallists: pd.DataFrame,
    teams: pd.DataFrame,
    results: pd.DataFrame,
) -> pd.DataFrame:
    df = athletes.merge(
        noc_geo[["noc_code", "iso3", "continent"]],
        left_on="country_code",
        right_on="noc_code",
        how="left",
    ).drop(columns=["noc_code"])

    # Medal counts per athlete (from athlete-level medallists.csv)
    ml_counts = (
        medallists.assign(
            is_gold=(medallists["medal_type"] == "Gold Medal").astype(int),
            is_silver=(medallists["medal_type"] == "Silver Medal").astype(int),
            is_bronze=(medallists["medal_type"] == "Bronze Medal").astype(int),
        )
        .groupby("code_athlete", as_index=False)
        .agg(
            gold_count=("is_gold", "sum"),
            silver_count=("is_silver", "sum"),
            bronze_count=("is_bronze", "sum"),
            total_medals=("medal_type", "size"),
        )
    )
    df = df.merge(ml_counts, left_on="code", right_on="code_athlete", how="left").drop(
        columns=["code_athlete"]
    )
    for col in ("gold_count", "silver_count", "bronze_count", "total_medals"):
        df[col] = df[col].fillna(0).astype("int64")
    df["is_medallist"] = df["total_medals"] > 0

    # Team membership counts per athlete
    team_counts: dict[str, int] = {}
    for val in teams["athletes_codes"].dropna():
        for code in str(val).split(" | "):
            c = code.strip()
            if c:
                team_counts[c] = team_counts.get(c, 0) + 1
    df["team_count"] = df["code"].map(lambda c: team_counts.get(c, 0)).astype("int64")
    df["is_team_athlete"] = df["team_count"] > 0

    # Individual result appearances & best rank
    person_results = results[results["participant_type"] == "Person"]
    res_agg = person_results.groupby("participant_code", as_index=False).agg(
        num_result_entries=("participant_code", "size"),
        best_rank=("rank_num", "min"),
    )
    df = df.merge(
        res_agg, left_on="code", right_on="participant_code", how="left"
    ).drop(columns=["participant_code"])
    df["num_result_entries"] = df["num_result_entries"].fillna(0).astype("int64")
    return df


def _enrich_medals(
    medals: pd.DataFrame,
    medallists: pd.DataFrame,
    noc_geo: pd.DataFrame,
) -> pd.DataFrame:
    df = medals.merge(
        noc_geo[["noc_code", "iso3", "continent"]],
        left_on="country_code",
        right_on="noc_code",
        how="left",
    ).drop(columns=["noc_code"])

    ml_awarded = (
        medallists.groupby(
            ["country_code", "discipline", "event", "medal_type", "medal_winner_code"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "num_athletes_awarded"})
    )
    df = df.merge(
        ml_awarded,
        left_on=["country_code", "discipline", "event", "medal_type", "code"],
        right_on=["country_code", "discipline", "event", "medal_type", "medal_winner_code"],
        how="left",
    ).drop(columns=["medal_winner_code"])
    return df


def _enrich_countries(
    raw_dir: Path,
    noc_geo: pd.DataFrame,
    athletes: pd.DataFrame,
    medals: pd.DataFrame,
    coaches: pd.DataFrame,
    teams: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    nocs = strip_object_columns(pd.read_csv(raw_dir / "nocs.csv"))
    participating = set(athletes["country_code"].dropna().unique())
    countries = nocs[nocs["code"].isin(participating)].copy()
    countries = countries.rename(columns={"code": "country_code"})

    countries = countries.merge(
        noc_geo[["noc_code", "iso3", "continent"]],
        left_on="country_code",
        right_on="noc_code",
        how="left",
    ).drop(columns=["noc_code"])

    # Official event-level medals directly from medals.csv (corrects medals_total.csv INA gap)
    m_agg = (
        medals.assign(
            gold=(medals["medal_type"] == "Gold Medal").astype(int),
            silver=(medals["medal_type"] == "Silver Medal").astype(int),
            bronze=(medals["medal_type"] == "Bronze Medal").astype(int),
        )
        .groupby("country_code", as_index=False)
        .agg(
            gold=("gold", "sum"),
            silver=("silver", "sum"),
            bronze=("bronze", "sum"),
            total_medals=("medal_type", "size"),
        )
    )
    countries = countries.merge(m_agg, on="country_code", how="left")
    for col in ("gold", "silver", "bronze", "total_medals"):
        countries[col] = countries[col].fillna(0).astype("int64")

    # Audit comparison against raw medals_total.csv (do NOT overwrite official medals.csv counts)
    medals_total_raw = pd.read_csv(raw_dir / "medals_total.csv")
    mt_map = medals_total_raw.set_index("country_code")["Total"].to_dict()
    discrepancies: list[dict[str, Any]] = []
    for row in countries.itertuples(index=False):
        raw_tot = int(mt_map.get(row.country_code, 0))
        if row.total_medals != raw_tot:
            discrepancies.append(
                {
                    "country_code": str(row.country_code),
                    "medals_csv_total": int(row.total_medals),
                    "medals_total_csv_total": raw_tot,
                }
            )

    # Athlete delegation metrics
    sport_sets: dict[str, set[str]] = {}
    for cc, disc_str in zip(athletes["country_code"], athletes["disciplines"]):
        if pd.isna(cc) or pd.isna(disc_str):
            continue
        bucket = sport_sets.setdefault(str(cc), set())
        for d in str(disc_str).split(" | "):
            if d.strip():
                bucket.add(d.strip())

    ath_agg = athletes.groupby("country_code", as_index=False).agg(
        total_athletes=("code", "size"),
        female_athletes=("gender", lambda s: int((s == "Female").sum())),
        male_athletes=("gender", lambda s: int((s == "Male").sum())),
        avg_age=("age", "mean"),
        median_age=("age", "median"),
        migrant_birth_count=("is_migrant_birth", lambda s: int(s.fillna(False).sum())),
        known_birth_count=("is_migrant_birth", lambda s: int(s.notna().sum())),
    )
    ath_agg["female_pct"] = (
        ath_agg["female_athletes"] / ath_agg["total_athletes"] * 100.0
    ).round(1)
    ath_agg["avg_age"] = ath_agg["avg_age"].round(2)
    ath_agg["median_age"] = ath_agg["median_age"].round(1)
    ath_agg["migrant_birth_pct"] = np.where(
        ath_agg["known_birth_count"] > 0,
        (ath_agg["migrant_birth_count"] / ath_agg["known_birth_count"] * 100.0).round(1),
        np.nan,
    )
    ath_agg = ath_agg.drop(columns=["known_birth_count"])
    ath_agg["num_sports"] = ath_agg["country_code"].map(
        lambda c: len(sport_sets.get(str(c), set()))
    ).astype("int64")

    countries = countries.merge(ath_agg, on="country_code", how="left")

    # Coaches & teams counts
    coach_agg = coaches.groupby("country_code", as_index=False).size().rename(columns={"size": "total_coaches"})
    team_agg = teams.groupby("country_code", as_index=False).size().rename(columns={"size": "total_teams"})
    countries = countries.merge(coach_agg, on="country_code", how="left")
    countries = countries.merge(team_agg, on="country_code", how="left")
    countries["total_coaches"] = countries["total_coaches"].fillna(0).astype("int64")
    countries["total_teams"] = countries["total_teams"].fillna(0).astype("int64")

    countries["medals_per_athlete"] = (
        countries["total_medals"] / countries["total_athletes"]
    ).round(4)
    countries["athletes_per_medal"] = np.where(
        countries["total_medals"] > 0,
        (countries["total_athletes"] / countries["total_medals"]).round(2),
        np.nan,
    )

    # Sort & assign standard Olympic competition rank for medalling countries
    countries = countries.sort_values(
        by=["gold", "silver", "bronze", "total_athletes", "country_code"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)

    ranks: list[Any] = []
    prev_key = None
    prev_rank = 0
    for idx, row in enumerate(countries.itertuples(index=False), start=1):
        if row.total_medals == 0:
            ranks.append(pd.NA)
            continue
        key = (row.gold, row.silver, row.bronze)
        if key != prev_key:
            prev_rank = idx
            prev_key = key
        ranks.append(prev_rank)
    countries["medal_rank"] = pd.Series(ranks, dtype="Int64")

    ordered = [
        "medal_rank",
        "country_code",
        "iso3",
        "country",
        "country_long",
        "continent",
        "gold",
        "silver",
        "bronze",
        "total_medals",
        "total_athletes",
        "female_athletes",
        "male_athletes",
        "female_pct",
        "avg_age",
        "median_age",
        "num_sports",
        "total_coaches",
        "total_teams",
        "migrant_birth_count",
        "migrant_birth_pct",
        "medals_per_athlete",
        "athletes_per_medal",
        "tag",
        "note",
    ]
    countries = countries[[c for c in ordered if c in countries.columns]]
    return countries, discrepancies


def _enrich_schedules(
    raw_dir: Path,
    schedules: pd.DataFrame,
    venues_coords: pd.DataFrame,
    venue_aliases: pd.DataFrame,
) -> pd.DataFrame:
    venues_raw = strip_object_columns(pd.read_csv(raw_dir / "venues.csv"))
    venues_raw["sports"] = venues_raw["sports"].map(
        lambda v: " | ".join(parse_list_str(v)) if pd.notna(v) else pd.NA
    ).astype("string")
    venues_raw = venues_raw.rename(
        columns={"url": "venue_url", "sports": "venue_sports"}
    )[["venue", "venue_url", "venue_sports"]]

    df = schedules.rename(columns={"venue": "venue_raw"})
    alias_map = dict(zip(venue_aliases["raw_venue"], venue_aliases["canonical_venue"]))
    df["venue_canonical"] = df["venue_raw"].map(
        lambda v: alias_map.get(v, v) if pd.notna(v) else pd.NA
    ).astype("string")

    df = df.merge(venues_raw, left_on="venue_canonical", right_on="venue", how="left").drop(
        columns=["venue"]
    )
    df = df.merge(
        venues_coords[["venue", "latitude", "longitude", "city", "region"]],
        left_on="venue_canonical",
        right_on="venue",
        how="left",
    ).drop(columns=["venue"])
    return df


def build_all_tables(
    raw_dir: Path, external_dir: Path
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Build all 5 main tables, 5 secondary tables, and an audit summary."""
    noc_geo, venues_coords, venue_aliases = _load_external_lookups(external_dir)

    athletes_clean = clean_athletes(raw_dir)
    raw_medals_code_nulls = int(pd.read_csv(raw_dir / "medals.csv")["medal_code"].isna().sum())
    medals_clean = clean_medals(raw_dir)
    medallists_clean = clean_medallists(raw_dir)
    schedules_clean, schedule_dups_removed, schedule_dur_nulled = clean_schedules(raw_dir)
    secondary, historical_teams_removed = clean_secondary_tables(raw_dir)

    known_participant_codes = set(athletes_clean["code"].dropna().astype(str)) | set(
        secondary["teams"]["code"].dropna().astype(str)
    )
    results = unify_results(
        raw_dir, noc_geo, venue_aliases, venues_coords, known_participant_codes
    )

    # Enrich secondary teams & coaches with geographic lookups
    for tbl in ("teams", "coaches"):
        secondary[tbl] = secondary[tbl].merge(
            noc_geo[["noc_code", "iso3", "continent"]],
            left_on="country_code",
            right_on="noc_code",
            how="left",
        ).drop(columns=["noc_code"])

    athletes = _enrich_athletes(
        athletes_clean, noc_geo, medallists_clean, secondary["teams"], results
    )
    medals = _enrich_medals(medals_clean, medallists_clean, noc_geo)
    countries, medal_discrepancies = _enrich_countries(
        raw_dir, noc_geo, athletes, medals, secondary["coaches"], secondary["teams"]
    )
    schedules = _enrich_schedules(raw_dir, schedules_clean, venues_coords, venue_aliases)

    main_tables = {
        "athletes": athletes,
        "countries": countries,
        "medals": medals,
        "schedules": schedules,
        "results": results,
    }

    audit_summary: dict[str, Any] = {
        "schedule_dups_removed": schedule_dups_removed,
        "schedules_zero_or_cancelled_duration_nulled": schedule_dur_nulled,
        "historical_teams_removed": historical_teams_removed,
        "paris2024_teams_rows": len(secondary["teams"]),
        "medal_discrepancies": medal_discrepancies,
        "medals_code_backfilled": raw_medals_code_nulls,
        "medallists_rows": len(medallists_clean),
        "athletes_height_non_null": int(athletes["height_cm"].notna().sum()),
        "athletes_weight_non_null": int(athletes["weight_kg"].notna().sum()),
        "athletes_age_extreme_count": int(athletes["is_age_extreme"].sum()),
        "athletes_height_extreme_count": int(athletes["is_height_extreme"].fillna(False).sum()),
        "results_unmatched_participants": int((~results["is_matched_participant"]).sum()),
        "results_venues_backfilled": int(results["venue_backfilled"].sum()),
        "results_venues_still_null": int(results["venue_canonical"].isna().sum()),
        "venue_aliases_applied": len(venue_aliases),
        "noc_geo_count": len(noc_geo),
        "venues_coords_count": len(venues_coords),
    }
    return main_tables, secondary, audit_summary


def validate_outputs(
    main_tables: dict[str, pd.DataFrame],
    secondary_tables: dict[str, pd.DataFrame],
    audit_summary: dict[str, Any],
) -> None:
    """Run strict data quality assertions across all generated tables."""
    expected_rows = {
        "athletes": 11113,
        "countries": 206,
        "medals": 1044,
        "schedules": 3887,
        "results": 21316,
    }
    for name, expected in expected_rows.items():
        actual = len(main_tables[name])
        assert actual == expected, f"{name}: expected {expected} rows, got {actual}"

    ath = main_tables["athletes"]
    assert (ath["height_cm"].dropna() <= 0).sum() == 0, "Found non-positive height_cm"
    assert (ath["weight_kg"].dropna() <= 0).sum() == 0, "Found non-positive weight_kg"
    for col in ("name_short", "name_tv", "nationality_code", "nationality", "nationality_long"):
        nulls = int(ath[col].isna().sum())
        assert nulls == 0, f"athletes.{col}: expected 0 nulls after backfill, got {nulls}"

    for name in ("athletes", "countries", "medals", "results"):
        nulls = int(main_tables[name]["continent"].isna().sum())
        assert nulls == 0, f"{name}: found {nulls} rows with missing continent"

    countries = main_tables["countries"]
    medals = main_tables["medals"]
    assert int(medals["medal_code"].isna().sum()) == 0, "medals.medal_code still has nulls"
    assert int(medals["gender_label"].isna().sum()) == 0, "medals.gender_label has nulls"
    assert int(countries["total_medals"].sum()) == len(medals) == 1044, (
        f"Medal sum mismatch: countries={countries['total_medals'].sum()}, medals={len(medals)}"
    )
    assert int(medals["num_athletes_awarded"].isna().sum()) == 0, (
        "Unmatched medals when joining num_athletes_awarded"
    )
    assert int(medals["num_athletes_awarded"].sum()) == audit_summary["medallists_rows"], (
        f"Awarded athlete sum {medals['num_athletes_awarded'].sum()} != {audit_summary['medallists_rows']}"
    )

    sch = main_tables["schedules"]
    dur_non_null = sch["duration_minutes"].dropna()
    assert int((dur_non_null <= 0).sum()) == 0, "schedules still has duration_minutes <= 0"
    assert int(sch.loc[sch["is_cancelled"], "duration_minutes"].notna().sum()) == 0, (
        "Cancelled schedules should have null duration_minutes"
    )

    res = main_tables["results"]
    assert int(res["venue_backfilled"].sum()) == 667, (
        f"Expected 667 backfilled result venues, got {int(res['venue_backfilled'].sum())}"
    )
    still_null = res[res["venue_canonical"].isna()]
    assert len(still_null) == 36, f"Expected 36 null venue_canonical rows, got {len(still_null)}"
    assert set(still_null["discipline_name"].unique()) == {"Modern Pentathlon"}, (
        f"Unexpected disciplines with null venue_canonical: {still_null['discipline_name'].unique().tolist()}"
    )
    bad_irm = res["result_irm_clean"].isin(["DQ", "WD", "RT"]).sum()
    assert int(bad_irm) == 0, f"Found {int(bad_irm)} un-harmonized IRM codes"

    # Every row with non-null venue_canonical in schedules and results must have lat/lon coordinates
    for name in ("schedules", "results"):
        df = main_tables[name]
        with_venue = df[df["venue_canonical"].notna()]
        missing_coords = int((with_venue["latitude"].isna() | with_venue["longitude"].isna()).sum())
        if missing_coords > 0:
            bad = sorted(with_venue[with_venue["latitude"].isna()]["venue_canonical"].unique().tolist())
            raise AssertionError(f"{name}: {missing_coords} rows missing coords for venues {bad}")

    # Sanity-check migrant birth rate for major NOCs (detect accidental string mismatches)
    for code in ("USA", "CHN", "FRA", "GBR", "ALG"):
        row = countries[countries["country_code"] == code].iloc[0]
        pct = float(row["migrant_birth_pct"])
        assert pct < 50.0, f"Suspiciously high migrant_birth_pct for {code}: {pct}%"

    # Basic & integrity checks on secondary tables
    for name, df in secondary_tables.items():
        assert len(df) > 0, f"Secondary table {name} is empty"
    teams_df = secondary_tables["teams"]
    assert len(teams_df) == 1342, f"Expected 1,342 active Paris 2024 teams, got {len(teams_df)}"
    assert bool(teams_df["current"].all()), "Found historical (current=False) rows in teams"
    assert int(teams_df["continent"].isna().sum()) == 0, "teams has missing continent values"
    assert int(secondary_tables["coaches"]["continent"].isna().sum()) == 0, (
        "coaches has missing continent values"
    )


def _format_sample(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "—"
    val = str(non_null.iloc[0]).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    if len(val) > 60:
        val = val[:57] + "..."
    return val


def generate_data_dictionary(
    main_tables: dict[str, pd.DataFrame],
    secondary_tables: dict[str, pd.DataFrame],
    audit_summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Write a concise, auto-generated Markdown data dictionary."""
    lines: list[str] = [
        "# Paris 2024 Processed Data Dictionary",
        "",
        "Auto-generated by `scripts/prepare_data.py`. All 58 raw CSVs in `data/raw/` remain untouched.",
        "",
        "## Table Index",
        "",
        "| Tier | Table | Rows | Cols | Parquet | CSV (local inspection) |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for name, df in main_tables.items():
        lines.append(
            f"| Main | `{name}` | {len(df):,} | {len(df.columns)} | "
            f"`data/processed/parquet/{name}.parquet` | `data/processed/csv/{name}.csv` |"
        )
    for name, df in secondary_tables.items():
        lines.append(
            f"| Secondary | `{name}` | {len(df):,} | {len(df.columns)} | "
            f"`data/processed/parquet/secondary/{name}.parquet` | `data/processed/csv/secondary/{name}.csv` |"
        )

    lines.extend(
        [
            "",
            "**Intentionally skipped (1 raw file):** `schedules_preliminary.csv` "
            "(pre-Games estimated schedule with 292 duplicate rows, superseded by `schedules.csv`).",
            "",
            "## Key Data Quality Fixes Applied",
            "",
            f"- **Fake zeros converted to `NaN`:** `athletes.height_cm` has "
            f"{audit_summary['athletes_height_non_null']:,}/11,113 valid (>0) values; "
            f"`athletes.weight_kg` has {audit_summary['athletes_weight_non_null']:,}/11,113 valid (>0) values.",
            f"- **Schedule deduplication:** removed **{audit_summary['schedule_dups_removed']}** exact duplicate rows from `schedules.csv`.",
            f"- **Venue harmonization:** applied **{audit_summary['venue_aliases_applied']}** aliases and geocoded all **{audit_summary['venues_coords_count']}** official venues (incl. Teahupo'o, Tahiti).",
            f"- **Geographic enrichment:** mapped all **{audit_summary['noc_geo_count']}** participating NOCs to ISO-3 & Continent (`AIN`/`EOR` marked `Neutral / Special`).",
            "- **Unified results table:** stacked all 45 sport CSVs in `data/raw/results/` into `results` (21,316 rows); "
            f"{audit_summary['results_unmatched_participants']} rows belong to participants absent from `athletes.csv`/`teams.csv` (flagged via `is_matched_participant`).",
        ]
    )
    for disc in audit_summary["medal_discrepancies"]:
        lines.append(
            f"- **Official medal count audit (`{disc['country_code']}`):** `countries` uses event-level "
            f"`medals.csv` (**{disc['medals_csv_total']}** medals) vs. raw `medals_total.csv` "
            f"(**{disc['medals_total_csv_total']}** medals — missing Bronze medal)."
        )

    lines.extend(
        [
            "",
            "## Missing Values & Outlier Policy",
            "",
            "### Deterministic Fixes Applied",
            f"- **Athlete identity backfill:** filled 3 missing `name_short`/`name_tv` from `name` and 3 missing `nationality_*` from `country_*`.",
            f"- **Medal code backfill:** filled **{audit_summary['medals_code_backfilled']}** missing `medal_code` (`INA` Badminton Bronze → `3`).",
            f"- **Single-venue backfill in `results`:** recovered **{audit_summary['results_venues_backfilled']}** of 703 missing venues deterministically (8 single-venue disciplines + Athletics Decathlon/Heptathlon → `Stade de France`), flagged via `venue_backfilled`.",
            f"- **Schedule duration cleaning:** set **{audit_summary['schedules_zero_or_cancelled_duration_nulled']}** cancelled or zero-minute session durations to `NaN` (plus `is_cancelled` and `is_ceremony` flags).",
            f"- **Historical teams removed:** filtered **{audit_summary['historical_teams_removed']}** non-Paris-2024 record-holding rows (`current=False`, incl. USSR/GDR/FRG/EUN/RUS) from `teams`, leaving **{audit_summary['paris2024_teams_rows']:,}** active Paris 2024 teams (`0` missing continents) and exact `countries.total_teams` / `athletes.team_count`.",
            "- **IRM status harmonization:** mapped equivalent IOC codes into `result_irm_clean` (`DQ→DSQ`, `WD→WDR`, `RT→RET`).",
            "- **Readable gender labels:** added `gender_label` (`M→Men`, `W→Women`, `X→Mixed`, `O→Open`) in `medals`, `schedules`, and `results`.",
            "",
            "### Structural Missing Values Kept as `NaN` (No Global Imputation)",
            "- **`athletes.height_cm` (54.3% missing), `athletes.weight_kg` (97.2% missing), and optional bio text:** kept as `NaN` with explicit `has_height`, `has_weight`, `has_bio` flags so profile cards never display invented values and ML avoids train/test leakage. Impute inside an `sklearn` `Pipeline` in Step 3 (and do **not** use `weight_kg` as a raw ML feature).",
            f"- **`results.venue_canonical` ({audit_summary['results_venues_still_null']} rows still `NaN`):** Modern Pentathlon overall multi-venue summaries spanning Château de Versailles and North Paris Arena — kept `NaN` rather than guessed.",
            "",
            "### Outlier Policy (Flag, Do Not Delete)",
            f"- All **11,113** real Olympians are preserved (including extremes like `age` 12.0–69.7, `height_cm` 140–222, and the 3 `current=False` medallists).",
            f"- Sport-relative z-scores (`age_zscore_in_sport`, `height_zscore_in_sport`) and flags highlight genuine extremes: **{audit_summary['athletes_age_extreme_count']}** athletes with `|age_z| >= 2.5` (`is_age_extreme`) and **{audit_summary['athletes_height_extreme_count']}** athletes with `|height_z| >= 2.5` (`is_height_extreme`).",
        ]
    )

    for section_title, table_map in (
        ("Main Tables", main_tables),
        ("Secondary Tables", secondary_tables),
    ):
        lines.extend(["", f"## {section_title}"])
        for name, df in table_map.items():
            lines.extend(
                [
                    "",
                    f"### `{name}` ({len(df):,} rows × {len(df.columns)} cols)",
                    "",
                    "| Column | Dtype | Non-Null % | Sample |",
                    "| :--- | :--- | ---: | :--- |",
                ]
            )
            for col in df.columns:
                nn_pct = df[col].notna().mean() * 100.0
                sample = _format_sample(df[col])
                lines.append(f"| `{col}` | `{df[col].dtype}` | {nn_pct:.1f}% | {sample} |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
