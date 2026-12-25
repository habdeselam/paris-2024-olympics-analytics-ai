"""Shared data loader and global filter engine for all Paris 2024 dashboard tabs."""

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DATA_DIR, PROCESSED_PARQUET_DIR

ALL_MEDAL_TYPES: tuple[str, str, str] = ("Gold Medal", "Silver Medal", "Bronze Medal")
ALL_GENDERS: tuple[str, str, str] = ("Women", "Men", "Mixed / Open")

MEDAL_COLORS: dict[str, str] = {
    "Gold Medal": "#C59B27",
    "Silver Medal": "#94A3B8",
    "Bronze Medal": "#A15E2B",
}

CONTINENT_COLORS: dict[str, str] = {
    "Europe": "#0F5C6E",
    "Asia": "#B91C1C",
    "North America": "#1E293B",
    "Oceania": "#C59B27",
    "Africa": "#0369A1",
    "South America": "#A15E2B",
    "Neutral / Special": "#94A3B8",
}

PARIS_PALETTE: dict[str, Any] = {
    "navy": "#1E293B",
    "royal_blue": "#0F5C6E",
    "teal": "#0F5C6E",
    "gold": "#C59B27",
    "gold_soft": "#F3E8C6",
    "crimson": "#B91C1C",
    "coral": "#B91C1C",
    "amber": "#B45309",
    "slate": "#475569",
    "muted": "#64748B",
    "canvas": "#F4F6F9",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "line_cycle": [
        "#0F5C6E",
        "#B91C1C",
        "#1E293B",
        "#C59B27",
        "#0369A1",
        "#6D28D9",
        "#A15E2B",
        "#64748B",
    ],
}

COUNTRY_SUMMARY_COLUMNS: list[str] = [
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
    "medals_per_athlete",
]


@lru_cache(maxsize=1)
def load_datasets() -> dict[str, pd.DataFrame]:
    """Load and cache all processed Paris 2024 Parquet tables and venue coordinates."""
    pq = PROCESSED_PARQUET_DIR
    sec = pq / "secondary"
    return {
        "athletes": pd.read_parquet(pq / "athletes.parquet"),
        "countries": pd.read_parquet(pq / "countries.parquet"),
        "medals": pd.read_parquet(pq / "medals.parquet"),
        "schedules": pd.read_parquet(pq / "schedules.parquet"),
        "results": pd.read_parquet(pq / "results.parquet"),
        "events": pd.read_parquet(sec / "events.parquet"),
        "teams": pd.read_parquet(sec / "teams.parquet"),
        "coaches": pd.read_parquet(sec / "coaches.parquet"),
        "torch_route": pd.read_parquet(sec / "torch_route.parquet"),
        "venues_coords": pd.read_csv(EXTERNAL_DATA_DIR / "venues_coords.csv"),
    }


def extract_unique_pipe_values(series: pd.Series) -> set[str]:
    """Return all distinct non-empty tokens from a pipe-delimited (' | ') string column."""
    values: set[str] = set()
    for item in series.dropna():
        for token in str(item).split(" | "):
            cleaned = token.strip()
            if cleaned:
                values.add(cleaned)
    return values


def _matches_any_pipe_token(series: pd.Series, targets: set[str]) -> pd.Series:
    """Boolean mask True if any ' | '-separated token in each row belongs to targets."""
    mask = []
    for item in series:
        if pd.isna(item):
            mask.append(False)
            continue
        tokens = (t.strip() for t in str(item).split(" | "))
        mask.append(any(t in targets for t in tokens))
    return pd.Series(mask, index=series.index, dtype=bool)


def get_filter_options(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build sorted filter options for global dashboard controls."""
    countries_df = datasets["countries"].sort_values("country")
    country_choices = [
        (f"{row.country} ({row.country_code})", str(row.country_code))
        for row in countries_df.itertuples(index=False)
    ]
    continents = sorted(datasets["countries"]["continent"].dropna().unique().tolist())
    sports = sorted(datasets["events"]["sport"].dropna().unique().tolist())
    return {
        "countries": country_choices,
        "country_codes": [str(c) for c in countries_df["country_code"].tolist()],
        "continents": continents,
        "sports": sports,
        "genders": list(ALL_GENDERS),
        "medal_types": list(ALL_MEDAL_TYPES),
    }


def _assign_olympic_ranks(df: pd.DataFrame) -> pd.Series:
    ranks: list[Any] = []
    prev_key = None
    prev_rank = 0
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        if row.total_medals == 0:
            ranks.append(pd.NA)
            continue
        key = (int(row.gold), int(row.silver), int(row.bronze))
        if key != prev_key:
            prev_rank = idx
            prev_key = key
        ranks.append(prev_rank)
    return pd.Series(ranks, index=df.index, dtype="Int64")


def _build_countries_summary(
    countries_meta: pd.DataFrame,
    athletes_f: pd.DataFrame,
    medals_f: pd.DataFrame,
) -> pd.DataFrame:
    nocs = sorted(
        set(athletes_f["country_code"].dropna().astype(str).unique())
        | set(medals_f["country_code"].dropna().astype(str).unique())
    )
    if not nocs:
        return pd.DataFrame(columns=COUNTRY_SUMMARY_COLUMNS)

    meta_cols = ["country_code", "iso3", "country", "country_long", "continent"]
    summary = countries_meta[countries_meta["country_code"].isin(nocs)][meta_cols].copy()

    if not athletes_f.empty:
        ath_agg = athletes_f.groupby("country_code", as_index=False).agg(
            total_athletes=("code", "size"),
            female_athletes=("gender", lambda s: int((s == "Female").sum())),
            male_athletes=("gender", lambda s: int((s == "Male").sum())),
            avg_age=("age", "mean"),
            median_age=("age", "median"),
        )
        ath_agg["female_pct"] = (
            ath_agg["female_athletes"] / ath_agg["total_athletes"] * 100.0
        ).round(1)
        ath_agg["avg_age"] = ath_agg["avg_age"].round(2)
        ath_agg["median_age"] = ath_agg["median_age"].round(1)
        summary = summary.merge(ath_agg, on="country_code", how="left")
    else:
        summary["total_athletes"] = 0
        summary["female_athletes"] = 0
        summary["male_athletes"] = 0
        summary["female_pct"] = np.nan
        summary["avg_age"] = np.nan
        summary["median_age"] = np.nan

    for col in ("total_athletes", "female_athletes", "male_athletes"):
        summary[col] = summary[col].fillna(0).astype("int64")

    if not medals_f.empty:
        m_agg = (
            medals_f.assign(
                gold=(medals_f["medal_type"] == "Gold Medal").astype(int),
                silver=(medals_f["medal_type"] == "Silver Medal").astype(int),
                bronze=(medals_f["medal_type"] == "Bronze Medal").astype(int),
            )
            .groupby("country_code", as_index=False)
            .agg(
                gold=("gold", "sum"),
                silver=("silver", "sum"),
                bronze=("bronze", "sum"),
                total_medals=("medal_type", "size"),
            )
        )
        summary = summary.merge(m_agg, on="country_code", how="left")
    else:
        summary["gold"] = 0
        summary["silver"] = 0
        summary["bronze"] = 0
        summary["total_medals"] = 0

    for col in ("gold", "silver", "bronze", "total_medals"):
        summary[col] = summary[col].fillna(0).astype("int64")

    summary["medals_per_athlete"] = np.where(
        summary["total_athletes"] > 0,
        (summary["total_medals"] / summary["total_athletes"]).round(4),
        0.0,
    )

    summary = summary.sort_values(
        by=["gold", "silver", "bronze", "total_medals", "total_athletes", "country_code"],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)
    summary["medal_rank"] = _assign_olympic_ranks(summary)
    return summary[COUNTRY_SUMMARY_COLUMNS]


def apply_global_filters(
    datasets: dict[str, pd.DataFrame],
    countries: list[str] | None = None,
    sports: list[str] | None = None,
    medal_types: list[str] | None = None,
    continents: list[str] | None = None,
    genders: list[str] | None = None,
) -> dict[str, Any]:
    """Apply consistent global filters across all dashboard tables.

    Semantics:
    - None or empty list for countries/sports/continents/genders means "All".
    - medal_types=None means all 3 medal types; medal_types=[] means 0 medals.
    - Filtering medal_types restricts medals & medal counts without dropping
      non-medallists from athletes (preserving true Total Athletes denominators).
    """
    countries_meta = datasets["countries"]
    selected_countries = {str(c).strip() for c in (countries or []) if str(c).strip()}
    selected_continents = {str(c).strip() for c in (continents or []) if str(c).strip()}
    selected_sports = {str(s).strip() for s in (sports or []) if str(s).strip()}
    selected_genders = {str(g).strip() for g in (genders or []) if str(g).strip() in ALL_GENDERS}
    active_medals = (
        list(ALL_MEDAL_TYPES)
        if medal_types is None
        else [m for m in medal_types if m in ALL_MEDAL_TYPES]
    )
    medal_filter_is_partial = set(active_medals) != set(ALL_MEDAL_TYPES)
    gender_filtered = bool(selected_genders) and (selected_genders != set(ALL_GENDERS))

    # Map UI gender choices -> gender_label values on medals/schedules/results
    gender_labels: set[str] | None = None
    if gender_filtered:
        gender_labels = set()
        if "Women" in selected_genders:
            gender_labels.add("Women")
        if "Men" in selected_genders:
            gender_labels.add("Men")
        if "Mixed / Open" in selected_genders:
            gender_labels.update({"Mixed", "Open"})

    # Resolve NOC filter by intersecting continent and country selections when both are set
    geo_filtered = bool(selected_countries or selected_continents)
    noc_set: set[str] | None = None
    if selected_continents:
        cont_nocs = set(
            countries_meta.loc[
                countries_meta["continent"].isin(selected_continents), "country_code"
            ].astype(str)
        )
        noc_set = cont_nocs
    if selected_countries:
        noc_set = selected_countries if noc_set is None else (noc_set & selected_countries)

    # Results (filter first so Mixed/Open athlete matching stays accurate)
    res = datasets["results"]
    if noc_set is not None:
        res = res[res["participant_country_code"].isin(noc_set)]
    if selected_sports:
        res = res[res["discipline_name"].isin(selected_sports)]
    if gender_labels is not None:
        res = res[res["gender_label"].isin(gender_labels)]
    res = res.copy()

    # Athletes
    ath = datasets["athletes"]
    if noc_set is not None:
        ath = ath[ath["country_code"].isin(noc_set)]
    if selected_sports:
        ath = ath[_matches_any_pipe_token(ath["disciplines"], selected_sports)]
    if gender_filtered:
        ath_genders: set[str] = set()
        if "Women" in selected_genders:
            ath_genders.add("Female")
        if "Men" in selected_genders:
            ath_genders.add("Male")
        if ath_genders:
            ath = ath[ath["gender"].isin(ath_genders)]
        else:
            # Only "Mixed / Open" selected: keep athletes listed in mixed events or results
            mixed_codes = set(res["participant_code"].dropna().astype(str).unique())
            ev_mixed = ath["events"].fillna("").str.contains(r"\bMixed\b|\bOpen\b", case=False, regex=True)
            ath = ath[ath["code"].astype(str).isin(mixed_codes) | ev_mixed]
    ath = ath.copy()

    # Medals
    med = datasets["medals"]
    if noc_set is not None:
        med = med[med["country_code"].isin(noc_set)]
    if selected_sports:
        med = med[med["discipline"].isin(selected_sports)]
    if gender_labels is not None:
        med = med[med["gender_label"].isin(gender_labels)]
    med = med[med["medal_type"].isin(active_medals)].copy()

    # Teams
    teams = datasets["teams"]
    if noc_set is not None:
        teams = teams[teams["country_code"].isin(noc_set)]
    if selected_sports:
        teams = teams[teams["discipline"].isin(selected_sports)]
    if gender_filtered and "Mixed / Open" not in selected_genders:
        team_g: set[str] = set()
        if "Women" in selected_genders:
            team_g.add("W")
        if "Men" in selected_genders:
            team_g.add("M")
        teams = teams[teams["team_gender"].isin(team_g)]
    elif gender_filtered and selected_genders == {"Mixed / Open"}:
        teams = teams[teams["team_gender"].isin(["X", "O"])]
    teams = teams.copy()

    # Active disciplines for schedule/events scoping
    active_disciplines = extract_unique_pipe_values(ath["disciplines"])
    if selected_sports:
        active_disciplines = active_disciplines & selected_sports

    # Events
    events = datasets["events"]
    if selected_sports:
        events = events[events["sport"].isin(selected_sports)]
    elif geo_filtered:
        events = events[events["sport"].isin(active_disciplines)]
    if gender_filtered:
        ev_text = events["event"].fillna("")
        ev_mask = pd.Series(False, index=events.index)
        if "Women" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bWomen", case=False, regex=True)
        if "Men" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bMen(?:'s|\b)", case=False, regex=True)
        if "Mixed / Open" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bMixed\b|\bOpen\b", case=False, regex=True)
        # Include gender-neutral/open events (e.g., Equestrian Individual/Team) under Mixed / Open
        if "Mixed / Open" in selected_genders:
            has_mw = ev_text.str.contains(r"\bWomen|\bMen(?:'s|\b)", case=False, regex=True)
            ev_mask = ev_mask | (~has_mw)
        events = events[ev_mask]
    events = events.copy()

    # Schedules (unfiltered keeps Opening/Closing Ceremonies; filtered scopes to active sports/genders)
    sch = datasets["schedules"]
    if selected_sports:
        sch = sch[(~sch["is_ceremony"]) & sch["discipline"].isin(selected_sports)]
    elif geo_filtered:
        sch = sch[(~sch["is_ceremony"]) & sch["discipline"].isin(active_disciplines)]
    if gender_labels is not None:
        sch = sch[(~sch["is_ceremony"]) & sch["gender_label"].isin(gender_labels)]
    sch = sch.copy()

    # Filtered countries summary
    countries_summary = _build_countries_summary(countries_meta, ath, med)

    return {
        "athletes": ath,
        "countries_summary": countries_summary,
        "medals": med,
        "schedules": sch,
        "results": res,
        "events": events,
        "teams": teams,
        "coaches": (
            datasets["coaches"][datasets["coaches"]["country_code"].isin(noc_set)].copy()
            if noc_set is not None
            else datasets["coaches"].copy()
        ),
        "torch_route": datasets["torch_route"].copy(),
        "venues_coords": datasets["venues_coords"].copy(),
        "active_filters": {
            "countries": sorted(selected_countries),
            "continents": sorted(selected_continents),
            "sports": sorted(selected_sports),
            "genders": sorted(selected_genders),
            "medal_types": active_medals,
            "is_geo_filtered": geo_filtered,
            "is_sport_filtered": bool(selected_sports),
            "is_gender_filtered": gender_filtered,
            "is_medal_filtered": medal_filter_is_partial,
            "is_unfiltered": (
                (not geo_filtered)
                and (not selected_sports)
                and (not gender_filtered)
                and (not medal_filter_is_partial)
            ),
        },
        "active_disciplines": sorted(active_disciplines),
    }


def format_filter_badge(active_filters: dict[str, Any]) -> str:
    """Short human-readable summary of active filters for scope pill."""
    parts: list[str] = []
    if active_filters.get("continents"):
        conts = active_filters["continents"]
        parts.append(", ".join(conts[:2]) + (f" +{len(conts)-2}" if len(conts) > 2 else ""))
    if active_filters.get("countries"):
        ctry = active_filters["countries"]
        parts.append(", ".join(ctry[:3]) + (f" +{len(ctry)-3}" if len(ctry) > 3 else ""))
    if active_filters.get("sports"):
        sps = active_filters["sports"]
        parts.append(", ".join(sps[:2]) + (f" +{len(sps)-2}" if len(sps) > 2 else ""))
    if active_filters.get("is_gender_filtered") and active_filters.get("genders"):
        parts.append(", ".join(active_filters["genders"]))
    if active_filters.get("is_medal_filtered"):
        meds = [m.replace(" Medal", "") for m in active_filters["medal_types"]]
        parts.append(", ".join(meds) if meds else "No Medals")
    return " · ".join(parts) if parts else "All Paris 2024"
