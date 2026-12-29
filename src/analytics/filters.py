"""Shared data loader and global filter engine for all Paris 2024 dashboard tabs."""

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DATA_DIR, PROCESSED_PARQUET_DIR

ALL_MEDAL_TYPES: tuple[str, str, str] = ("Gold Medal", "Silver Medal", "Bronze Medal")
ALL_GENDERS: tuple[str, str, str] = ("Women", "Men", "Mixed / Open")
ALL_EVENT_FORMATS: tuple[str, str, str] = ("Individual", "Team", "Pairs / Doubles")
ALL_AGE_GROUPS: tuple[str, str, str, str, str] = ("<20", "20-24", "25-29", "30-34", "35+")
AGE_BINS: list[int] = [0, 20, 25, 30, 35, 120]

EVENT_TYPE_TO_FORMAT: dict[str, str] = {
    "ATH": "Individual",
    "HATH": "Individual",
    "TEAM": "Team",
    "HTEAM": "Team",
    "COUP": "Pairs / Doubles",
    "HCOUP": "Pairs / Doubles",
}

MEDAL_COLORS: dict[str, str] = {
    "Gold Medal": "#D97706",
    "Silver Medal": "#64748B",
    "Bronze Medal": "#9A3412",
}

CONTINENT_COLORS: dict[str, str] = {
    "Europe": "#0F766E",
    "Asia": "#B91C1C",
    "North America": "#334155",
    "Oceania": "#D97706",
    "Africa": "#0284C7",
    "South America": "#9A3412",
    "Neutral / Special": "#94A3B8",
}

PARIS_PALETTE: dict[str, Any] = {
    "navy": "#0F172A",
    "royal_blue": "#0F766E",
    "teal": "#0F766E",
    "gold": "#D97706",
    "gold_soft": "#FEF3C7",
    "silver": "#64748B",
    "bronze": "#9A3412",
    "crimson": "#B91C1C",
    "coral": "#B91C1C",
    "amber": "#B45309",
    "slate": "#475569",
    "muted": "#64748B",
    "canvas": "#F4F6F9",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "line_cycle": [
        "#0F766E",
        "#334155",
        "#D97706",
        "#0284C7",
        "#B91C1C",
        "#64748B",
        "#9A3412",
        "#94A3B8",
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
    "num_sports",
    "total_coaches",
    "total_teams",
    "migrant_birth_count",
    "migrant_birth_pct",
    "athletes_per_medal",
]


@lru_cache(maxsize=1)
def load_datasets() -> dict[str, pd.DataFrame]:
    """Load and cache all processed Paris 2024 Parquet tables with derived slicer fields."""
    pq = PROCESSED_PARQUET_DIR
    sec = pq / "secondary"
    athletes = pd.read_parquet(pq / "athletes.parquet")
    countries = pd.read_parquet(pq / "countries.parquet")
    medals = pd.read_parquet(pq / "medals.parquet")
    schedules = pd.read_parquet(pq / "schedules.parquet")
    results = pd.read_parquet(pq / "results.parquet")
    events = pd.read_parquet(sec / "events.parquet")
    teams = pd.read_parquet(sec / "teams.parquet")
    coaches = pd.read_parquet(sec / "coaches.parquet")
    technical_officials = pd.read_parquet(sec / "technical_officials.parquet")
    torch_route = pd.read_parquet(sec / "torch_route.parquet")
    venues_coords = pd.read_csv(EXTERNAL_DATA_DIR / "venues_coords.csv")

    # Precompute Age Group on athletes
    athletes["age_group"] = pd.cut(
        athletes["age"], bins=AGE_BINS, labels=ALL_AGE_GROUPS, right=False
    ).astype("string")
    ath_age_map = dict(zip(athletes["code"].astype(str), athletes["age"]))

    # Precompute Event Format & mean roster age on teams
    teams["event_format"] = np.where(
        teams["num_athletes"].fillna(0) == 2, "Pairs / Doubles", "Team"
    )
    team_format_map = dict(zip(teams["code"].astype(str), teams["event_format"]))
    team_mean_age_map: dict[str, float] = {}
    ath_team_formats: dict[str, set[str]] = {}
    for row in teams.itertuples(index=False):
        fmt = str(row.event_format)
        if pd.notna(row.athletes_codes):
            ages: list[float] = []
            for raw_c in str(row.athletes_codes).split(" | "):
                c = raw_c.strip()
                if not c:
                    continue
                ath_team_formats.setdefault(c, set()).add(fmt)
                a = ath_age_map.get(c)
                if a is not None and pd.notna(a):
                    ages.append(float(a))
            if ages:
                team_mean_age_map[str(row.code)] = sum(ages) / len(ages)

    # Precompute Event Format on medals, schedules, and results
    medals["event_format"] = medals["event_type"].map(EVENT_TYPE_TO_FORMAT).astype("string")
    schedules["event_format"] = schedules["event_type"].map(EVENT_TYPE_TO_FORMAT).astype("string")

    # Precompute Medal winner age & Age Group (exact for individual, roster mean for team/pairs)
    medals["winner_age"] = medals["code"].astype(str).map(
        lambda c: ath_age_map.get(c, team_mean_age_map.get(c, np.nan))
    )
    medals["age_group"] = pd.cut(
        medals["winner_age"], bins=AGE_BINS, labels=ALL_AGE_GROUPS, right=False
    ).astype("string")

    # Precompute Event Format & Age Group on results
    res_is_person = results["participant_type"] == "Person"
    res_codes = results["participant_code"].astype(str)
    results["event_format"] = np.where(
        res_is_person,
        "Individual",
        res_codes.map(lambda c: team_format_map.get(c, "Team")),
    )
    results["participant_age"] = res_codes.map(
        lambda c: ath_age_map.get(c, team_mean_age_map.get(c, np.nan))
    )
    results["age_group"] = pd.cut(
        results["participant_age"], bins=AGE_BINS, labels=ALL_AGE_GROUPS, right=False
    ).astype("string")

    # Precompute multi-format pipe string on athletes (e.g., "Individual | Team")
    person_result_codes = set(res_codes[res_is_person].unique())
    indiv_medal_codes = set(
        medals.loc[medals["event_format"] == "Individual", "code"].astype(str).unique()
    )
    ath_formats_col: list[str] = []
    for code, is_team in zip(athletes["code"].astype(str), athletes["is_team_athlete"]):
        fmts = set(ath_team_formats.get(code, set()))
        if (not is_team) or (code in person_result_codes) or (code in indiv_medal_codes) or (not fmts):
            fmts.add("Individual")
        ath_formats_col.append(" | ".join(f for f in ALL_EVENT_FORMATS if f in fmts))
    athletes["event_formats"] = pd.Series(ath_formats_col, index=athletes.index, dtype="string")

    # Precompute expanded athlete-level medal rows (for exact Top Multi-Medal Stars under ANY slicer)
    team_members_map: dict[str, list[str]] = {}
    for row in teams.itertuples(index=False):
        if pd.notna(row.athletes_codes):
            team_members_map[str(row.code)] = [
                c.strip() for c in str(row.athletes_codes).split(" | ") if c.strip()
            ]
    ath_meta_map = athletes.set_index(athletes["code"].astype(str))[
        ["name", "primary_discipline", "age_group", "country_code"]
    ].to_dict("index")
    expanded_rows: list[dict[str, Any]] = []
    for row in medals.itertuples(index=False):
        m_code = str(row.code)
        members = [m_code] if row.event_format == "Individual" else team_members_map.get(m_code, [])
        for a_code in members:
            meta = ath_meta_map.get(a_code)
            if not meta:
                continue
            expanded_rows.append(
                {
                    "athlete_code": a_code,
                    "name": meta["name"],
                    "country_code": str(row.country_code),
                    "continent": str(row.continent),
                    "discipline": str(row.discipline),
                    "primary_discipline": str(meta["primary_discipline"]),
                    "gender_label": str(row.gender_label),
                    "event_format": str(row.event_format),
                    "age_group": str(meta["age_group"]) if pd.notna(meta["age_group"]) else pd.NA,
                    "medal_type": str(row.medal_type),
                }
            )
    athlete_medals = pd.DataFrame(expanded_rows)

    return {
        "athletes": athletes,
        "countries": countries,
        "medals": medals,
        "athlete_medals": athlete_medals,
        "schedules": schedules,
        "results": results,
        "events": events,
        "teams": teams,
        "coaches": coaches,
        "technical_officials": technical_officials,
        "torch_route": torch_route,
        "venues_coords": venues_coords,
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
        "event_formats": list(ALL_EVENT_FORMATS),
        "age_groups": list(ALL_AGE_GROUPS),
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
    coaches_f: pd.DataFrame | None = None,
    teams_f: pd.DataFrame | None = None,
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
        is_mig = athletes_f["is_migrant_birth"].fillna(False).astype(bool)
        mig_known = athletes_f["is_migrant_birth"].notna()
        ath_work = athletes_f.assign(
            _is_fem=(athletes_f["gender"] == "Female").astype("int8"),
            _is_male=(athletes_f["gender"] == "Male").astype("int8"),
            _is_mig=is_mig.astype("int8"),
            _mig_known=mig_known.astype("int8"),
        )
        ath_agg = ath_work.groupby("country_code", as_index=False).agg(
            total_athletes=("code", "size"),
            female_athletes=("_is_fem", "sum"),
            male_athletes=("_is_male", "sum"),
            avg_age=("age", "mean"),
            median_age=("age", "median"),
            migrant_birth_count=("_is_mig", "sum"),
            _migrant_known_count=("_mig_known", "sum"),
        )
        # Vectorized unique sport count per NOC (avoids slow Python groupby lambdas)
        sp_df = athletes_f[["country_code", "disciplines"]].dropna(subset=["disciplines"])
        if not sp_df.empty:
            sp_exp = sp_df.assign(_d=sp_df["disciplines"].astype(str).str.split("|")).explode("_d")
            sp_exp["_d"] = sp_exp["_d"].str.strip()
            sp_exp = sp_exp[sp_exp["_d"] != ""]
            sp_counts = sp_exp.groupby("country_code", as_index=False)["_d"].nunique().rename(
                columns={"_d": "num_sports"}
            )
            ath_agg = ath_agg.merge(sp_counts, on="country_code", how="left")
        else:
            ath_agg["num_sports"] = 0
        ath_agg["num_sports"] = ath_agg["num_sports"].fillna(0).astype("int64")
        ath_agg["female_pct"] = (
            ath_agg["female_athletes"] / ath_agg["total_athletes"] * 100.0
        ).round(1)
        ath_agg["avg_age"] = ath_agg["avg_age"].round(2)
        ath_agg["median_age"] = ath_agg["median_age"].round(1)
        ath_agg["migrant_birth_pct"] = np.where(
            ath_agg["_migrant_known_count"] > 0,
            (ath_agg["migrant_birth_count"] / ath_agg["_migrant_known_count"] * 100.0).round(1),
            np.nan,
        )
        ath_agg = ath_agg.drop(columns=["_migrant_known_count"])
        summary = summary.merge(ath_agg, on="country_code", how="left")
    else:
        summary["total_athletes"] = 0
        summary["female_athletes"] = 0
        summary["male_athletes"] = 0
        summary["female_pct"] = np.nan
        summary["avg_age"] = np.nan
        summary["median_age"] = np.nan
        summary["num_sports"] = 0
        summary["migrant_birth_count"] = 0
        summary["migrant_birth_pct"] = np.nan

    for col in (
        "total_athletes",
        "female_athletes",
        "male_athletes",
        "num_sports",
        "migrant_birth_count",
    ):
        summary[col] = summary[col].fillna(0).astype("int64")

    if coaches_f is not None and not coaches_f.empty:
        c_agg = coaches_f.groupby("country_code", as_index=False).agg(
            total_coaches=("code", "size")
        )
        summary = summary.merge(c_agg, on="country_code", how="left")
    else:
        summary["total_coaches"] = 0

    if teams_f is not None and not teams_f.empty:
        t_agg = teams_f.groupby("country_code", as_index=False).agg(
            total_teams=("code", "size")
        )
        summary = summary.merge(t_agg, on="country_code", how="left")
    else:
        summary["total_teams"] = 0

    for col in ("total_coaches", "total_teams"):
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
    summary["athletes_per_medal"] = np.where(
        summary["total_medals"] > 0,
        (summary["total_athletes"] / summary["total_medals"]).round(2),
        np.nan,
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
    event_formats: list[str] | None = None,
    age_groups: list[str] | None = None,
) -> dict[str, Any]:
    """Apply consistent global filters across all dashboard tables.

    Semantics:
    - None or empty list for countries/sports/continents/genders/event_formats/age_groups means "All".
    - medal_types=None means all 3 medal types; medal_types=[] means 0 medals.
    - Filtering medal_types restricts medals & medal counts without dropping
      non-medallists from athletes (preserving true Total Athletes denominators).
    """
    countries_meta = datasets["countries"]
    selected_countries = {str(c).strip() for c in (countries or []) if str(c).strip()}
    selected_continents = {str(c).strip() for c in (continents or []) if str(c).strip()}
    selected_sports = {str(s).strip() for s in (sports or []) if str(s).strip()}
    selected_genders = {str(g).strip() for g in (genders or []) if str(g).strip() in ALL_GENDERS}
    selected_formats = {
        str(f).strip() for f in (event_formats or []) if str(f).strip() in ALL_EVENT_FORMATS
    }
    selected_ages = {
        str(a).strip() for a in (age_groups or []) if str(a).strip() in ALL_AGE_GROUPS
    }
    active_medals = (
        list(ALL_MEDAL_TYPES)
        if medal_types is None
        else [m for m in medal_types if m in ALL_MEDAL_TYPES]
    )
    medal_filter_is_partial = set(active_medals) != set(ALL_MEDAL_TYPES)
    gender_filtered = bool(selected_genders) and (selected_genders != set(ALL_GENDERS))
    format_filtered = bool(selected_formats) and (selected_formats != set(ALL_EVENT_FORMATS))
    age_filtered = bool(selected_ages) and (selected_ages != set(ALL_AGE_GROUPS))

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
    if format_filtered:
        res = res[res["event_format"].isin(selected_formats)]
    if age_filtered:
        res = res[res["age_group"].isin(selected_ages)]
    res = res.copy()

    # Athletes
    ath = datasets["athletes"]
    if noc_set is not None:
        ath = ath[ath["country_code"].isin(noc_set)]
    if selected_sports:
        ath = ath[_matches_any_pipe_token(ath["disciplines"], selected_sports)]
    if format_filtered:
        ath = ath[_matches_any_pipe_token(ath["event_formats"], selected_formats)]
    if age_filtered:
        ath = ath[ath["age_group"].isin(selected_ages)]
    if gender_filtered:
        ath_genders: set[str] = set()
        if "Women" in selected_genders:
            ath_genders.add("Female")
        if "Men" in selected_genders:
            ath_genders.add("Male")
        if ath_genders:
            ath = ath[ath["gender"].isin(ath_genders)]
        else:
            mixed_codes = set(res["participant_code"].dropna().astype(str).unique())
            ev_mixed = ath["events"].fillna("").str.contains(
                r"\bMixed\b|\bOpen\b", case=False, regex=True
            )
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
    if format_filtered:
        med = med[med["event_format"].isin(selected_formats)]
    if age_filtered:
        med = med[med["age_group"].isin(selected_ages)]
    med = med[med["medal_type"].isin(active_medals)].copy()

    # Expanded athlete-level medals (for Top Multi-Medal Stars accuracy under all slicers)
    am = datasets["athlete_medals"]
    if not am.empty:
        if noc_set is not None:
            am = am[am["country_code"].isin(noc_set)]
        if selected_sports:
            am = am[am["discipline"].isin(selected_sports)]
        if gender_labels is not None:
            am = am[am["gender_label"].isin(gender_labels)]
        if format_filtered:
            am = am[am["event_format"].isin(selected_formats)]
        if age_filtered:
            am = am[am["age_group"].isin(selected_ages)]
        am = am[am["medal_type"].isin(active_medals)].copy()
    else:
        am = am.copy()

    # Teams
    teams = datasets["teams"]
    if noc_set is not None:
        teams = teams[teams["country_code"].isin(noc_set)]
    if selected_sports:
        teams = teams[teams["discipline"].isin(selected_sports)]
    if format_filtered:
        teams = teams[teams["event_format"].isin(selected_formats)]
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

    # Schedules (unfiltered keeps Opening/Closing Ceremonies; filtered scopes to active sports/genders/formats)
    sch = datasets["schedules"]
    if selected_sports:
        sch = sch[(~sch["is_ceremony"]) & sch["discipline"].isin(selected_sports)]
    elif geo_filtered or format_filtered or age_filtered:
        sch = sch[(~sch["is_ceremony"]) & sch["discipline"].isin(active_disciplines)]
    if gender_labels is not None:
        sch = sch[(~sch["is_ceremony"]) & sch["gender_label"].isin(gender_labels)]
    if format_filtered:
        sch = sch[(~sch["is_ceremony"]) & sch["event_format"].isin(selected_formats)]
    sch = sch.copy()

    # Events
    events = datasets["events"]
    if selected_sports:
        events = events[events["sport"].isin(selected_sports)]
    elif geo_filtered or age_filtered:
        events = events[events["sport"].isin(active_disciplines)]
    if format_filtered:
        valid_pairs = set(
            zip(sch["discipline"].astype(str), sch["event"].astype(str))
        ) | set(zip(med["discipline"].astype(str), med["event"].astype(str)))
        events = events[
            [
                (str(sp), str(ev)) in valid_pairs
                for sp, ev in zip(events["sport"], events["event"])
            ]
        ]
    if gender_filtered:
        ev_text = events["event"].fillna("")
        ev_mask = pd.Series(False, index=events.index)
        if "Women" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bWomen", case=False, regex=True)
        if "Men" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bMen(?:'s|\b)", case=False, regex=True)
        if "Mixed / Open" in selected_genders:
            ev_mask = ev_mask | ev_text.str.contains(r"\bMixed\b|\bOpen\b", case=False, regex=True)
            has_mw = ev_text.str.contains(r"\bWomen|\bMen(?:'s|\b)", case=False, regex=True)
            ev_mask = ev_mask | (~has_mw)
        events = events[ev_mask]
    events = events.copy()

    # Coaches
    coaches = datasets["coaches"]
    if noc_set is not None:
        coaches = coaches[coaches["country_code"].isin(noc_set)]
    if selected_sports:
        coaches = coaches[_matches_any_pipe_token(coaches["disciplines"], selected_sports)]
    if gender_filtered and "Mixed / Open" not in selected_genders:
        coach_genders: set[str] = set()
        if "Women" in selected_genders:
            coach_genders.add("Female")
        if "Men" in selected_genders:
            coach_genders.add("Male")
        if coach_genders:
            coaches = coaches[coaches["gender"].isin(coach_genders)]
    coaches = coaches.copy()

    # Technical officials
    tech_off = datasets["technical_officials"]
    if selected_sports:
        tech_off = tech_off[_matches_any_pipe_token(tech_off["disciplines"], selected_sports)]
    if gender_filtered and "Mixed / Open" not in selected_genders:
        to_genders: set[str] = set()
        if "Women" in selected_genders:
            to_genders.add("Female")
        if "Men" in selected_genders:
            to_genders.add("Male")
        if to_genders:
            tech_off = tech_off[tech_off["gender"].isin(to_genders)]
    tech_off = tech_off.copy()

    # Filtered countries summary
    countries_summary = _build_countries_summary(countries_meta, ath, med, coaches, teams)

    return {
        "athletes": ath,
        "countries_summary": countries_summary,
        "medals": med,
        "athlete_medals": am,
        "schedules": sch,
        "results": res,
        "events": events,
        "teams": teams,
        "coaches": coaches,
        "technical_officials": tech_off,
        "torch_route": datasets["torch_route"].copy(),
        "venues_coords": datasets["venues_coords"].copy(),
        "active_filters": {
            "countries": sorted(selected_countries),
            "continents": sorted(selected_continents),
            "sports": sorted(selected_sports),
            "event_formats": sorted(selected_formats),
            "age_groups": [a for a in ALL_AGE_GROUPS if a in selected_ages],
            "genders": sorted(selected_genders),
            "medal_types": active_medals,
            "is_geo_filtered": geo_filtered,
            "is_sport_filtered": bool(selected_sports),
            "is_format_filtered": format_filtered,
            "is_age_filtered": age_filtered,
            "is_gender_filtered": gender_filtered,
            "is_medal_filtered": medal_filter_is_partial,
            "is_unfiltered": (
                (not geo_filtered)
                and (not selected_sports)
                and (not format_filtered)
                and (not age_filtered)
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
    if active_filters.get("is_format_filtered") and active_filters.get("event_formats"):
        parts.append(", ".join(active_filters["event_formats"]))
    if active_filters.get("is_age_filtered") and active_filters.get("age_groups"):
        parts.append("Age " + ", ".join(active_filters["age_groups"]))
    if active_filters.get("is_gender_filtered") and active_filters.get("genders"):
        parts.append(", ".join(active_filters["genders"]))
    if active_filters.get("is_medal_filtered"):
        meds = [m.replace(" Medal", "") for m in active_filters["medal_types"]]
        parts.append(", ".join(meds) if meds else "No Medals")
    return " · ".join(parts) if parts else "All Paris 2024"


FilterKey = tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]


def make_filter_key(
    countries: list[str] | tuple[str, ...] | None = None,
    sports: list[str] | tuple[str, ...] | None = None,
    event_formats: list[str] | tuple[str, ...] | None = None,
    age_groups: list[str] | tuple[str, ...] | None = None,
    genders: list[str] | tuple[str, ...] | None = None,
    medal_types: list[str] | tuple[str, ...] | None = None,
) -> FilterKey:
    """Build a canonical hashable key for LRU-cached filtered dataset lookups."""
    med_raw = ALL_MEDAL_TYPES if medal_types is None else medal_types
    return (
        tuple(sorted({str(x).strip() for x in (countries or []) if str(x).strip()})),
        tuple(sorted({str(x).strip() for x in (sports or []) if str(x).strip()})),
        tuple(sorted({str(x).strip() for x in (event_formats or []) if str(x).strip()})),
        tuple(sorted({str(x).strip() for x in (age_groups or []) if str(x).strip()})),
        tuple(sorted({str(x).strip() for x in (genders or []) if str(x).strip()})),
        tuple(sorted({str(x).strip() for x in med_raw if str(x).strip() in ALL_MEDAL_TYPES})),
    )


DEFAULT_FILTER_KEY: FilterKey = make_filter_key(None, None, None, None, None, None)


@lru_cache(maxsize=64)
def get_filtered_datasets(
    countries_t: tuple[str, ...],
    sports_t: tuple[str, ...],
    formats_t: tuple[str, ...],
    ages_t: tuple[str, ...],
    genders_t: tuple[str, ...],
    medals_t: tuple[str, ...],
) -> dict[str, Any]:
    """Return LRU-cached filtered dataset bundle (~0.0 ms on repeat slicer states)."""
    return apply_global_filters(
        load_datasets(),
        countries=list(countries_t),
        sports=list(sports_t),
        event_formats=list(formats_t),
        age_groups=list(ages_t),
        genders=list(genders_t),
        medal_types=list(medals_t),
    )
