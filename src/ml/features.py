"""Leakage-free pre-Games feature engineering shared by training and inference (v2)."""

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import PROCESSED_PARQUET_DIR

TARGET_COLUMN = "is_medallist"
HOST_COUNTRY_CODE = "FRA"

_NOC_TAG_RE = re.compile(r"\(([A-Z]{3})\)")

BIO_RICHNESS_FIELDS: tuple[str, ...] = (
    "education",
    "occupation",
    "family",
    "sporting_relatives",
    "other_sports",
    "hero",
    "ritual",
    "hobbies",
)

# Explicitly excluded post-Games outcomes, archive flags, and ultra-sparse columns
EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "gold_count",
    "silver_count",
    "bronze_count",
    "total_medals",
    "is_medallist",
    "best_rank",
    "num_result_entries",
    "current",
    "weight_kg",
    "has_weight",
    "age_zscore_in_sport",
    "height_zscore_in_sport",
    "is_age_extreme",
    "is_height_extreme",
    "countries.gold",
    "countries.silver",
    "countries.bronze",
    "countries.total_medals",
    "countries.medal_rank",
    "countries.medals_per_athlete",
    "countries.athletes_per_medal",
)

RAW_FEATURE_COLUMNS: list[str] = [
    "age",
    "height_cm",
    "has_height",
    "gender",
    "country_code",
    "continent",
    "primary_discipline",
    "num_disciplines",
    "num_events",
    "min_event_field_size",
    "mean_event_field_size",
    "entry_podium_exposure",
    "is_team_athlete",
    "team_count",
    "max_team_roster_size",
    "team_roster_avg_age",
    "num_languages",
    "has_coach",
    "coach_nationality_match",
    "has_bio",
    "bio_richness_score",
    "has_sporting_relatives",
    "has_other_sports",
    "occupation_category",
    "is_migrant_birth",
    "is_migrant_residence",
    "is_host_country",
    "noc_delegation_size",
    "noc_num_sports",
    "noc_total_teams",
    "noc_total_coaches",
    "noc_coach_per_athlete",
    "noc_female_pct",
    "noc_tech_officials_count",
    "noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_coaches",
    "noc_sport_has_official",
    "noc_sport_field_share",
    "sport_num_events",
    "sport_num_athletes",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
    "sport_comp_days",
    "sport_num_sessions",
    "sport_avg_session_min",
    "sport_num_venues",
    "is_judged_sport",
]

ENGINEERED_NUMERIC_COLUMNS: list[str] = [
    "age",
    "age_zscore_in_sport",
    "age_minus_sport_median",
    "age_vs_team_mean",
    "height_cm_imputed",
    "height_zscore_in_sport",
    "has_height",
    "num_disciplines",
    "num_events",
    "events_ratio_to_sport",
    "events_x_team",
    "min_event_field_size",
    "mean_event_field_size",
    "entry_podium_exposure",
    "log_entry_podium_exposure",
    "is_team_athlete",
    "team_count",
    "max_team_roster_size",
    "team_roster_avg_age_filled",
    "num_languages",
    "has_coach",
    "has_bio",
    "bio_richness_score",
    "has_sporting_relatives",
    "has_other_sports",
    "is_host_country",
    "noc_delegation_size",
    "log_noc_delegation_size",
    "noc_num_sports",
    "noc_total_teams",
    "noc_total_coaches",
    "noc_coach_per_athlete",
    "noc_female_pct",
    "noc_tech_officials_count",
    "noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_coaches",
    "noc_sport_has_official",
    "noc_sport_field_share",
    "sport_num_events",
    "sport_num_athletes",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
    "sport_comp_days",
    "sport_num_sessions",
    "sport_avg_session_min",
    "sport_num_venues",
    "is_judged_sport",
]

LOW_CARD_CAT_COLUMNS: list[str] = [
    "gender",
    "continent",
    "is_migrant_birth",
    "is_migrant_residence",
    "coach_nationality_match",
    "occupation_category",
]

HIGH_CARD_CAT_COLUMNS: list[str] = [
    "country_code",
    "primary_discipline",
]

OCCUPATION_CATEGORIES: tuple[str, ...] = (
    "Full-Time Athlete",
    "Student-Athlete",
    "Military-Police",
    "Coach-Staff",
    "Other",
)

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "age": "Athlete Age (yrs)",
    "age_zscore_in_sport": "Age Z-Score vs Sport",
    "age_minus_sport_median": "Age vs Sport Median (yrs)",
    "age_vs_team_mean": "Age vs Team Avg (yrs)",
    "height_cm_imputed": "Height (cm, sport-imputed)",
    "height_zscore_in_sport": "Height Z-Score vs Sport",
    "has_height": "Height Reported Flag",
    "num_disciplines": "Disciplines Entered",
    "num_events": "Events Entered",
    "events_ratio_to_sport": "Events / Sport Events",
    "events_x_team": "Events × (1 + Teams)",
    "min_event_field_size": "Smallest Event Field Size",
    "mean_event_field_size": "Avg Event Field Size",
    "entry_podium_exposure": "Entry Podium Exposure",
    "log_entry_podium_exposure": "Log Podium Exposure",
    "is_team_athlete": "Team Athlete Flag",
    "team_count": "Team Entries Count",
    "max_team_roster_size": "Max Team Roster Size",
    "team_roster_avg_age_filled": "Team Roster Avg Age",
    "num_languages": "Languages Spoken",
    "has_coach": "Coach Listed Flag",
    "has_bio": "Bio Available Flag",
    "bio_richness_score": "Profile Bio Richness (0–8)",
    "has_sporting_relatives": "Sporting Family Flag",
    "has_other_sports": "Multi-Sport Background",
    "is_host_country": "Host Nation (FRA)",
    "noc_delegation_size": "NOC Delegation Size",
    "log_noc_delegation_size": "Log NOC Delegation Size",
    "noc_num_sports": "NOC Sports Breadth",
    "noc_total_teams": "NOC Total Teams",
    "noc_total_coaches": "NOC Total Coaches",
    "noc_coach_per_athlete": "NOC Coaches / Athlete",
    "noc_female_pct": "NOC Female Share (%)",
    "noc_tech_officials_count": "NOC Technical Officials",
    "noc_sport_athletes": "NOC Athletes in Sport",
    "noc_sport_teams": "NOC Teams in Sport",
    "noc_sport_coaches": "NOC Coaches in Sport",
    "noc_sport_has_official": "NOC Official in Sport",
    "noc_sport_field_share": "NOC Share of Sport Field",
    "sport_num_events": "Events in Sport",
    "sport_num_athletes": "Athletes in Sport",
    "sport_athletes_per_event": "Athletes per Event",
    "sport_team_athlete_share": "Sport Team-Athlete Share",
    "sport_comp_days": "Sport Competition Days",
    "sport_num_sessions": "Sport Total Sessions",
    "sport_avg_session_min": "Avg Session Duration (min)",
    "sport_num_venues": "Sport Venue Count",
    "is_judged_sport": "Judged / Subjective Sport",
    "country_code": "Country (NOC) Base Rate",
    "primary_discipline": "Sport Base Rate",
}


def humanize_feature_name(col: str) -> str:
    """Convert sanitized sklearn column names into readable UI/chart labels."""
    if col in HUMAN_FEATURE_LABELS:
        return HUMAN_FEATURE_LABELS[col]
    for prefix, label in (
        ("gender_", "Gender"),
        ("continent_", "Continent"),
        ("is_migrant_birth_", "Foreign-Born"),
        ("is_migrant_residence_", "Foreign-Resident"),
        ("coach_nationality_match_", "Coach Origin"),
        ("occupation_category_", "Occupation"),
    ):
        if col.startswith(prefix):
            val = col[len(prefix) :].replace("_", " ").strip()
            return f"{label}: {val}"
    return col.replace("_", " ").title()


def _bool_to_tri_state(series: pd.Series) -> pd.Series:
    out = []
    for val in series:
        if val is None or pd.isna(val):
            out.append("Unknown")
        elif isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "1", "y"):
                out.append("Yes")
            elif low in ("false", "no", "0", "n"):
                out.append("No")
            else:
                out.append("Unknown")
        else:
            out.append("Yes" if bool(val) else "No")
    return pd.Series(out, index=series.index, dtype="object")


def _single_tri_state(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "Unknown"
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1", "y"):
            return "Yes"
        if low in ("false", "no", "0", "n"):
            return "No"
        return "Unknown"
    return "Yes" if bool(val) else "No"


def _to_float_flag(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool).astype("float64")


def _sanitize_col(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")
    return cleaned or "feature"


def parse_coach_nationality_match(coach_text: Any, country_code: str) -> str:
    """Classify coach provenance strictly from pre-Games OIS coach text."""
    if coach_text is None or pd.isna(coach_text):
        return "None"
    txt = str(coach_text).strip()
    if not txt or txt.lower() in ("nan", "<na>", "none"):
        return "None"
    tags = _NOC_TAG_RE.findall(txt.upper())
    if not tags:
        return "Unknown"
    cc = str(country_code or "").strip().upper()
    return "Domestic" if cc in tags else "Foreign"


def categorize_occupation(occ_text: Any) -> str:
    """Bucket free-text occupation into clean low-cardinality pre-Games categories."""
    if occ_text is None or pd.isna(occ_text):
        return "Other"
    low = str(occ_text).strip().lower()
    if not low or low in ("nan", "<na>", "none"):
        return "Other"
    if any(k in low for k in ("soldier", "armed forces", "military", "police", "army", "navy", "air force", "gendarme")):
        return "Military-Police"
    if "student" in low:
        return "Student-Athlete"
    if any(k in low for k in ("coach", "trainer", "instructor")):
        return "Coach-Staff"
    if low == "athlete" or (low.startswith("athlete") and "," not in low):
        return "Full-Time Athlete"
    return "Other"


def _split_pipe(val: Any) -> list[str]:
    if val is None or pd.isna(val):
        return []
    return [part.strip() for part in str(val).split("|") if part.strip()]


def load_ml_source_tables() -> dict[str, pd.DataFrame]:
    """Load strictly needed processed Parquet tables for ML feature generation."""
    pq = PROCESSED_PARQUET_DIR
    sec = pq / "secondary"
    return {
        "athletes": pd.read_parquet(pq / "athletes.parquet"),
        "countries": pd.read_parquet(pq / "countries.parquet"),
        "schedules": pd.read_parquet(pq / "schedules.parquet"),
        "teams": pd.read_parquet(sec / "teams.parquet"),
        "coaches": pd.read_parquet(sec / "coaches.parquet"),
        "events": pd.read_parquet(sec / "events.parquet"),
        "technical_officials": pd.read_parquet(sec / "technical_officials.parquet"),
    }


def _compute_athlete_event_stats(ath: pd.DataFrame) -> tuple[dict[str, dict[str, float]], dict[tuple[str, str], int]]:
    """Compute entry-list field sizes strictly from athletes' registered events."""
    ev_counts: dict[tuple[str, str], int] = {}
    sp_col = ath["primary_discipline"].fillna("Unknown").astype(str).tolist()
    ev_col = ath["events"].tolist()

    parsed_events: list[list[str]] = []
    for sp, raw_ev in zip(sp_col, ev_col):
        evs = _split_pipe(raw_ev)
        parsed_events.append(evs)
        for ev in evs:
            key = (sp, ev)
            ev_counts[key] = ev_counts.get(key, 0) + 1

    out: dict[str, dict[str, float]] = {}
    codes = ath["code"].astype(str).tolist()
    for code, sp, evs in zip(codes, sp_col, parsed_events):
        if not evs:
            out[code] = {
                "min_event_field_size": 30.0,
                "mean_event_field_size": 30.0,
                "entry_podium_exposure": 0.1,
            }
            continue
        sizes = [float(ev_counts.get((sp, ev), 1)) for ev in evs]
        exposure = sum(3.0 / max(sz, 3.0) for sz in sizes)
        out[code] = {
            "min_event_field_size": float(min(sizes)),
            "mean_event_field_size": float(np.mean(sizes)),
            "entry_podium_exposure": float(exposure),
        }
    return out, ev_counts


def _compute_athlete_team_stats(
    ath: pd.DataFrame, teams: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Aggregate pre-Games team roster size and average teammate age per athlete."""
    age_by_code = dict(
        zip(ath["code"].astype(str).tolist(), pd.to_numeric(ath["age"], errors="coerce").tolist())
    )
    roster_sizes: dict[str, list[float]] = {}
    roster_ages: dict[str, list[float]] = {}

    for row in teams.itertuples(index=False):
        member_codes = _split_pipe(getattr(row, "athletes_codes", None))
        if not member_codes:
            continue
        raw_n = getattr(row, "num_athletes", None)
        n_mem = float(raw_n) if raw_n is not None and pd.notna(raw_n) else float(len(member_codes))
        mem_ages = [age_by_code[c] for c in member_codes if c in age_by_code and pd.notna(age_by_code[c])]
        mean_age = float(np.mean(mem_ages)) if mem_ages else np.nan
        for c in member_codes:
            roster_sizes.setdefault(c, []).append(n_mem)
            if np.isfinite(mean_age):
                roster_ages.setdefault(c, []).append(mean_age)

    out: dict[str, dict[str, float]] = {}
    for code in ath["code"].astype(str).tolist():
        szs = roster_sizes.get(code)
        ags = roster_ages.get(code)
        out[code] = {
            "max_team_roster_size": float(max(szs)) if szs else 0.0,
            "team_roster_avg_age": float(np.mean(ags)) if ags else np.nan,
        }
    return out


def _compute_tech_official_stats(
    tech: pd.DataFrame,
) -> tuple[dict[str, float], set[tuple[str, str]], set[str]]:
    """Compute NOC official counts, (NOC, sport) presence, and judged disciplines."""
    noc_counts = tech.groupby("organisation_code").size().to_dict()
    noc_counts_f = {str(k): float(v) for k, v in noc_counts.items() if pd.notna(k)}

    noc_sport_has: set[tuple[str, str]] = set()
    judged_sports: set[str] = set()
    for row in tech.itertuples(index=False):
        org = str(getattr(row, "organisation_code", "") or "").strip().upper()
        fn = str(getattr(row, "function", "") or "")
        is_judge = "judge" in fn.lower()
        for sp in _split_pipe(getattr(row, "disciplines", None)):
            if org:
                noc_sport_has.add((org, sp))
            if is_judge:
                judged_sports.add(sp)
    return noc_counts_f, noc_sport_has, judged_sports


def _compute_coach_sport_counts(coaches: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Count listed coaches by (country_code, discipline) splitting multi-discipline entries."""
    counts: dict[tuple[str, str], float] = {}
    for row in coaches.itertuples(index=False):
        cc = str(getattr(row, "country_code", "") or "").strip().upper()
        if not cc:
            continue
        for sp in _split_pipe(getattr(row, "disciplines", None)):
            counts[(cc, sp)] = counts.get((cc, sp), 0.0) + 1.0
    return counts


def _compute_schedule_sport_stats(schedules: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute competition window, sessions, duration, and venues across all 45 disciplines."""
    sch = schedules.copy()
    valid = ~sch["is_cancelled"].fillna(False).astype(bool) & ~sch["is_ceremony"].fillna(False).astype(bool)
    sch = sch[valid].copy()
    agg = sch.groupby("discipline", as_index=False).agg(
        sport_comp_days=("day", "nunique"),
        sport_num_sessions=("start_date", "size"),
        sport_avg_session_min=("duration_minutes", "mean"),
        sport_num_venues=("venue_canonical", "nunique"),
    )
    out: dict[str, dict[str, float]] = {}
    global_min = float(sch["duration_minutes"].median()) if sch["duration_minutes"].notna().any() else 60.0
    for row in agg.itertuples(index=False):
        sp = str(row.discipline)
        out[sp] = {
            "sport_comp_days": float(row.sport_comp_days),
            "sport_num_sessions": float(row.sport_num_sessions),
            "sport_avg_session_min": float(row.sport_avg_session_min) if pd.notna(row.sport_avg_session_min) else global_min,
            "sport_num_venues": float(max(row.sport_num_venues, 1)),
        }
    return out


def build_pregames_reference_tables(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build strictly pre-Games NOC, Sport, and NOC×Sport lookups (zero medal fields)."""
    ath = tables["athletes"]
    cty = tables["countries"]
    teams = tables["teams"]
    events = tables["events"]
    coaches = tables["coaches"]
    schedules = tables["schedules"]
    tech = tables["technical_officials"]

    noc_tech_counts, noc_sport_has_off, judged_sports = _compute_tech_official_stats(tech)
    coach_sp_counts = _compute_coach_sport_counts(coaches)
    sch_sp_stats = _compute_schedule_sport_stats(schedules)
    _, ev_counts = _compute_athlete_event_stats(ath)

    noc_lookup: dict[str, dict[str, Any]] = {}
    for row in cty.itertuples(index=False):
        cc = str(row.country_code)
        deleg_size = float(row.total_athletes) if pd.notna(row.total_athletes) else 1.0
        total_coaches = float(row.total_coaches) if pd.notna(row.total_coaches) else 0.0
        noc_lookup[cc] = {
            "country": str(row.country) if pd.notna(row.country) else cc,
            "continent": str(row.continent) if pd.notna(row.continent) else "Unknown",
            "noc_delegation_size": deleg_size,
            "noc_num_sports": float(row.num_sports) if pd.notna(row.num_sports) else 1.0,
            "noc_total_teams": float(row.total_teams) if pd.notna(row.total_teams) else 0.0,
            "noc_total_coaches": total_coaches,
            "noc_coach_per_athlete": total_coaches / max(deleg_size, 1.0),
            "noc_female_pct": float(row.female_pct) if pd.notna(row.female_pct) else 50.0,
            "noc_tech_officials_count": float(noc_tech_counts.get(cc, 0.0)),
            "is_host_country": 1.0 if cc == HOST_COUNTRY_CODE else 0.0,
        }

    # Sport-level median event field size from registered entries
    sp_ev_sizes: dict[str, list[float]] = {}
    for (sp_name, _), cnt in ev_counts.items():
        sp_ev_sizes.setdefault(sp_name, []).append(float(cnt))

    # Sport-level median team roster size
    tm_sp_sizes = teams.groupby("discipline")["num_athletes"].median().to_dict()
    ev_counts_by_sport = events.groupby("sport").size().to_dict()

    sp_agg = ath.groupby("primary_discipline", as_index=False).agg(
        sport_num_athletes=("code", "size"),
        sport_team_athlete_share=("is_team_athlete", lambda s: float(s.fillna(False).mean())),
        sport_age_p15=("age", lambda s: float(s.dropna().quantile(0.15)) if s.notna().any() else 20.0),
        sport_age_p50=("age", lambda s: float(s.dropna().median()) if s.notna().any() else 26.0),
        sport_age_p85=("age", lambda s: float(s.dropna().quantile(0.85)) if s.notna().any() else 33.0),
    )
    sport_lookup: dict[str, dict[str, float]] = {}
    for row in sp_agg.itertuples(index=False):
        sp = str(row.primary_discipline)
        n_ath = float(row.sport_num_athletes)
        n_ev = float(ev_counts_by_sport.get(sp, 1))
        sch_info = sch_sp_stats.get(sp, {})
        med_ev_field = float(np.median(sp_ev_sizes.get(sp, [n_ath / max(n_ev, 1.0)])))
        sport_lookup[sp] = {
            "sport_num_events": n_ev,
            "sport_num_athletes": n_ath,
            "sport_athletes_per_event": n_ath / max(n_ev, 1.0),
            "sport_team_athlete_share": float(row.sport_team_athlete_share),
            "sport_comp_days": float(sch_info.get("sport_comp_days", 5.0)),
            "sport_num_sessions": float(sch_info.get("sport_num_sessions", 30.0)),
            "sport_avg_session_min": float(sch_info.get("sport_avg_session_min", 60.0)),
            "sport_num_venues": float(sch_info.get("sport_num_venues", 1.0)),
            "is_judged_sport": 1.0 if sp in judged_sports else 0.0,
            "sport_med_event_field_size": max(med_ev_field, 3.0),
            "sport_med_team_roster_size": float(tm_sp_sizes[sp]) if (sp in tm_sp_sizes and pd.notna(tm_sp_sizes[sp])) else 4.0,
            "sport_age_p15": float(row.sport_age_p15),
            "sport_age_p50": float(row.sport_age_p50),
            "sport_age_p85": float(row.sport_age_p85),
        }

    ns_ath = ath.groupby(["country_code", "primary_discipline"]).size().to_dict()
    ns_teams = teams.groupby(["country_code", "discipline"]).size().to_dict()
    noc_sport_lookup: dict[str, dict[str, float]] = {}
    for (cc_raw, sp_raw), cnt in ns_ath.items():
        cc, sp = str(cc_raw).strip().upper(), str(sp_raw)
        sp_total = sport_lookup.get(sp, {}).get("sport_num_athletes", 1.0)
        noc_sport_lookup[f"{cc}::{sp}"] = {
            "noc_sport_athletes": float(cnt),
            "noc_sport_teams": float(ns_teams.get((cc_raw, sp_raw), 0)),
            "noc_sport_coaches": float(coach_sp_counts.get((cc, sp), 0.0)),
            "noc_sport_has_official": 1.0 if (cc, sp) in noc_sport_has_off else 0.0,
            "noc_sport_field_share": float(cnt) / max(sp_total, 1.0),
        }

    noc_df = pd.DataFrame.from_dict(noc_lookup, orient="index")
    sp_df = pd.DataFrame.from_dict(sport_lookup, orient="index")

    defaults: dict[str, Any] = {
        "age": float(ath["age"].median()),
        "height_cm": float(ath["height_cm"].median()),
        "continent": "Unknown",
        "noc_delegation_size": float(noc_df["noc_delegation_size"].median()),
        "noc_num_sports": float(noc_df["noc_num_sports"].median()),
        "noc_total_teams": float(noc_df["noc_total_teams"].median()),
        "noc_total_coaches": float(noc_df["noc_total_coaches"].median()),
        "noc_coach_per_athlete": float(noc_df["noc_coach_per_athlete"].median()),
        "noc_female_pct": float(noc_df["noc_female_pct"].median()),
        "noc_tech_officials_count": 0.0,
        "is_host_country": 0.0,
        "sport_num_events": float(sp_df["sport_num_events"].median()),
        "sport_num_athletes": float(sp_df["sport_num_athletes"].median()),
        "sport_athletes_per_event": float(sp_df["sport_athletes_per_event"].median()),
        "sport_team_athlete_share": float(sp_df["sport_team_athlete_share"].median()),
        "sport_comp_days": float(sp_df["sport_comp_days"].median()),
        "sport_num_sessions": float(sp_df["sport_num_sessions"].median()),
        "sport_avg_session_min": float(sp_df["sport_avg_session_min"].median()),
        "sport_num_venues": 1.0,
        "is_judged_sport": 0.0,
        "sport_med_event_field_size": 32.0,
        "sport_med_team_roster_size": 4.0,
        "noc_sport_athletes": 1.0,
        "noc_sport_teams": 0.0,
        "noc_sport_coaches": 0.0,
        "noc_sport_has_official": 0.0,
        "noc_sport_field_share": 0.01,
        "min_event_field_size": 32.0,
        "mean_event_field_size": 32.0,
        "entry_podium_exposure": 0.1,
        "max_team_roster_size": 0.0,
        "team_roster_avg_age": float(ath["age"].median()),
        "bio_richness_score": 3.0,
        "has_sporting_relatives": 0.0,
        "has_other_sports": 0.0,
    }

    return {
        "noc_lookup": noc_lookup,
        "sport_lookup": sport_lookup,
        "noc_sport_lookup": noc_sport_lookup,
        "defaults": defaults,
        "valid_countries": sorted(noc_lookup.keys()),
        "valid_sports": sorted(sport_lookup.keys()),
        "valid_genders": sorted(ath["gender"].dropna().astype(str).unique().tolist()),
        "valid_continents": sorted(noc_df["continent"].dropna().astype(str).unique().tolist()),
        "country_labels": {
            cc: f"{info['country']} ({cc})" for cc, info in sorted(noc_lookup.items())
        },
        "coach_match_options": ["Domestic", "Foreign", "Unknown", "None"],
        "occupation_options": list(OCCUPATION_CATEGORIES),
    }


def build_modeling_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Build strictly pre-Games (X_raw, y, group_keys, reference_tables) from Parquet tables."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].copy()
    refs = build_pregames_reference_tables(src)

    ev_stats, _ = _compute_athlete_event_stats(ath)
    tm_stats = _compute_athlete_team_stats(ath, src["teams"])

    noc_lookup = refs["noc_lookup"]
    sport_lookup = refs["sport_lookup"]
    noc_sport_lookup = refs["noc_sport_lookup"]
    defaults = refs["defaults"]

    codes = ath["code"].astype(str).tolist()
    cc_list = ath["country_code"].astype(str).str.upper().tolist()
    sp_list = ath["primary_discipline"].astype(str).tolist()

    X = pd.DataFrame(index=ath.index)
    X["age"] = pd.to_numeric(ath["age"], errors="coerce")
    X["height_cm"] = pd.to_numeric(ath["height_cm"], errors="coerce")
    X["has_height"] = _to_float_flag(ath["has_height"])
    X["gender"] = ath["gender"].fillna("Unknown").astype(str).astype("object")
    X["country_code"] = ath["country_code"].fillna("Unknown").astype(str).astype("object")
    X["continent"] = [
        noc_lookup.get(cc, {}).get("continent", defaults["continent"]) for cc in cc_list
    ]
    X["primary_discipline"] = (
        ath["primary_discipline"].fillna("Unknown").astype(str).astype("object")
    )
    X["num_disciplines"] = pd.to_numeric(ath["num_disciplines"], errors="coerce").fillna(1.0)
    X["num_events"] = pd.to_numeric(ath["num_events"], errors="coerce").fillna(1.0)

    X["min_event_field_size"] = [ev_stats[c]["min_event_field_size"] for c in codes]
    X["mean_event_field_size"] = [ev_stats[c]["mean_event_field_size"] for c in codes]
    X["entry_podium_exposure"] = [ev_stats[c]["entry_podium_exposure"] for c in codes]

    X["is_team_athlete"] = _to_float_flag(ath["is_team_athlete"])
    X["team_count"] = pd.to_numeric(ath["team_count"], errors="coerce").fillna(0.0)
    X["max_team_roster_size"] = [tm_stats[c]["max_team_roster_size"] for c in codes]
    X["team_roster_avg_age"] = [tm_stats[c]["team_roster_avg_age"] for c in codes]

    X["num_languages"] = pd.to_numeric(ath["num_languages"], errors="coerce").fillna(0.0)
    X["has_coach"] = _to_float_flag(ath["coach"].notna())
    X["coach_nationality_match"] = [
        parse_coach_nationality_match(ct, cc) for ct, cc in zip(ath["coach"].tolist(), cc_list)
    ]
    X["has_bio"] = _to_float_flag(ath["has_bio"])
    bio_score = np.zeros(len(ath), dtype=np.float64)
    for bcol in BIO_RICHNESS_FIELDS:
        if bcol in ath.columns:
            bio_score += ath[bcol].notna().to_numpy(dtype=np.float64)
    X["bio_richness_score"] = bio_score
    X["has_sporting_relatives"] = _to_float_flag(ath["sporting_relatives"].notna())
    X["has_other_sports"] = _to_float_flag(ath["other_sports"].notna())
    X["occupation_category"] = [categorize_occupation(v) for v in ath["occupation"].tolist()]

    X["is_migrant_birth"] = _bool_to_tri_state(ath["is_migrant_birth"])
    X["is_migrant_residence"] = _bool_to_tri_state(ath["is_migrant_residence"])

    for col in (
        "is_host_country",
        "noc_delegation_size",
        "noc_num_sports",
        "noc_total_teams",
        "noc_total_coaches",
        "noc_coach_per_athlete",
        "noc_female_pct",
        "noc_tech_officials_count",
    ):
        X[col] = [float(noc_lookup.get(cc, {}).get(col, defaults[col])) for cc in cc_list]

    for col in (
        "noc_sport_athletes",
        "noc_sport_teams",
        "noc_sport_coaches",
        "noc_sport_has_official",
        "noc_sport_field_share",
    ):
        X[col] = [
            float(noc_sport_lookup.get(f"{cc}::{sp}", {}).get(col, defaults[col]))
            for cc, sp in zip(cc_list, sp_list)
        ]

    for col in (
        "sport_num_events",
        "sport_num_athletes",
        "sport_athletes_per_event",
        "sport_team_athlete_share",
        "sport_comp_days",
        "sport_num_sessions",
        "sport_avg_session_min",
        "sport_num_venues",
        "is_judged_sport",
    ):
        X[col] = [float(sport_lookup.get(sp, {}).get(col, defaults[col])) for sp in sp_list]

    X = X[RAW_FEATURE_COLUMNS].reset_index(drop=True)
    y = ath[TARGET_COLUMN].fillna(False).astype(bool).astype("int64").reset_index(drop=True)
    group_keys = (
        ath["country_code"].fillna("UNK").astype(str)
        + "::"
        + ath["primary_discipline"].fillna("UNK").astype(str)
        + "::"
        + ath["gender"].fillna("UNK").astype(str)
    ).reset_index(drop=True)

    return X, y, group_keys, refs


def build_inference_dataframe(
    user_inputs: dict[str, Any],
    reference_tables: dict[str, Any],
) -> pd.DataFrame:
    """Convert clean user/UI inputs into a 1-row DataFrame matching RAW_FEATURE_COLUMNS."""
    defaults = reference_tables["defaults"]
    cc = str(user_inputs.get("country_code", "FRA")).strip().upper()
    sp = str(user_inputs.get("primary_discipline", "Swimming")).strip()

    noc_info = reference_tables["noc_lookup"].get(cc, {})
    sp_info = reference_tables["sport_lookup"].get(sp, {})
    ns_info = reference_tables["noc_sport_lookup"].get(f"{cc}::{sp}", {})

    raw_height = user_inputs.get("height_cm", None)
    has_h_override = user_inputs.get("has_height", None)
    if (
        raw_height is None
        or (isinstance(raw_height, float) and np.isnan(raw_height))
        or float(raw_height or 0) <= 0
    ):
        height_val = np.nan
        has_height = 0.0 if has_h_override is None else float(bool(has_h_override))
    else:
        height_val = float(raw_height)
        has_height = 1.0 if has_h_override is None else float(bool(has_h_override))

    team_count = float(user_inputs.get("team_count", 0) or 0)
    is_team = user_inputs.get("is_team_athlete", team_count > 0)
    if is_team is None:
        is_team = team_count > 0
    is_team_f = 1.0 if bool(is_team) else 0.0

    num_events = float(user_inputs.get("num_events", 1) or 1)
    med_field = float(sp_info.get("sport_med_event_field_size", defaults.get("sport_med_event_field_size", 32.0)))
    med_field = max(med_field, 3.0)

    def _opt_float(key: str, lookup: dict[str, Any], fallback: float | None = None) -> float:
        if key in user_inputs and user_inputs[key] is not None and not (
            isinstance(user_inputs[key], float) and np.isnan(user_inputs[key])
        ):
            return float(user_inputs[key])
        fb = defaults.get(key, 0.0) if fallback is None else fallback
        return float(lookup.get(key, fb))

    default_exposure = num_events * 3.0 / med_field
    age_val = float(user_inputs.get("age", defaults["age"]))
    med_roster = float(sp_info.get("sport_med_team_roster_size", 4.0))

    raw_roster_size = user_inputs.get("max_team_roster_size", None)
    if raw_roster_size is not None and not (isinstance(raw_roster_size, float) and np.isnan(raw_roster_size)):
        max_roster_size = float(raw_roster_size)
    else:
        max_roster_size = med_roster if is_team_f > 0.5 else 0.0

    raw_roster_age = user_inputs.get("team_roster_avg_age", None)
    if raw_roster_age is not None and not (isinstance(raw_roster_age, float) and np.isnan(raw_roster_age)):
        roster_avg_age = float(raw_roster_age)
    else:
        roster_avg_age = float(sp_info.get("sport_age_p50", age_val)) if is_team_f > 0.5 else np.nan

    coach_match = user_inputs.get("coach_nationality_match", None)
    has_coach_flag = bool(user_inputs.get("has_coach", True))
    if coach_match is None or not str(coach_match).strip():
        coach_match = "Domestic" if has_coach_flag else "None"
    if not has_coach_flag:
        coach_match = "None"
    elif str(coach_match) == "None":
        has_coach_flag = False

    occ_cat = str(user_inputs.get("occupation_category", "Full-Time Athlete") or "Other").strip()
    if occ_cat not in OCCUPATION_CATEGORIES:
        occ_cat = "Other"

    # Recompute noc_sport_field_share consistently if user overrides noc_sport_athletes
    sport_num_ath = _opt_float("sport_num_athletes", sp_info)
    ns_ath = _opt_float("noc_sport_athletes", ns_info)
    if "noc_sport_field_share" in user_inputs and user_inputs["noc_sport_field_share"] is not None:
        ns_share = float(user_inputs["noc_sport_field_share"])
    elif "noc_sport_athletes" in user_inputs and user_inputs["noc_sport_athletes"] is not None:
        ns_share = ns_ath / max(sport_num_ath, 1.0)
    else:
        ns_share = float(ns_info.get("noc_sport_field_share", defaults["noc_sport_field_share"]))

    row: dict[str, Any] = {
        "age": age_val,
        "height_cm": height_val,
        "has_height": has_height,
        "gender": str(user_inputs.get("gender", "Female")).strip() or "Unknown",
        "country_code": cc or "Unknown",
        "continent": str(user_inputs.get("continent", noc_info.get("continent", defaults["continent"]))),
        "primary_discipline": sp or "Unknown",
        "num_disciplines": float(user_inputs.get("num_disciplines", 1) or 1),
        "num_events": num_events,
        "min_event_field_size": float(user_inputs.get("min_event_field_size") or med_field),
        "mean_event_field_size": float(user_inputs.get("mean_event_field_size") or med_field),
        "entry_podium_exposure": float(user_inputs.get("entry_podium_exposure") or default_exposure),
        "is_team_athlete": is_team_f,
        "team_count": team_count,
        "max_team_roster_size": max_roster_size,
        "team_roster_avg_age": roster_avg_age,
        "num_languages": float(user_inputs.get("num_languages", 2) or 0),
        "has_coach": 1.0 if has_coach_flag else 0.0,
        "coach_nationality_match": str(coach_match),
        "has_bio": 1.0 if bool(user_inputs.get("has_bio", True)) else 0.0,
        "bio_richness_score": float(user_inputs.get("bio_richness_score", defaults.get("bio_richness_score", 3.0))),
        "has_sporting_relatives": 1.0 if bool(user_inputs.get("has_sporting_relatives", False)) else 0.0,
        "has_other_sports": 1.0 if bool(user_inputs.get("has_other_sports", False)) else 0.0,
        "occupation_category": occ_cat,
        "is_migrant_birth": _single_tri_state(user_inputs.get("is_migrant_birth", "No")),
        "is_migrant_residence": _single_tri_state(user_inputs.get("is_migrant_residence", "No")),
        "is_host_country": float(1.0 if cc == HOST_COUNTRY_CODE else noc_info.get("is_host_country", 0.0)),
        "noc_delegation_size": _opt_float("noc_delegation_size", noc_info),
        "noc_num_sports": _opt_float("noc_num_sports", noc_info),
        "noc_total_teams": _opt_float("noc_total_teams", noc_info),
        "noc_total_coaches": _opt_float("noc_total_coaches", noc_info),
        "noc_coach_per_athlete": _opt_float("noc_coach_per_athlete", noc_info),
        "noc_female_pct": _opt_float("noc_female_pct", noc_info),
        "noc_tech_officials_count": _opt_float("noc_tech_officials_count", noc_info, 0.0),
        "noc_sport_athletes": ns_ath,
        "noc_sport_teams": _opt_float("noc_sport_teams", ns_info),
        "noc_sport_coaches": _opt_float("noc_sport_coaches", ns_info, 0.0),
        "noc_sport_has_official": _opt_float("noc_sport_has_official", ns_info, 0.0),
        "noc_sport_field_share": ns_share,
        "sport_num_events": _opt_float("sport_num_events", sp_info),
        "sport_num_athletes": sport_num_ath,
        "sport_athletes_per_event": _opt_float("sport_athletes_per_event", sp_info),
        "sport_team_athlete_share": _opt_float("sport_team_athlete_share", sp_info),
        "sport_comp_days": _opt_float("sport_comp_days", sp_info),
        "sport_num_sessions": _opt_float("sport_num_sessions", sp_info),
        "sport_avg_session_min": _opt_float("sport_avg_session_min", sp_info),
        "sport_num_venues": _opt_float("sport_num_venues", sp_info, 1.0),
        "is_judged_sport": _opt_float("is_judged_sport", sp_info, 0.0),
    }
    return pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)


def build_inference_batch(
    user_inputs_list: list[dict[str, Any]],
    reference_tables: dict[str, Any],
) -> pd.DataFrame:
    """Build a multi-row DataFrame matching RAW_FEATURE_COLUMNS for vectorized scoring."""
    frames = [build_inference_dataframe(item, reference_tables) for item in user_inputs_list]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RAW_FEATURE_COLUMNS)


class OlympicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fold-safe transformer computing sport-relative stats and interaction features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OlympicFeatureEngineer":
        df = pd.DataFrame(X)
        age = pd.to_numeric(df["age"], errors="coerce")
        height = pd.to_numeric(df["height_cm"], errors="coerce")
        sport = df["primary_discipline"].fillna("Unknown").astype(str)

        self.global_age_median_ = float(age.median()) if age.notna().any() else 26.0
        self.global_age_mean_ = float(age.mean()) if age.notna().any() else 26.0
        self.global_age_std_ = float(age.std(ddof=1)) if age.notna().sum() > 1 else 5.0
        if not np.isfinite(self.global_age_std_) or self.global_age_std_ < 1e-6:
            self.global_age_std_ = 5.0

        self.global_height_median_ = float(height.median()) if height.notna().any() else 175.0
        self.global_height_mean_ = float(height.mean()) if height.notna().any() else 175.0
        self.global_height_std_ = float(height.std(ddof=1)) if height.notna().sum() > 1 else 10.0
        if not np.isfinite(self.global_height_std_) or self.global_height_std_ < 1e-6:
            self.global_height_std_ = 10.0

        tmp = pd.DataFrame({"sport": sport, "age": age, "height": height})
        self.sport_age_stats_ = {}
        self.sport_height_stats_ = {}
        for sp_name, grp in tmp.groupby("sport"):
            a_vals = grp["age"].dropna()
            if len(a_vals) >= 2:
                a_std = float(a_vals.std(ddof=1))
                self.sport_age_stats_[str(sp_name)] = (
                    float(a_vals.median()),
                    float(a_vals.mean()),
                    a_std if np.isfinite(a_std) and a_std >= 1e-3 else self.global_age_std_,
                )
            elif len(a_vals) == 1:
                self.sport_age_stats_[str(sp_name)] = (
                    float(a_vals.iloc[0]),
                    float(a_vals.iloc[0]),
                    self.global_age_std_,
                )

            h_vals = grp["height"].dropna()
            if len(h_vals) >= 2:
                h_std = float(h_vals.std(ddof=1))
                self.sport_height_stats_[str(sp_name)] = (
                    float(h_vals.median()),
                    float(h_vals.mean()),
                    h_std if np.isfinite(h_std) and h_std >= 1e-3 else self.global_height_std_,
                )
            elif len(h_vals) == 1:
                self.sport_height_stats_[str(sp_name)] = (
                    float(h_vals.iloc[0]),
                    float(h_vals.iloc[0]),
                    self.global_height_std_,
                )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        sports = df["primary_discipline"].fillna("Unknown").astype(str)
        age = pd.to_numeric(df["age"], errors="coerce").fillna(self.global_age_median_)
        height_raw = pd.to_numeric(df["height_cm"], errors="coerce")

        age_med = np.array(
            [self.sport_age_stats_.get(s, (self.global_age_median_, self.global_age_mean_, self.global_age_std_))[0] for s in sports],
            dtype=float,
        )
        age_mean = np.array(
            [self.sport_age_stats_.get(s, (self.global_age_median_, self.global_age_mean_, self.global_age_std_))[1] for s in sports],
            dtype=float,
        )
        age_std = np.array(
            [self.sport_age_stats_.get(s, (self.global_age_median_, self.global_age_mean_, self.global_age_std_))[2] for s in sports],
            dtype=float,
        )
        h_med = np.array(
            [self.sport_height_stats_.get(s, (self.global_height_median_, self.global_height_mean_, self.global_height_std_))[0] for s in sports],
            dtype=float,
        )
        h_mean = np.array(
            [self.sport_height_stats_.get(s, (self.global_height_median_, self.global_height_mean_, self.global_height_std_))[1] for s in sports],
            dtype=float,
        )
        h_std = np.array(
            [self.sport_height_stats_.get(s, (self.global_height_median_, self.global_height_mean_, self.global_height_std_))[2] for s in sports],
            dtype=float,
        )

        age_arr = age.to_numpy(dtype=float)
        out = pd.DataFrame(index=df.index)
        out["age"] = age_arr
        out["age_zscore_in_sport"] = (age_arr - age_mean) / age_std
        out["age_minus_sport_median"] = age_arr - age_med

        roster_age = pd.to_numeric(df.get("team_roster_avg_age", np.nan), errors="coerce").to_numpy(dtype=float)
        r_missing = np.isnan(roster_age)
        out["team_roster_avg_age_filled"] = np.where(r_missing, age_med, roster_age)
        out["age_vs_team_mean"] = np.where(r_missing, 0.0, age_arr - roster_age)

        h_arr = height_raw.to_numpy(dtype=float)
        h_missing = np.isnan(h_arr)
        out["height_cm_imputed"] = np.where(h_missing, h_med, h_arr)
        out["height_zscore_in_sport"] = np.where(h_missing, 0.0, (h_arr - h_mean) / h_std)

        for flag_col in (
            "has_height",
            "is_team_athlete",
            "has_coach",
            "has_bio",
            "has_sporting_relatives",
            "has_other_sports",
            "is_host_country",
            "noc_sport_has_official",
            "is_judged_sport",
        ):
            out[flag_col] = pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0).astype("float64")

        num_events = pd.to_numeric(df["num_events"], errors="coerce").fillna(1.0).astype("float64")
        team_count = pd.to_numeric(df["team_count"], errors="coerce").fillna(0.0).astype("float64")
        sport_num_events = pd.to_numeric(df["sport_num_events"], errors="coerce").fillna(1.0).astype("float64")
        noc_deleg = pd.to_numeric(df["noc_delegation_size"], errors="coerce").fillna(1.0).astype("float64")
        exposure = pd.to_numeric(df["entry_podium_exposure"], errors="coerce").fillna(0.1).astype("float64")

        out["num_disciplines"] = pd.to_numeric(df["num_disciplines"], errors="coerce").fillna(1.0).astype("float64")
        out["num_events"] = num_events
        out["events_ratio_to_sport"] = num_events / np.maximum(sport_num_events, 1.0)
        out["events_x_team"] = num_events * (1.0 + team_count)
        out["min_event_field_size"] = pd.to_numeric(df["min_event_field_size"], errors="coerce").fillna(32.0).astype("float64")
        out["mean_event_field_size"] = pd.to_numeric(df["mean_event_field_size"], errors="coerce").fillna(32.0).astype("float64")
        out["entry_podium_exposure"] = exposure
        out["log_entry_podium_exposure"] = np.log1p(np.maximum(exposure, 0.0))
        out["team_count"] = team_count
        out["max_team_roster_size"] = pd.to_numeric(df["max_team_roster_size"], errors="coerce").fillna(0.0).astype("float64")
        out["num_languages"] = pd.to_numeric(df["num_languages"], errors="coerce").fillna(0.0).astype("float64")
        out["bio_richness_score"] = pd.to_numeric(df["bio_richness_score"], errors="coerce").fillna(0.0).astype("float64")

        out["noc_delegation_size"] = noc_deleg
        out["log_noc_delegation_size"] = np.log1p(np.maximum(noc_deleg, 0.0))
        for col in (
            "noc_num_sports",
            "noc_total_teams",
            "noc_total_coaches",
            "noc_coach_per_athlete",
            "noc_female_pct",
            "noc_tech_officials_count",
            "noc_sport_athletes",
            "noc_sport_teams",
            "noc_sport_coaches",
            "noc_sport_field_share",
            "sport_num_events",
            "sport_num_athletes",
            "sport_athletes_per_event",
            "sport_team_athlete_share",
            "sport_comp_days",
            "sport_num_sessions",
            "sport_avg_session_min",
            "sport_num_venues",
        ):
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        for cat_col in ("gender", "continent", "country_code", "primary_discipline", "coach_nationality_match", "occupation_category"):
            out[cat_col] = df[cat_col].fillna("Unknown").astype(str).astype("object")
        out["is_migrant_birth"] = _bool_to_tri_state(df["is_migrant_birth"])
        out["is_migrant_residence"] = _bool_to_tri_state(df["is_migrant_residence"])

        return out[ENGINEERED_NUMERIC_COLUMNS + LOW_CARD_CAT_COLUMNS + HIGH_CARD_CAT_COLUMNS]


class CleanFeatureFrameTransformer(BaseEstimator, TransformerMixin):
    """Sanitize column names for LightGBM/XGBoost/CatBoost JSON safety and enforce float64."""

    def fit(self, X: Any, y: Any = None) -> "CleanFeatureFrameTransformer":
        df = pd.DataFrame(X)
        seen: dict[str, int] = {}
        clean_cols: list[str] = []
        for raw in df.columns:
            base = _sanitize_col(str(raw))
            cnt = seen.get(base, 0)
            seen[base] = cnt + 1
            clean_cols.append(base if cnt == 0 else f"{base}_{cnt}")
        self.feature_names_out_ = clean_cols
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        arr = np.asarray(X, dtype=np.float64)
        idx = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(arr, columns=self.feature_names_out_, index=idx)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


def build_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """Create the fold-safe preprocessing Pipeline returning a clean float64 DataFrame."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    low_cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    high_cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_enc", TargetEncoder(smooth="auto", cv=5, target_type="binary")),
        ]
    )

    ct = ColumnTransformer(
        transformers=[
            ("num", num_pipe, ENGINEERED_NUMERIC_COLUMNS),
            ("low_cat", low_cat_pipe, LOW_CARD_CAT_COLUMNS),
            ("high_cat", high_cat_pipe, HIGH_CARD_CAT_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")

    return Pipeline(
        [
            ("engineer", OlympicFeatureEngineer()),
            ("columns", ct),
            ("sanitize", CleanFeatureFrameTransformer()),
        ]
    )


def compute_training_feature_stats(X_train_raw: pd.DataFrame) -> dict[str, Any]:
    """Capture training distribution summaries for Step 4 live input drift monitoring."""
    numeric_stats: dict[str, dict[str, float]] = {}
    categorical_stats: dict[str, dict[str, float]] = {}

    cat_cols = set(LOW_CARD_CAT_COLUMNS + HIGH_CARD_CAT_COLUMNS)
    for col in RAW_FEATURE_COLUMNS:
        if col not in X_train_raw.columns:
            continue
        s = X_train_raw[col]
        if col in cat_cols:
            freq = s.fillna("Unknown").astype(str).value_counts(normalize=True).head(25)
            categorical_stats[col] = {str(k): round(float(v), 5) for k, v in freq.items()}
        else:
            vals = pd.to_numeric(s, errors="coerce").dropna()
            if vals.empty:
                continue
            qs = vals.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
            numeric_stats[col] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min": round(float(vals.min()), 4),
                "p05": round(float(qs[0.05]), 4),
                "p25": round(float(qs[0.25]), 4),
                "p50": round(float(qs[0.5]), 4),
                "p75": round(float(qs[0.75]), 4),
                "p95": round(float(qs[0.95]), 4),
                "max": round(float(vals.max()), 4),
                "missing_rate": round(float(s.isna().mean()), 5),
            }

    return {
        "n_train_rows": int(len(X_train_raw)),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
    }
