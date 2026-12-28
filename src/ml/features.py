"""Leakage-free pre-Games feature engineering shared by training and inference."""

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
    "is_team_athlete",
    "team_count",
    "num_languages",
    "has_coach",
    "has_bio",
    "is_migrant_birth",
    "is_migrant_residence",
    "is_host_country",
    "noc_delegation_size",
    "noc_num_sports",
    "noc_total_teams",
    "noc_total_coaches",
    "noc_coach_per_athlete",
    "noc_female_pct",
    "noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_field_share",
    "sport_num_events",
    "sport_num_athletes",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
]

ENGINEERED_NUMERIC_COLUMNS: list[str] = [
    "age",
    "age_zscore_in_sport",
    "age_minus_sport_median",
    "height_cm_imputed",
    "height_zscore_in_sport",
    "has_height",
    "num_disciplines",
    "num_events",
    "events_ratio_to_sport",
    "events_x_team",
    "is_team_athlete",
    "team_count",
    "num_languages",
    "has_coach",
    "has_bio",
    "is_host_country",
    "noc_delegation_size",
    "log_noc_delegation_size",
    "noc_num_sports",
    "noc_total_teams",
    "noc_total_coaches",
    "noc_coach_per_athlete",
    "noc_female_pct",
    "noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_field_share",
    "sport_num_events",
    "sport_num_athletes",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
]

LOW_CARD_CAT_COLUMNS: list[str] = [
    "gender",
    "continent",
    "is_migrant_birth",
    "is_migrant_residence",
]

HIGH_CARD_CAT_COLUMNS: list[str] = [
    "country_code",
    "primary_discipline",
]

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "age": "Athlete Age (yrs)",
    "age_zscore_in_sport": "Age Z-Score vs Sport",
    "age_minus_sport_median": "Age vs Sport Median (yrs)",
    "height_cm_imputed": "Height (cm, sport-imputed)",
    "height_zscore_in_sport": "Height Z-Score vs Sport",
    "has_height": "Height Reported Flag",
    "num_disciplines": "Disciplines Entered",
    "num_events": "Events Entered",
    "events_ratio_to_sport": "Events / Sport Events",
    "events_x_team": "Events × (1 + Teams)",
    "is_team_athlete": "Team Athlete Flag",
    "team_count": "Team Entries Count",
    "num_languages": "Languages Spoken",
    "has_coach": "Coach Listed Flag",
    "has_bio": "Bio Available Flag",
    "is_host_country": "Host Nation (FRA)",
    "noc_delegation_size": "NOC Delegation Size",
    "log_noc_delegation_size": "Log NOC Delegation Size",
    "noc_num_sports": "NOC Sports Breadth",
    "noc_total_teams": "NOC Total Teams",
    "noc_total_coaches": "NOC Total Coaches",
    "noc_coach_per_athlete": "NOC Coaches / Athlete",
    "noc_female_pct": "NOC Female Share (%)",
    "noc_sport_athletes": "NOC Athletes in Sport",
    "noc_sport_teams": "NOC Teams in Sport",
    "noc_sport_field_share": "NOC Share of Sport Field",
    "sport_num_events": "Events in Sport",
    "sport_num_athletes": "Athletes in Sport",
    "sport_athletes_per_event": "Athletes per Event",
    "sport_team_athlete_share": "Sport Team-Athlete Share",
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


def load_ml_source_tables() -> dict[str, pd.DataFrame]:
    """Load strictly needed processed Parquet tables for ML feature generation."""
    pq = PROCESSED_PARQUET_DIR
    sec = pq / "secondary"
    return {
        "athletes": pd.read_parquet(pq / "athletes.parquet"),
        "countries": pd.read_parquet(pq / "countries.parquet"),
        "teams": pd.read_parquet(sec / "teams.parquet"),
        "coaches": pd.read_parquet(sec / "coaches.parquet"),
        "events": pd.read_parquet(sec / "events.parquet"),
    }


def build_pregames_reference_tables(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build strictly pre-Games NOC, Sport, and NOC×Sport lookups (zero medal fields)."""
    ath = tables["athletes"]
    cty = tables["countries"]
    teams = tables["teams"]
    events = tables["events"]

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
            "is_host_country": 1.0 if cc == HOST_COUNTRY_CODE else 0.0,
        }

    ev_counts = events.groupby("sport").size().to_dict()
    sp_agg = ath.groupby("primary_discipline", as_index=False).agg(
        sport_num_athletes=("code", "size"),
        sport_team_athlete_share=("is_team_athlete", lambda s: float(s.fillna(False).mean())),
    )
    sport_lookup: dict[str, dict[str, float]] = {}
    for row in sp_agg.itertuples(index=False):
        sp = str(row.primary_discipline)
        n_ath = float(row.sport_num_athletes)
        n_ev = float(ev_counts.get(sp, 1))
        sport_lookup[sp] = {
            "sport_num_events": n_ev,
            "sport_num_athletes": n_ath,
            "sport_athletes_per_event": n_ath / max(n_ev, 1.0),
            "sport_team_athlete_share": float(row.sport_team_athlete_share),
        }

    ns_ath = ath.groupby(["country_code", "primary_discipline"]).size().to_dict()
    ns_teams = teams.groupby(["country_code", "discipline"]).size().to_dict()
    noc_sport_lookup: dict[str, dict[str, float]] = {}
    for (cc_raw, sp_raw), cnt in ns_ath.items():
        cc, sp = str(cc_raw), str(sp_raw)
        sp_total = sport_lookup.get(sp, {}).get("sport_num_athletes", 1.0)
        noc_sport_lookup[f"{cc}::{sp}"] = {
            "noc_sport_athletes": float(cnt),
            "noc_sport_teams": float(ns_teams.get((cc_raw, sp_raw), 0)),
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
        "is_host_country": 0.0,
        "sport_num_events": float(sp_df["sport_num_events"].median()),
        "sport_num_athletes": float(sp_df["sport_num_athletes"].median()),
        "sport_athletes_per_event": float(sp_df["sport_athletes_per_event"].median()),
        "sport_team_athlete_share": float(sp_df["sport_team_athlete_share"].median()),
        "noc_sport_athletes": 1.0,
        "noc_sport_teams": 0.0,
        "noc_sport_field_share": 0.01,
    }

    return {
        "noc_lookup": noc_lookup,
        "sport_lookup": sport_lookup,
        "noc_sport_lookup": noc_sport_lookup,
        "defaults": defaults,
        "valid_countries": sorted(noc_lookup.keys()),
        "valid_sports": sorted(sport_lookup.keys()),
        "valid_genders": sorted(ath["gender"].dropna().astype(str).unique().tolist()),
        "valid_continents": sorted(
            noc_df["continent"].dropna().astype(str).unique().tolist()
        ),
        "country_labels": {
            cc: f"{info['country']} ({cc})" for cc, info in sorted(noc_lookup.items())
        },
    }


def build_modeling_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Build strictly pre-Games (X_raw, y, group_keys, reference_tables) from Parquet tables."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].copy()
    refs = build_pregames_reference_tables(src)

    noc_lookup = refs["noc_lookup"]
    sport_lookup = refs["sport_lookup"]
    noc_sport_lookup = refs["noc_sport_lookup"]
    defaults = refs["defaults"]

    cc_list = ath["country_code"].astype(str).tolist()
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
    X["is_team_athlete"] = _to_float_flag(ath["is_team_athlete"])
    X["team_count"] = pd.to_numeric(ath["team_count"], errors="coerce").fillna(0.0)
    X["num_languages"] = pd.to_numeric(ath["num_languages"], errors="coerce").fillna(0.0)
    X["has_coach"] = _to_float_flag(ath["coach"].notna())
    X["has_bio"] = _to_float_flag(ath["has_bio"])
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
    ):
        X[col] = [float(noc_lookup.get(cc, {}).get(col, defaults[col])) for cc in cc_list]

    for col in ("noc_sport_athletes", "noc_sport_teams", "noc_sport_field_share"):
        X[col] = [
            float(noc_sport_lookup.get(f"{cc}::{sp}", {}).get(col, defaults[col]))
            for cc, sp in zip(cc_list, sp_list)
        ]

    for col in (
        "sport_num_events",
        "sport_num_athletes",
        "sport_athletes_per_event",
        "sport_team_athlete_share",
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
    if raw_height is None or (isinstance(raw_height, float) and np.isnan(raw_height)) or float(raw_height or 0) <= 0:
        height_val = np.nan
        has_height = 0.0 if has_h_override is None else float(bool(has_h_override))
    else:
        height_val = float(raw_height)
        has_height = 1.0 if has_h_override is None else float(bool(has_h_override))

    team_count = float(user_inputs.get("team_count", 0) or 0)
    is_team = user_inputs.get("is_team_athlete", team_count > 0)
    if is_team is None:
        is_team = team_count > 0

    def _opt_float(key: str, lookup: dict[str, Any]) -> float:
        if key in user_inputs and user_inputs[key] is not None:
            return float(user_inputs[key])
        return float(lookup.get(key, defaults[key]))

    row: dict[str, Any] = {
        "age": float(user_inputs.get("age", defaults["age"])),
        "height_cm": height_val,
        "has_height": has_height,
        "gender": str(user_inputs.get("gender", "Female")).strip() or "Unknown",
        "country_code": cc or "Unknown",
        "continent": str(user_inputs.get("continent", noc_info.get("continent", defaults["continent"]))),
        "primary_discipline": sp or "Unknown",
        "num_disciplines": float(user_inputs.get("num_disciplines", 1) or 1),
        "num_events": float(user_inputs.get("num_events", 1) or 1),
        "is_team_athlete": 1.0 if bool(is_team) else 0.0,
        "team_count": team_count,
        "num_languages": float(user_inputs.get("num_languages", 2) or 0),
        "has_coach": 1.0 if bool(user_inputs.get("has_coach", True)) else 0.0,
        "has_bio": 1.0 if bool(user_inputs.get("has_bio", True)) else 0.0,
        "is_migrant_birth": _single_tri_state(user_inputs.get("is_migrant_birth", "No")),
        "is_migrant_residence": _single_tri_state(user_inputs.get("is_migrant_residence", "No")),
        "is_host_country": float(1.0 if cc == HOST_COUNTRY_CODE else noc_info.get("is_host_country", 0.0)),
        "noc_delegation_size": _opt_float("noc_delegation_size", noc_info),
        "noc_num_sports": _opt_float("noc_num_sports", noc_info),
        "noc_total_teams": _opt_float("noc_total_teams", noc_info),
        "noc_total_coaches": _opt_float("noc_total_coaches", noc_info),
        "noc_coach_per_athlete": _opt_float("noc_coach_per_athlete", noc_info),
        "noc_female_pct": _opt_float("noc_female_pct", noc_info),
        "noc_sport_athletes": _opt_float("noc_sport_athletes", ns_info),
        "noc_sport_teams": _opt_float("noc_sport_teams", ns_info),
        "noc_sport_field_share": _opt_float("noc_sport_field_share", ns_info),
        "sport_num_events": _opt_float("sport_num_events", sp_info),
        "sport_num_athletes": _opt_float("sport_num_athletes", sp_info),
        "sport_athletes_per_event": _opt_float("sport_athletes_per_event", sp_info),
        "sport_team_athlete_share": _opt_float("sport_team_athlete_share", sp_info),
    }
    return pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)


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

        out = pd.DataFrame(index=df.index)
        out["age"] = age.astype("float64")
        out["age_zscore_in_sport"] = ((age.to_numpy(dtype=float) - age_mean) / age_std).astype("float64")
        out["age_minus_sport_median"] = (age.to_numpy(dtype=float) - age_med).astype("float64")

        h_arr = height_raw.to_numpy(dtype=float)
        h_missing = np.isnan(h_arr)
        out["height_cm_imputed"] = np.where(h_missing, h_med, h_arr).astype("float64")
        out["height_zscore_in_sport"] = np.where(
            h_missing, 0.0, (h_arr - h_mean) / h_std
        ).astype("float64")

        for flag_col in ("has_height", "is_team_athlete", "has_coach", "has_bio", "is_host_country"):
            out[flag_col] = pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0).astype("float64")

        num_events = pd.to_numeric(df["num_events"], errors="coerce").fillna(1.0).astype("float64")
        team_count = pd.to_numeric(df["team_count"], errors="coerce").fillna(0.0).astype("float64")
        sport_num_events = pd.to_numeric(df["sport_num_events"], errors="coerce").fillna(1.0).astype("float64")
        noc_deleg = pd.to_numeric(df["noc_delegation_size"], errors="coerce").fillna(1.0).astype("float64")

        out["num_disciplines"] = pd.to_numeric(df["num_disciplines"], errors="coerce").fillna(1.0).astype("float64")
        out["num_events"] = num_events
        out["events_ratio_to_sport"] = (num_events / np.maximum(sport_num_events, 1.0)).astype("float64")
        out["events_x_team"] = (num_events * (1.0 + team_count)).astype("float64")
        out["team_count"] = team_count
        out["num_languages"] = pd.to_numeric(df["num_languages"], errors="coerce").fillna(0.0).astype("float64")

        out["noc_delegation_size"] = noc_deleg
        out["log_noc_delegation_size"] = np.log1p(np.maximum(noc_deleg, 0.0)).astype("float64")
        for col in (
            "noc_num_sports",
            "noc_total_teams",
            "noc_total_coaches",
            "noc_coach_per_athlete",
            "noc_female_pct",
            "noc_sport_athletes",
            "noc_sport_teams",
            "noc_sport_field_share",
            "sport_num_events",
            "sport_num_athletes",
            "sport_athletes_per_event",
            "sport_team_athlete_share",
        ):
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        for cat_col in ("gender", "continent", "country_code", "primary_discipline"):
            out[cat_col] = df[cat_col].fillna("Unknown").astype(str).astype("object")
        out["is_migrant_birth"] = _bool_to_tri_state(df["is_migrant_birth"])
        out["is_migrant_residence"] = _bool_to_tri_state(df["is_migrant_residence"])

        return out[ENGINEERED_NUMERIC_COLUMNS + LOW_CARD_CAT_COLUMNS + HIGH_CARD_CAT_COLUMNS]


class CleanFeatureFrameTransformer(BaseEstimator, TransformerMixin):
    """Sanitize column names for LightGBM/XGBoost JSON safety and enforce float64."""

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
