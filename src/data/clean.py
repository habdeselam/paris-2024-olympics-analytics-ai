"""Clean raw Paris 2024 CSV datasets."""

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import OLYMPICS_START_DATE

COUNTRY_NAME_ALIASES: dict[str, str] = {
    "united states of america": "united states",
    "usa": "united states",
    "united kingdom": "great britain",
    "uk": "great britain",
    "people's republic of china": "china",
    "republic of korea": "korea",
    "south korea": "korea",
    "democratic people's republic of korea": "dpr korea",
    "north korea": "dpr korea",
    "czech republic": "czechia",
    "turkey": "türkiye",
    "turkiye": "türkiye",
    "taiwan": "chinese taipei",
    "iran": "ir iran",
    "islamic republic of iran": "ir iran",
    "moldova": "republic of moldova",
    "hong kong": "hong kong, china",
    "cote d'ivoire": "côte d'ivoire",
    "ivory coast": "côte d'ivoire",
    "democratic republic of the congo": "dr congo",
    "republic of the congo": "congo",
    "united arab emirates": "ua emirates",
    "russian federation": "russia",
    "viet nam": "vietnam",
    "laos": "lao pdr",
    "cape verde": "cabo verde",
    "bosnia and herzegovina": "bosnia & herzegovina",
    "central african republic": "centr afric rep",
    "saint vincent and the grenadines": "stvincent&grenadines",
    "saint kitts and nevis": "st kitts and nevis",
    "sao tome and principe": "sao tome & principe",
    "brunei": "brunei darussalam",
    "swaziland": "eswatini",
    "u.s. virgin islands": "virgin islands, us",
    "british virgin islands": "virgin islands, b",
    "palestinian territory": "palestine",
}


def parse_list_str(value: Any) -> list[str]:
    """Parse a Python-list-encoded string (e.g., \"['Swimming']\") into clean strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [str(parsed).strip()]
    except (ValueError, SyntaxError):
        return [part.strip() for part in text.strip("[]").split(",") if part.strip()]


def clean_code_series(series: pd.Series) -> pd.Series:
    """Convert numeric/string ID codes cleanly to strings without trailing .0."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"\.0$", "", regex=True)
    return cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def strip_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading/trailing whitespace on all string/object columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].replace({"": pd.NA})
    return out


def compute_age_years(
    birth_date: pd.Series, ref_date: str = OLYMPICS_START_DATE
) -> tuple[pd.Series, pd.Series]:
    """Return exact age in years (1 decimal) and floored nullable integer age."""
    ref = pd.Timestamp(ref_date)
    age_days = (ref - birth_date).dt.days
    age = (age_days / 365.25).round(1)
    age_years = np.floor(age_days / 365.25).astype("Int64")
    return age, age_years


def _normalize_country_name(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return COUNTRY_NAME_ALIASES.get(text, text)


def _compute_migrant_flag(
    other_country: pd.Series, country: pd.Series, country_long: pd.Series
) -> pd.Series:
    """Flag True when other_country is present and matches neither country nor country_long."""
    flags: list[Any] = []
    for oth, c_short, c_long in zip(other_country, country, country_long):
        norm_oth = _normalize_country_name(oth)
        if norm_oth is None:
            flags.append(pd.NA)
            continue
        targets = {
            t
            for t in (_normalize_country_name(c_short), _normalize_country_name(c_long))
            if t is not None
        }
        flags.append(norm_oth not in targets)
    return pd.Series(flags, index=other_country.index, dtype="boolean")


def _count_languages(series: pd.Series) -> pd.Series:
    counts = []
    for val in series:
        if pd.isna(val):
            counts.append(0)
        else:
            parts = [p.strip() for p in str(val).split(",") if p.strip()]
            counts.append(len(parts))
    return pd.Series(counts, index=series.index, dtype="int64")


def clean_athletes(raw_dir: Path) -> pd.DataFrame:
    """Clean athletes.csv: fix 0 height/weight, parse list strings, derive age & migration flags."""
    df = pd.read_csv(raw_dir / "athletes.csv", low_memory=False)
    df = strip_object_columns(df)

    df["code"] = clean_code_series(df["code"])
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"], df["age_years"] = compute_age_years(df["birth_date"])

    # Replace fake zeros with NaN and rename clearly so raw 0s are never misused
    height_num = pd.to_numeric(df["height"], errors="coerce")
    weight_num = pd.to_numeric(df["weight"], errors="coerce")
    df["height_cm"] = height_num.where(height_num > 0, np.nan)
    df["weight_kg"] = weight_num.where(weight_num > 0, np.nan)
    df = df.drop(columns=["height", "weight"])

    # Parse list-encoded disciplines and events
    disc_lists = df["disciplines"].map(parse_list_str)
    event_lists = df["events"].map(parse_list_str)
    df["disciplines"] = disc_lists.map(lambda xs: " | ".join(xs) if xs else pd.NA).astype("string")
    df["events"] = event_lists.map(lambda xs: " | ".join(xs) if xs else pd.NA).astype("string")
    df["primary_discipline"] = disc_lists.map(lambda xs: xs[0] if xs else pd.NA).astype("string")
    df["num_disciplines"] = disc_lists.map(len).astype("int64")
    df["num_events"] = event_lists.map(len).astype("int64")

    df["num_languages"] = _count_languages(df["lang"])
    df["is_migrant_birth"] = _compute_migrant_flag(
        df["birth_country"], df["country"], df["country_long"]
    )
    df["is_migrant_residence"] = _compute_migrant_flag(
        df["residence_country"], df["country"], df["country_long"]
    )
    return df


def clean_medals(raw_dir: Path) -> pd.DataFrame:
    """Clean event-level medals.csv (1 row per official medal awarded)."""
    df = pd.read_csv(raw_dir / "medals.csv", low_memory=False)
    df = strip_object_columns(df)
    df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["code"] = clean_code_series(df["code"])
    df["medal_code"] = pd.to_numeric(df["medal_code"], errors="coerce").astype("Int64")
    return df


def clean_medallists(raw_dir: Path) -> pd.DataFrame:
    """Clean athlete-level medallists.csv (1 row per winning athlete per medal)."""
    df = pd.read_csv(raw_dir / "medallists.csv", low_memory=False)
    df = strip_object_columns(df)
    df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["code_athlete"] = clean_code_series(df["code_athlete"])
    df["code_team"] = clean_code_series(df["code_team"])
    df["medal_code"] = pd.to_numeric(df["medal_code"], errors="coerce").astype("Int64")
    df["medal_winner_code"] = df["code_team"].fillna(df["code_athlete"])
    return df


def clean_schedules(raw_dir: Path) -> tuple[pd.DataFrame, int]:
    """Clean schedules.csv, removing exact duplicate sessions."""
    df = pd.read_csv(raw_dir / "schedules.csv", low_memory=False)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dups_removed = before - len(df)

    df = strip_object_columns(df)
    df["start_date"] = pd.to_datetime(df["start_date"], utc=True, errors="coerce")
    df["end_date"] = pd.to_datetime(df["end_date"], utc=True, errors="coerce")
    df["day"] = pd.to_datetime(df["day"], errors="coerce")
    df["duration_minutes"] = ((df["end_date"] - df["start_date"]).dt.total_seconds() / 60.0).round(1)
    df["is_medal_session"] = pd.to_numeric(df["event_medal"], errors="coerce").fillna(0).astype(int).astype(bool)
    df = df.drop(columns=["event_medal"])
    return df, dups_removed


def clean_secondary_tables(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Clean the 5 secondary CSVs (teams, coaches, events, torch_route, technical_officials)."""
    # teams
    teams = strip_object_columns(pd.read_csv(raw_dir / "teams.csv", low_memory=False))
    teams["code"] = clean_code_series(teams["code"])
    for col in ("events", "athletes", "coaches", "athletes_codes", "coaches_codes"):
        if col in teams.columns:
            parsed = teams[col].map(parse_list_str)
            teams[col] = parsed.map(lambda xs: " | ".join(xs) if xs else pd.NA).astype("string")
    teams["num_athletes"] = pd.to_numeric(teams["num_athletes"], errors="coerce").astype("Int64")
    teams["num_coaches"] = pd.to_numeric(teams["num_coaches"], errors="coerce").astype("Int64")

    # coaches
    coaches = strip_object_columns(pd.read_csv(raw_dir / "coaches.csv", low_memory=False))
    coaches["code"] = clean_code_series(coaches["code"])
    coaches["birth_date"] = pd.to_datetime(coaches["birth_date"], errors="coerce")
    coaches["age"], coaches["age_years"] = compute_age_years(coaches["birth_date"])
    for col in ("disciplines", "events"):
        if col in coaches.columns:
            parsed = coaches[col].map(parse_list_str)
            coaches[col] = parsed.map(lambda xs: " | ".join(xs) if xs else pd.NA).astype("string")

    # events
    events = strip_object_columns(pd.read_csv(raw_dir / "events.csv", low_memory=False))

    # torch_route
    torch_route = strip_object_columns(pd.read_csv(raw_dir / "torch_route.csv", low_memory=False))
    torch_route["date_start"] = pd.to_datetime(torch_route["date_start"], utc=True, errors="coerce")
    torch_route["date_end"] = pd.to_datetime(torch_route["date_end"], utc=True, errors="coerce")
    torch_route["stage_number"] = pd.to_numeric(torch_route["stage_number"], errors="coerce").astype("Int64")
    torch_route["route_order"] = np.arange(1, len(torch_route) + 1, dtype="int64")
    torch_route["is_pre_france_stage"] = torch_route["stage_number"].isna()

    # technical_officials
    officials = strip_object_columns(
        pd.read_csv(raw_dir / "technical_officials.csv", low_memory=False)
    )
    officials["code"] = clean_code_series(officials["code"])
    officials["birth_date"] = pd.to_datetime(officials["birth_date"], errors="coerce")
    officials["age"], officials["age_years"] = compute_age_years(officials["birth_date"])
    if "disciplines" in officials.columns:
        parsed = officials["disciplines"].map(parse_list_str)
        officials["disciplines"] = parsed.map(lambda xs: " | ".join(xs) if xs else pd.NA).astype("string")

    return {
        "teams": teams,
        "coaches": coaches,
        "events": events,
        "torch_route": torch_route,
        "technical_officials": officials,
    }
