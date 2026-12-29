"""Task 4: Road-to-Final / Advancement Predictor (strict zero-leakage, event-grouped CV)."""

import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import logit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import PROCESSED_PARQUET_DIR, ROOT_DIR
from src.ml.features import (
    BIO_RICHNESS_FIELDS,
    build_pregames_reference_tables,
    load_ml_source_tables,
)
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_ADVANCEMENT_BUNDLE = MODELS_DIR / "road_to_final_model.joblib"

EXCLUDED_ADV_LEAKAGE_COLS: tuple[str, ...] = (
    "rank",
    "rank_num",
    "result",
    "result_type",
    "result_WLT",
    "result_IRM",
    "result_irm_clean",
    "result_diff",
    "qualification_mark",
    "gold_count",
    "silver_count",
    "bronze_count",
    "total_medals",
    "is_medallist",
    "best_rank",
    "num_result_entries",
    "gold",
    "silver",
    "bronze",
    "medal_rank",
    "medals_per_athlete",
    "athletes_per_medal",
)

STAGE_BUCKETS: list[str] = [
    "Heat / Qualification",
    "Pool / Preliminary",
    "Elimination Round",
    "Round of 16",
    "Repechage / Playoff",
    "Quarterfinal",
    "Semifinal",
]

ADV_NUMERIC_FEATURES: list[str] = [
    "stage_field_size",
    "log_stage_field_size",
    "start_order_pct",
    "has_start_order",
    "age",
    "age_minus_sport_median",
    "num_events",
    "is_team_athlete",
    "roster_size",
    "has_coach",
    "bio_richness_score",
    "num_languages",
    "is_host_country",
    "noc_delegation_size",
    "log_noc_delegation_size",
    "noc_num_sports",
    "noc_coach_per_athlete",
    "noc_tech_officials_count",
    "noc_sport_athletes",
    "noc_sport_coaches",
    "noc_sport_has_official",
    "noc_sport_field_share",
    "sport_num_events",
    "sport_athletes_per_event",
    "is_judged_sport",
]

ADV_LOW_CARD_CATS: list[str] = [
    "stage_bucket",
    "participant_type",
    "gender_label",
    "continent",
]

ADV_HIGH_CARD_CATS: list[str] = [
    "discipline_name",
    "country_code",
]

ADV_FAMILIES: tuple[str, ...] = ("logreg", "rf", "lgbm", "catboost")

_SUMMARY_RE = re.compile(r"final results|final ranking|final classification|overall|summary", re.I)
_FINAL_POS_RE = re.compile(r"\bfinal\b|gold medal|bronze medal|medal match|medal bout|big final|final a\b", re.I)
_FINAL_NEG_RE = re.compile(
    r"semi|quarter|1/4|1/8|1/16|1/32|eighth|prelim|qualif|heat|repechage|classification|final results|final ranking|final b\b|small final|consolation",
    re.I,
)


def classify_stage_bucket(stage_str: str) -> str:
    """Map raw competition stage name into one of 7 ordered progression buckets."""
    sl = str(stage_str or "").lower()
    if any(k in sl for k in ("semi", "1/2")):
        return "Semifinal"
    if any(k in sl for k in ("quarter", "1/4")):
        return "Quarterfinal"
    if any(k in sl for k in ("repechage", "second chance", "play-off", "playoff")):
        return "Repechage / Playoff"
    if any(k in sl for k in ("round of 16", "1/8", "eighth")):
        return "Round of 16"
    if any(k in sl for k in ("round of 32", "round of 64", "1/16", "1/32", "elimination", "table of")):
        return "Elimination Round"
    if any(k in sl for k in ("pool", "group", "prelim")):
        return "Pool / Preliminary"
    return "Heat / Qualification"


def _split_pipe(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    return [part.strip() for part in str(val).split("|") if part.strip()]


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def _eval_binary(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    pp = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    preds = (pp >= 0.5).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(yt, pp)), 4),
        "roc_auc": round(float(roc_auc_score(yt, pp)), 4),
        "brier_score": round(float(brier_score_loss(yt, pp)), 4),
        "log_loss": round(float(log_loss(yt, pp, labels=[0, 1])), 4),
        "ece": round(_compute_ece(yt, pp), 4),
        "f1": round(float(f1_score(yt, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(yt, preds)), 4),
        "base_rate": round(float(yt.mean()), 4),
    }


def _build_athlete_lookup(ath: pd.DataFrame) -> dict[str, dict[str, float]]:
    bio_score = np.zeros(len(ath), dtype=np.float64)
    for col in BIO_RICHNESS_FIELDS:
        if col in ath.columns:
            bio_score += ath[col].notna().to_numpy(dtype=np.float64)

    out: dict[str, dict[str, float]] = {}
    ages = pd.to_numeric(ath["age"], errors="coerce").to_numpy(dtype=float)
    n_evs = pd.to_numeric(ath["num_events"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    is_tm = ath["is_team_athlete"].fillna(False).astype(bool).to_numpy(dtype=float)
    has_c = ath["coach"].notna().to_numpy(dtype=float)
    n_lng = pd.to_numeric(ath["num_languages"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    codes = ath["code"].astype(str).tolist()
    for i, c in enumerate(codes):
        out[c] = {
            "age": ages[i],
            "num_events": n_evs[i],
            "is_team_athlete": is_tm[i],
            "roster_size": 1.0,
            "has_coach": has_c[i],
            "bio_richness_score": float(bio_score[i]),
            "num_languages": n_lng[i],
        }
    return out


def _build_team_lookup(
    teams: pd.DataFrame, ath_lookup: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in teams.itertuples(index=False):
        tcode = str(getattr(row, "code", ""))
        members = _split_pipe(getattr(row, "athletes_codes", None))
        raw_n = getattr(row, "num_athletes", None)
        roster_sz = float(raw_n) if raw_n is not None and pd.notna(raw_n) else float(max(len(members), 1))
        raw_nc = getattr(row, "num_coaches", None)
        raw_co = getattr(row, "coaches", None)
        has_c_team = 1.0 if ((pd.notna(raw_nc) and float(raw_nc) > 0) or (pd.notna(raw_co) and str(raw_co).strip() != "")) else 0.0
        mem_rows = [ath_lookup[m] for m in members if m in ath_lookup]
        if mem_rows:
            ages = [m["age"] for m in mem_rows if np.isfinite(m["age"])]
            age_val = float(np.mean(ages)) if ages else np.nan
            n_ev = float(np.mean([m["num_events"] for m in mem_rows]))
            bio = float(np.mean([m["bio_richness_score"] for m in mem_rows]))
            lng = float(np.mean([m["num_languages"] for m in mem_rows]))
            has_c = max(has_c_team, float(np.mean([m["has_coach"] for m in mem_rows])))
        else:
            age_val = np.nan
            n_ev = 1.0
            bio = 3.0
            lng = 1.0
            has_c = has_c_team
        out[tcode] = {
            "age": age_val,
            "num_events": n_ev,
            "is_team_athlete": 1.0,
            "roster_size": roster_sz,
            "has_coach": has_c,
            "bio_richness_score": bio,
            "num_languages": lng,
        }
    return out


def build_advancement_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
    results_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Build strictly pre-round feature matrix for predicting reaching the Final."""
    src = tables if tables is not None else load_ml_source_tables()
    res = results_df.copy() if results_df is not None else pd.read_parquet(PROCESSED_PARQUET_DIR / "results.parquet")
    refs = build_pregames_reference_tables(src)

    res["stage_str"] = res["stage"].fillna("").astype(str)
    is_summary = res["stage_str"].str.contains(_SUMMARY_RE)
    is_true_final = res["stage_str"].str.contains(_FINAL_POS_RE) & ~res["stage_str"].str.contains(_FINAL_NEG_RE)

    fin_events = set(res.loc[is_true_final, "event_code"].dropna().unique())
    nonfin_events = set(res.loc[~is_true_final & ~is_summary, "event_code"].dropna().unique())
    multi_stage_events = fin_events & nonfin_events

    fin_pairs = set(
        zip(
            res.loc[is_true_final, "event_code"].astype(str),
            res.loc[is_true_final, "participant_code"].astype(str),
        )
    )

    non_fin = res.loc[(~is_true_final) & (~is_summary) & (res["event_code"].isin(multi_stage_events))].copy()
    non_fin["stage_bucket"] = non_fin["stage_str"].map(classify_stage_bucket)
    non_fin["participant_code_str"] = non_fin["participant_code"].astype(str)
    non_fin["event_code_str"] = non_fin["event_code"].astype(str)
    non_fin["reached_final"] = [
        1 if (ec, pc) in fin_pairs else 0
        for ec, pc in zip(non_fin["event_code_str"], non_fin["participant_code_str"])
    ]

    # Deduplicate multiple heats/pool matches within the same stage bucket per event & participant
    non_fin = non_fin.drop_duplicates(subset=["event_code_str", "stage_bucket", "participant_code_str"], keep="first").reset_index(drop=True)

    # Field size strictly from pre-round start list of unique participants in (event, stage_bucket)
    field_sizes = non_fin.groupby(["event_code_str", "stage_bucket"])["participant_code_str"].transform("nunique").astype(float)
    non_fin["stage_field_size"] = field_sizes
    non_fin["log_stage_field_size"] = np.log1p(np.maximum(field_sizes, 1.0))

    raw_start = pd.to_numeric(non_fin["start_order_num"], errors="coerce") if "start_order_num" in non_fin.columns else pd.Series(np.nan, index=non_fin.index)
    non_fin["has_start_order"] = raw_start.notna().astype(float)
    non_fin["start_order_pct"] = (raw_start / np.maximum(field_sizes, 1.0)).clip(0.0, 1.0).fillna(0.5)

    ath_lookup = _build_athlete_lookup(src["athletes"])
    team_lookup = _build_team_lookup(src["teams"], ath_lookup)
    noc_lookup = refs["noc_lookup"]
    sport_lookup = refs["sport_lookup"]
    ns_lookup = refs["noc_sport_lookup"]
    defaults = refs["defaults"]

    global_med_age = float(defaults["age"])
    part_types = non_fin["participant_type"].fillna("Person").astype(str).tolist()
    pcodes = non_fin["participant_code_str"].tolist()
    ccs = non_fin["participant_country_code"].fillna("UNK").astype(str).str.upper().tolist()
    discs = non_fin["discipline_name"].fillna("Unknown").astype(str).tolist()

    # Join strictly pre-Games participant traits
    ages, age_devs, n_evs, is_tms, r_sizes, has_cs, bios, lngs = [], [], [], [], [], [], [], []
    is_hosts, delegs, log_delegs, noc_sps, noc_cpas, noc_offs = [], [], [], [], [], []
    ns_aths, ns_cos, ns_has_offs, ns_shares = [], [], [], []
    sp_evs, sp_apes, sp_judged, continents = [], [], [], []

    for pt, pc, cc, sp in zip(part_types, pcodes, ccs, discs):
        prof = ath_lookup.get(pc) if pt == "Person" else team_lookup.get(pc)
        if prof is None:
            prof = ath_lookup.get(pc) or team_lookup.get(pc) or {
                "age": np.nan,
                "num_events": 1.0,
                "is_team_athlete": 1.0 if pt == "Team" else 0.0,
                "roster_size": 1.0,
                "has_coach": 0.5,
                "bio_richness_score": 3.0,
                "num_languages": 1.0,
            }
        sp_info = sport_lookup.get(sp, {})
        sp_med_age = float(sp_info.get("sport_age_p50", global_med_age))
        age_v = float(prof["age"]) if np.isfinite(prof["age"]) else sp_med_age

        ages.append(age_v)
        age_devs.append(age_v - sp_med_age)
        n_evs.append(float(prof["num_events"]))
        is_tms.append(float(prof["is_team_athlete"]))
        r_sizes.append(float(prof["roster_size"]))
        has_cs.append(float(prof["has_coach"]))
        bios.append(float(prof["bio_richness_score"]))
        lngs.append(float(prof["num_languages"]))

        noc_info = noc_lookup.get(cc, {})
        dsz = float(noc_info.get("noc_delegation_size", defaults["noc_delegation_size"]))
        is_hosts.append(float(noc_info.get("is_host_country", 0.0)))
        delegs.append(dsz)
        log_delegs.append(float(np.log1p(dsz)))
        noc_sps.append(float(noc_info.get("noc_num_sports", defaults["noc_num_sports"])))
        noc_cpas.append(float(noc_info.get("noc_coach_per_athlete", defaults["noc_coach_per_athlete"])))
        noc_offs.append(float(noc_info.get("noc_tech_officials_count", 0.0)))
        continents.append(str(noc_info.get("continent", defaults["continent"])))

        ns_info = ns_lookup.get(f"{cc}::{sp}", {})
        ns_aths.append(float(ns_info.get("noc_sport_athletes", 1.0)))
        ns_cos.append(float(ns_info.get("noc_sport_coaches", 0.0)))
        ns_has_offs.append(float(ns_info.get("noc_sport_has_official", 0.0)))
        ns_shares.append(float(ns_info.get("noc_sport_field_share", defaults["noc_sport_field_share"])))

        sp_evs.append(float(sp_info.get("sport_num_events", defaults["sport_num_events"])))
        sp_apes.append(float(sp_info.get("sport_athletes_per_event", defaults["sport_athletes_per_event"])))
        sp_judged.append(float(sp_info.get("is_judged_sport", 0.0)))

    X = pd.DataFrame(
        {
            "stage_field_size": non_fin["stage_field_size"].to_numpy(dtype=float),
            "log_stage_field_size": non_fin["log_stage_field_size"].to_numpy(dtype=float),
            "start_order_pct": non_fin["start_order_pct"].to_numpy(dtype=float),
            "has_start_order": non_fin["has_start_order"].to_numpy(dtype=float),
            "age": ages,
            "age_minus_sport_median": age_devs,
            "num_events": n_evs,
            "is_team_athlete": is_tms,
            "roster_size": r_sizes,
            "has_coach": has_cs,
            "bio_richness_score": bios,
            "num_languages": lngs,
            "is_host_country": is_hosts,
            "noc_delegation_size": delegs,
            "log_noc_delegation_size": log_delegs,
            "noc_num_sports": noc_sps,
            "noc_coach_per_athlete": noc_cpas,
            "noc_tech_officials_count": noc_offs,
            "noc_sport_athletes": ns_aths,
            "noc_sport_coaches": ns_cos,
            "noc_sport_has_official": ns_has_offs,
            "noc_sport_field_share": ns_shares,
            "sport_num_events": sp_evs,
            "sport_athletes_per_event": sp_apes,
            "is_judged_sport": sp_judged,
            "stage_bucket": non_fin["stage_bucket"].astype(str).tolist(),
            "participant_type": part_types,
            "gender_label": non_fin["gender_label"].fillna("Mixed").astype(str).tolist(),
            "continent": continents,
            "discipline_name": discs,
            "country_code": ccs,
        }
    )

    X = X[ADV_NUMERIC_FEATURES + ADV_LOW_CARD_CATS + ADV_HIGH_CARD_CATS].reset_index(drop=True)
    overlap = set(X.columns) & set(EXCLUDED_ADV_LEAKAGE_COLS)
    assert not overlap, f"Zero-leakage violation in Task 4: {overlap}"

    y = non_fin["reached_final"].astype(int).reset_index(drop=True)
    event_groups = non_fin["event_code_str"].reset_index(drop=True)
    meta_df = pd.DataFrame(
        {
            "event_code": non_fin["event_code_str"],
            "event_name": non_fin["event_name"].fillna("").astype(str),
            "discipline_name": discs,
            "stage_bucket": non_fin["stage_bucket"].astype(str),
            "stage_raw": non_fin["stage_str"].astype(str),
            "participant_code": non_fin["participant_code_str"],
            "participant_name": non_fin["participant_name"].fillna("").astype(str),
            "participant_type": part_types,
            "country_code": ccs,
            "gender_label": non_fin["gender_label"].fillna("Mixed").astype(str),
            "reached_final": y.to_numpy(dtype=int),
            "stage_field_size": non_fin["stage_field_size"].to_numpy(dtype=float),
            "start_order_pct": non_fin["start_order_pct"].to_numpy(dtype=float),
            "has_start_order": non_fin["has_start_order"].to_numpy(dtype=float),
            "age": ages,
            "num_events": n_evs,
            "has_coach": has_cs,
        }
    ).reset_index(drop=True)
    return X, y, event_groups, meta_df, refs


def default_adv_params(family: str) -> dict[str, Any]:
    """Return baseline hyperparameters for Task 4 model families."""
    if family == "logreg":
        return {"C": 0.5, "max_iter": 1000}
    if family == "rf":
        return {"n_estimators": 220, "max_depth": 10, "min_samples_leaf": 5}
    if family == "lgbm":
        return {
            "n_estimators": 220,
            "learning_rate": 0.04,
            "num_leaves": 23,
            "min_child_samples": 20,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 2.0,
        }
    if family == "catboost":
        return {"iterations": 320, "learning_rate": 0.04, "depth": 5, "l2_leaf_reg": 5.0}
    raise ValueError(f"Unknown advancement model family '{family}'.")


def build_adv_pipeline(
    family: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a leak-free preprocessing + classifier pipeline for Task 4."""
    p = {**default_adv_params(family), **(params or {})}
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    low_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    hi_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("te", TargetEncoder(smooth="auto", cv=5, random_state=random_state)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("num", num_pipe, ADV_NUMERIC_FEATURES),
            ("low", low_pipe, ADV_LOW_CARD_CATS),
            ("hi", hi_pipe, ADV_HIGH_CARD_CATS),
        ],
        remainder="drop",
    )

    if family == "logreg":
        clf: Any = LogisticRegression(random_state=random_state, **p)
    elif family == "rf":
        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1, **p)
    elif family == "lgbm":
        clf = LGBMClassifier(random_state=random_state, verbosity=-1, n_jobs=1, **p)
    elif family == "catboost":
        clf = CatBoostClassifier(
            random_seed=random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=2,
            **p,
        )
    else:
        raise ValueError(f"Unknown advancement model family '{family}'.")
    return Pipeline([("prep", prep), ("clf", clf)])


def _build_adv_pipeline(family: str, random_state: int = 42) -> Pipeline:
    return build_adv_pipeline(family, None, random_state=random_state)


def evaluate_adv_cv(
    family: str,
    params: dict[str, Any] | None,
    X_tv: pd.DataFrame,
    y_tv: np.ndarray,
    g_tv: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run event-grouped StratifiedGroupKFold CV and return OOF probabilities + metrics."""
    pipe = build_adv_pipeline(family, params=params, random_state=random_state)
    inner = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y_tv), dtype=float)
    for tr_i, va_i in inner.split(X_tv, y_tv, g_tv):
        est = clone(pipe)
        est.fit(X_tv.iloc[tr_i], y_tv[tr_i])
        oof[va_i] = np.clip(est.predict_proba(X_tv.iloc[va_i])[:, 1], 1e-6, 1.0 - 1e-6)
    return oof, _eval_binary(y_tv, oof)


def _extract_adv_presets(meta_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Select 6 recognizable real Paris 2024 examples across sports & rounds."""
    targets = [
        ("KHELIF", "Boxing", "Semifinal", "Imane Khelif (ALG · Boxing SF)"),
        ("MARCHAND", "Swimming", "Semifinal", "Léon Marchand (FRA · Swim SF)"),
        ("SEDJATI", "Athletics", "Semifinal", "Djamel Sedjati (ALG · 800m SF)"),
        ("LYLES", "Athletics", "Semifinal", "Noah Lyles (USA · Sprint SF)"),
        ("RINER", "Judo", "Quarterfinal", "Teddy Riner (FRA · Judo QF)"),
        ("France", "Handball", "Quarterfinal", "France (FRA · Handball QF)"),
    ]
    presets: list[dict[str, Any]] = []
    used_idx: set[int] = set()

    for token, disc, stage_b, label in targets:
        sub = meta_df[
            (meta_df["discipline_name"] == disc)
            & (meta_df["participant_name"].str.upper().str.contains(token.upper(), na=False))
        ]
        if sub.empty:
            continue
        pref = sub[sub["stage_bucket"] == stage_b]
        pick = pref.iloc[0] if not pref.empty else sub.iloc[0]
        idx = int(pick.name)
        if idx in used_idx:
            continue
        used_idx.add(idx)
        presets.append(
            {
                "key": f"p_{len(presets) + 1}",
                "label": label,
                "participant_name": str(pick["participant_name"]),
                "country_code": str(pick["country_code"]),
                "discipline_name": str(pick["discipline_name"]),
                "stage_bucket": str(pick["stage_bucket"]),
                "participant_type": str(pick["participant_type"]),
                "gender_label": str(pick["gender_label"]),
                "stage_field_size": int(round(float(pick["stage_field_size"]))),
                "start_order_pct": float(round(float(pick["start_order_pct"]), 3)),
                "has_start_order": float(pick["has_start_order"]),
                "age": float(round(float(pick["age"]), 1)),
                "num_events": int(max(1, round(float(pick["num_events"])))),
                "has_coach": bool(float(pick["has_coach"]) >= 0.5),
                "actual_reached_final": int(pick["reached_final"]),
            }
        )

    # Graceful fallback if any recognizable preset wasn't found
    fallback_specs = [("Swimming", "Semifinal"), ("Athletics", "Heat / Qualification"), ("Judo", "Quarterfinal"), ("Boxing", "Semifinal"), ("Rowing", "Semifinal"), ("Fencing", "Round of 16")]
    for disc, stage_b in fallback_specs:
        if len(presets) >= 6:
            break
        sub = meta_df[(meta_df["discipline_name"] == disc) & (meta_df["stage_bucket"] == stage_b) & (~meta_df.index.isin(used_idx))]
        if sub.empty:
            continue
        pick = sub.iloc[0]
        used_idx.add(int(pick.name))
        nm = str(pick["participant_name"])[:20].strip()
        presets.append(
            {
                "key": f"p_{len(presets) + 1}",
                "label": f"{nm} ({pick['country_code']} · {disc})",
                "participant_name": str(pick["participant_name"]),
                "country_code": str(pick["country_code"]),
                "discipline_name": str(pick["discipline_name"]),
                "stage_bucket": str(pick["stage_bucket"]),
                "participant_type": str(pick["participant_type"]),
                "gender_label": str(pick["gender_label"]),
                "stage_field_size": int(round(float(pick["stage_field_size"]))),
                "start_order_pct": float(round(float(pick["start_order_pct"]), 3)),
                "has_start_order": float(pick["has_start_order"]),
                "age": float(round(float(pick["age"]), 1)),
                "num_events": int(max(1, round(float(pick["num_events"])))),
                "has_coach": bool(float(pick["has_coach"]) >= 0.5),
                "actual_reached_final": int(pick["reached_final"]),
            }
        )
    return presets


def fit_advancement_bundle(
    tables: dict[str, pd.DataFrame] | None = None,
    results_df: pd.DataFrame | None = None,
    family_params: dict[str, dict[str, Any]] | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Train & benchmark 4 classifiers with event-grouped Sealed Test & Platt calibration."""
    X, y, event_groups, meta_df, refs = build_advancement_dataset(tables, results_df)
    y_arr = y.to_numpy(dtype=int)
    fparams = family_params or {}

    # Outer split: 5-fold StratifiedGroupKFold grouped by event_code -> fold 0 is Sealed Test (~20%)
    outer = StratifiedGroupKFold(n_splits=5)
    train_val_idx, test_idx = next(outer.split(X, y_arr, event_groups))

    X_tv, y_tv, g_tv = X.iloc[train_val_idx].reset_index(drop=True), y_arr[train_val_idx], event_groups.iloc[train_val_idx].reset_index(drop=True)
    X_te, y_te = X.iloc[test_idx].reset_index(drop=True), y_arr[test_idx]

    bench_rows: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}

    for fam in ADV_FAMILIES:
        oof, metrics = evaluate_adv_cv(fam, fparams.get(fam), X_tv, y_tv, g_tv, n_splits=5, random_state=42)
        oof_map[fam] = oof
        bench_rows.append({"model_family": fam, **metrics})

    bench_rows.sort(key=lambda r: (-(r["pr_auc"] + r["roc_auc"]), r["brier_score"]))
    top2 = [bench_rows[0]["model_family"], bench_rows[1]["model_family"]]
    oof_blend = np.clip(0.60 * oof_map[top2[0]] + 0.40 * oof_map[top2[1]], 1e-6, 1.0 - 1e-6)
    blend_metrics = _eval_binary(y_tv, oof_blend)

    if blend_metrics["pr_auc"] >= bench_rows[0]["pr_auc"]:
        chosen_name = f"blend({top2[0]}+{top2[1]})"
        chosen_members = list(zip(top2, [0.60, 0.40]))
        chosen_oof = oof_blend
        chosen_cv_metrics = blend_metrics
    else:
        chosen_name = bench_rows[0]["model_family"]
        chosen_members = [(chosen_name, 1.0)]
        chosen_oof = oof_map[chosen_name]
        chosen_cv_metrics = bench_rows[0]

    # Fit Platt sigmoid calibrator on Train+Val OOF logits
    platt = LogisticRegression(C=10.0, max_iter=500)
    platt.fit(logit(np.clip(chosen_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1), y_tv)
    oof_platt = np.clip(platt.predict_proba(logit(np.clip(chosen_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    use_platt = brier_score_loss(y_tv, oof_platt) < brier_score_loss(y_tv, chosen_oof)
    calibrator = platt if use_platt else None
    cal_method = "platt_sigmoid" if use_platt else "none"

    # Evaluate Sealed Test (zero event overlap!)
    p_test_raw = np.zeros(len(y_te), dtype=float)
    fitted_tv_map: dict[str, Pipeline] = {}
    for fam, w in chosen_members:
        est = build_adv_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X_tv, y_tv)
        fitted_tv_map[fam] = est
        p_test_raw += w * np.clip(est.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    if calibrator is not None:
        p_test_cal = np.clip(calibrator.predict_proba(logit(np.clip(p_test_raw, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    else:
        p_test_cal = p_test_raw.copy()
    test_metrics = _eval_binary(y_te, p_test_cal)

    # Fit production estimator(s) on 100% of clean rows
    fitted_models: list[tuple[str, float, Pipeline]] = []
    for fam, w in chosen_members:
        est = build_adv_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X, y_arr)
        fitted_models.append((fam, float(w), est))

    # Lookup medians for UI defaults
    ss_med = meta_df.groupby(["discipline_name", "stage_bucket"])["stage_field_size"].median().to_dict()
    sport_stage_field_medians = {f"{sp}::{sb}": float(v) for (sp, sb), v in ss_med.items()}
    stage_base_rates = {sb: round(float(v), 4) for sb, v in meta_df.groupby("stage_bucket")["reached_final"].mean().to_dict().items()}
    valid_sports = sorted(meta_df["discipline_name"].unique().tolist())
    valid_stages = [s for s in STAGE_BUCKETS if s in set(meta_df["stage_bucket"].unique())]
    valid_genders = sorted(meta_df["gender_label"].unique().tolist())
    presets = _extract_adv_presets(meta_df)

    # Compact pre-Games reference subset needed for inference
    compact_refs = {
        "noc_lookup": refs["noc_lookup"],
        "sport_lookup": refs["sport_lookup"],
        "noc_sport_lookup": refs["noc_sport_lookup"],
        "defaults": refs["defaults"],
        "country_labels": refs["country_labels"],
    }

    metadata = {
        "chosen_model": chosen_name,
        "members": {f: w for f, w in chosen_members},
        "tuned_families": sorted(fparams.keys()),
        "calibration_method": cal_method,
        "cv_strategy": "StratifiedGroupKFold(5-fold grouped by event_code; outer fold 0 sealed test)",
        "n_rows": int(len(X)),
        "n_train_val": int(len(X_tv)),
        "n_test": int(len(X_te)),
        "n_events": int(event_groups.nunique()),
        "n_sports": int(len(valid_sports)),
        "n_features": int(X.shape[1]),
        "positive_rate": round(float(y_arr.mean()), 4),
        "cv_metrics_oof": {k: float(v) for k, v in chosen_cv_metrics.items() if isinstance(v, (int, float))},
        "test_metrics": test_metrics,
        "benchmark_rows": bench_rows,
        "stage_base_rates": stage_base_rates,
    }

    bundle = {
        "fitted_models": fitted_models,
        "calibrator": calibrator,
        "refs": compact_refs,
        "valid_sports": valid_sports,
        "valid_stages": valid_stages,
        "valid_genders": valid_genders,
        "sport_stage_field_medians": sport_stage_field_medians,
        "stage_base_rates": stage_base_rates,
        "presets": presets,
        "benchmark_df": pd.DataFrame(bench_rows),
        "metadata": metadata,
    }
    if not return_diagnostics:
        return bundle

    from src.ml.diagnostics import compute_tree_shap_summary

    shap_family = next((f for f, _ in chosen_members if f in ("catboost", "lgbm", "rf")), None)
    shap_df = pd.DataFrame()
    if shap_family and shap_family in fitted_tv_map:
        shap_df = compute_tree_shap_summary(fitted_tv_map[shap_family], X_te, max_samples=500, random_state=42)
    diagnostics = {
        "y_test": y_te,
        "p_test_raw": p_test_raw,
        "p_test_cal": p_test_cal,
        "shap_family": shap_family,
        "shap_df": shap_df,
    }
    return bundle, diagnostics


class RoadToFinalPredictor:
    """Interactive Road-to-Final / Advancement Predictor wrapper."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.fitted_models: list[tuple[str, float, Pipeline]] = bundle["fitted_models"]
        self.calibrator: LogisticRegression | None = bundle.get("calibrator")
        self.refs: dict[str, Any] = bundle["refs"]
        self.valid_sports: list[str] = list(bundle["valid_sports"])
        self.valid_stages: list[str] = list(bundle["valid_stages"])
        self.valid_genders: list[str] = list(bundle["valid_genders"])
        self.sport_stage_field_medians: dict[str, float] = bundle["sport_stage_field_medians"]
        self.stage_base_rates: dict[str, float] = bundle["stage_base_rates"]
        self.presets: list[dict[str, Any]] = list(bundle["presets"])
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_ADVANCEMENT_BUNDLE) -> "RoadToFinalPredictor":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def default_field_size(self, sport: str, stage_bucket: str) -> int:
        val = self.sport_stage_field_medians.get(f"{sport}::{stage_bucket}")
        if val is not None and np.isfinite(val):
            return max(2, int(round(val)))
        defaults_by_stage = {
            "Semifinal": 12,
            "Quarterfinal": 8,
            "Round of 16": 16,
            "Repechage / Playoff": 12,
            "Elimination Round": 32,
            "Pool / Preliminary": 16,
            "Heat / Qualification": 32,
        }
        return defaults_by_stage.get(stage_bucket, 16)

    def _build_row(self, inputs: dict[str, Any]) -> pd.DataFrame:
        sp = str(inputs.get("discipline_name", self.valid_sports[0]))
        cc = str(inputs.get("country_code", "ALG")).strip().upper()
        sb = str(inputs.get("stage_bucket", "Semifinal"))
        pt = str(inputs.get("participant_type", "Person"))
        gl = str(inputs.get("gender_label", "Women"))

        defaults = self.refs["defaults"]
        sp_info = self.refs["sport_lookup"].get(sp, {})
        noc_info = self.refs["noc_lookup"].get(cc, {})
        ns_info = self.refs["noc_sport_lookup"].get(f"{cc}::{sp}", {})

        sp_med_age = float(sp_info.get("sport_age_p50", defaults["age"]))
        age = float(inputs.get("age", sp_med_age))
        raw_fs = inputs.get("stage_field_size")
        field_sz = max(2.0, float(raw_fs) if raw_fs is not None else float(self.default_field_size(sp, sb)))
        start_pct = float(np.clip(inputs.get("start_order_pct", 0.5), 0.0, 1.0))
        has_so = float(inputs.get("has_start_order", 1.0))
        n_ev = max(1.0, float(inputs.get("num_events", 1)))
        is_tm = 1.0 if pt == "Team" else 0.0
        roster_sz = float(sp_info.get("sport_med_team_roster_size", 4.0)) if pt == "Team" else 1.0
        has_c = 1.0 if bool(inputs.get("has_coach", True)) else 0.0
        dsz = float(noc_info.get("noc_delegation_size", defaults["noc_delegation_size"]))

        row = {
            "stage_field_size": field_sz,
            "log_stage_field_size": float(np.log1p(field_sz)),
            "start_order_pct": start_pct,
            "has_start_order": has_so,
            "age": age,
            "age_minus_sport_median": age - sp_med_age,
            "num_events": n_ev,
            "is_team_athlete": is_tm,
            "roster_size": roster_sz,
            "has_coach": has_c,
            "bio_richness_score": float(inputs.get("bio_richness_score", 4.0)),
            "num_languages": float(inputs.get("num_languages", 2.0)),
            "is_host_country": float(noc_info.get("is_host_country", 0.0)),
            "noc_delegation_size": dsz,
            "log_noc_delegation_size": float(np.log1p(dsz)),
            "noc_num_sports": float(noc_info.get("noc_num_sports", defaults["noc_num_sports"])),
            "noc_coach_per_athlete": float(noc_info.get("noc_coach_per_athlete", defaults["noc_coach_per_athlete"])),
            "noc_tech_officials_count": float(noc_info.get("noc_tech_officials_count", 0.0)),
            "noc_sport_athletes": float(inputs.get("noc_sport_athletes", ns_info.get("noc_sport_athletes", 1.0))),
            "noc_sport_coaches": float(inputs.get("noc_sport_coaches", ns_info.get("noc_sport_coaches", 0.0))),
            "noc_sport_has_official": float(ns_info.get("noc_sport_has_official", 0.0)),
            "noc_sport_field_share": float(inputs.get("noc_sport_field_share", ns_info.get("noc_sport_field_share", defaults["noc_sport_field_share"]))),
            "sport_num_events": float(sp_info.get("sport_num_events", defaults["sport_num_events"])),
            "sport_athletes_per_event": float(sp_info.get("sport_athletes_per_event", defaults["sport_athletes_per_event"])),
            "is_judged_sport": float(sp_info.get("is_judged_sport", 0.0)),
            "stage_bucket": sb,
            "participant_type": pt,
            "gender_label": gl,
            "continent": str(noc_info.get("continent", defaults["continent"])),
            "discipline_name": sp,
            "country_code": cc,
        }
        return pd.DataFrame([row], columns=ADV_NUMERIC_FEATURES + ADV_LOW_CARD_CATS + ADV_HIGH_CARD_CATS)

    def _predict_df(self, df: pd.DataFrame) -> np.ndarray:
        p = np.zeros(len(df), dtype=float)
        for _, w, est in self.fitted_models:
            p += w * np.clip(np.asarray(est.predict_proba(df)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
        if self.calibrator is not None:
            p = np.asarray(self.calibrator.predict_proba(logit(np.clip(p, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], dtype=float)
        return np.clip(p, 0.0, 1.0)

    def predict_advancement(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Predict calibrated probability of advancing to the Final with plain-English drivers."""
        t0 = time.perf_counter()
        base_df = self._build_row(inputs)
        prob = float(self._predict_df(base_df)[0])
        pct = round(prob * 100.0, 1)
        sb = str(base_df.iloc[0]["stage_bucket"])
        base_rate_pct = round(float(self.stage_base_rates.get(sb, 0.34)) * 100.0, 1)

        if prob >= 0.65:
            verdict_tier = "Strong Contender"
            conf_label, conf_tone = "High chance", ""
            conf_desc = "Clear favorite compared with typical competitors in this round"
        elif prob >= 0.48:
            verdict_tier = "Likely to Advance"
            conf_label, conf_tone = "Moderate edge", ""
            conf_desc = "Better-than-average shot, though tight heats can still swing"
        elif prob >= 0.30:
            verdict_tier = "Toss-Up"
            conf_label, conf_tone = "Close call", "gold"
            conf_desc = "Near even odds — race day execution will likely decide it"
        else:
            verdict_tier = "Uphill Battle"
            conf_label, conf_tone = "Long shot", "warn"
            conf_desc = "Tough cut-off field from this stage for similar profiles"

        # One-shot batch marginal driver analysis in plain English
        fs_now = float(base_df.iloc[0]["stage_field_size"])
        ns_ath_now = float(base_df.iloc[0]["noc_sport_athletes"])
        ns_share_now = float(base_df.iloc[0]["noc_sport_field_share"])
        age_now = float(base_df.iloc[0]["age"])
        sp_info = self.refs["sport_lookup"].get(str(base_df.iloc[0]["discipline_name"]), {})
        sp_med_age = float(sp_info.get("sport_age_p50", 25.0))
        sp_total = max(float(sp_info.get("sport_num_athletes", 100.0)), 1.0)
        n_ev_now = float(base_df.iloc[0]["num_events"])
        has_c_now = bool(float(base_df.iloc[0]["has_coach"]) >= 0.5)

        cur_stage_idx = STAGE_BUCKETS.index(sb) if sb in STAGE_BUCKETS else 0
        next_stage = STAGE_BUCKETS[min(cur_stage_idx + 1, len(STAGE_BUCKETS) - 1)]
        prev_stage = STAGE_BUCKETS[max(cur_stage_idx - 1, 0)]

        experiments: list[tuple[str, dict[str, Any]]] = []
        if next_stage != sb:
            experiments.append((f"Advancing to {next_stage}", {"stage_bucket": next_stage, "stage_field_size": self.default_field_size(str(base_df.iloc[0]["discipline_name"]), next_stage)}))
        elif prev_stage != sb:
            experiments.append((f"Starting back in {prev_stage}", {"stage_bucket": prev_stage, "stage_field_size": self.default_field_size(str(base_df.iloc[0]["discipline_name"]), prev_stage)}))

        experiments.extend(
            [
                ("Smaller field (−25% rivals)", {"stage_field_size": max(2.0, fs_now * 0.75)}),
                ("Stronger country depth (+3 in sport)", {"noc_sport_athletes": ns_ath_now + 3.0, "noc_sport_field_share": (ns_ath_now + 3.0) / sp_total}),
                ("Entering 1 extra event", {"num_events": n_ev_now + 1.0}),
                ("Prime sport age" if abs(age_now - sp_med_age) >= 1.5 else "4 years older", {"age": sp_med_age if abs(age_now - sp_med_age) >= 1.5 else age_now + 4.0}),
                ("No registered coach" if has_c_now else "With registered coach", {"has_coach": not has_c_now}),
                ("Earlier start / draw position", {"start_order_pct": 0.15}),
            ]
        )

        batch_df = pd.concat([self._build_row({**inputs, **patch}) for _, patch in experiments], ignore_index=True)
        batch_probs = self._predict_df(batch_df)
        factors = [
            {
                "factor": lbl,
                "delta_pp": round(float((bp - prob) * 100.0), 1),
                "new_pct": round(float(bp * 100.0), 1),
            }
            for (lbl, _), bp in zip(experiments, batch_probs)
        ]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probability": prob,
            "pct": pct,
            "base_rate_pct": base_rate_pct,
            "verdict_tier": verdict_tier,
            "confidence_label": conf_label,
            "confidence_tone": conf_tone,
            "confidence_desc": conf_desc,
            "factors": factors,
            "latency_ms": round(latency_ms, 2),
            "input_row": base_df.iloc[0].to_dict(),
        }

    def plot_driver_factors(self, result: dict[str, Any], height: int = 265) -> go.Figure:
        """Horizontal plain-English impact bar chart (percentage points)."""
        factors = sorted(result.get("factors", []), key=lambda d: d["delta_pp"])
        labels = [f["factor"] for f in factors]
        vals = [f["delta_pp"] for f in factors]
        colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in vals]
        span = max(max(abs(v) for v in vals), 4.0) if vals else 4.0

        fig = go.Figure(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{v:+.1f} pp" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color="#0F172A", family=PLOTLY_FONT_FAMILY),
                hovertemplate="<b>%{y}</b><br>Chance shift: %{x:+.1f} percentage points<extra></extra>",
            )
        )
        fig.add_vline(x=0, line_width=1.1, line_color="#94A3B8")
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=12, r=56, t=14, b=36),
            xaxis=dict(
                title=dict(text="Change in Chance to Reach Final (percentage points)", font=dict(size=10.5, color="#475569")),
                range=[min(min(vals, default=0), 0) - span * 0.36, max(max(vals, default=0), 0) + span * 0.42],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=False,
                categoryorder="array",
                categoryarray=labels,
                tickfont=dict(size=10.5, color="#0F172A"),
                automargin=True,
            ),
        )
        return fig
