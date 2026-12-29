"""Task 5: Symmetric Pairwise Match & Team Win Predictor A vs. B (zero-leakage)."""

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
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_PARQUET_DIR, ROOT_DIR
from src.ml.features import (
    BIO_RICHNESS_FIELDS,
    build_pregames_reference_tables,
    load_ml_source_tables,
)
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_MATCHUP_BUNDLE = MODELS_DIR / "match_win_model.joblib"

EXCLUDED_MATCHUP_LEAKAGE_COLS: tuple[str, ...] = (
    "result_WLT",
    "rank",
    "rank_num",
    "result",
    "qualification_mark",
    "result_IRM",
    "gold",
    "silver",
    "bronze",
    "total_medals",
    "medal_rank",
    "is_medallist",
    "best_rank",
    "gold_count",
    "silver_count",
    "bronze_count",
)

MATCHUP_STAGE_TIERS: list[str] = [
    "Early Round / Pool",
    "Round of 16",
    "Quarterfinal",
    "Semifinal",
    "Medal Match",
]

SIDE_PROFILE_FIELDS: list[str] = [
    "age",
    "age_abs_dev_sport",
    "num_events",
    "roster_size",
    "has_coach",
    "bio_richness_score",
    "num_languages",
    "is_host_country",
    "log_noc_delegation_size",
    "noc_num_sports",
    "noc_coach_per_athlete",
    "noc_tech_officials_count",
    "noc_sport_athletes",
    "log_noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_coaches",
    "noc_sport_has_official",
    "noc_sport_field_share",
    "noc_sport_specialization",
]

DIFF_FEATURES: list[str] = [f"diff_{col}" for col in SIDE_PROFILE_FIELDS]
MATCH_CONTEXT_CATS: list[str] = ["discipline_name", "stage_tier", "participant_type", "gender_label"]
MATCHUP_FAMILIES: tuple[str, ...] = ("logreg", "rf", "lgbm", "catboost")

FACTOR_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Depth in this sport",
        ["diff_noc_sport_athletes", "diff_log_noc_sport_athletes", "diff_noc_sport_teams", "diff_noc_sport_field_share", "diff_noc_sport_specialization"],
    ),
    (
        "Coaching & federation support",
        ["diff_has_coach", "diff_noc_coach_per_athlete", "diff_noc_sport_coaches", "diff_noc_tech_officials_count", "diff_noc_sport_has_official"],
    ),
    (
        "Overall delegation scale",
        ["diff_log_noc_delegation_size", "diff_noc_num_sports", "diff_bio_richness_score", "diff_num_languages"],
    ),
    (
        "Squad age & experience",
        ["diff_age", "diff_age_abs_dev_sport", "diff_num_events", "diff_roster_size"],
    ),
    (
        "Host-nation advantage",
        ["diff_is_host_country"],
    ),
]


def _classify_match_stage(stage_str: str) -> str:
    sl = str(stage_str or "").lower()
    if any(k in sl for k in ("gold medal", "bronze medal", "medal match", "final match", "big final")) or sl.strip() == "final":
        return "Medal Match"
    if any(k in sl for k in ("semi", "1/2")):
        return "Semifinal"
    if any(k in sl for k in ("quarter", "1/4")):
        return "Quarterfinal"
    if any(k in sl for k in ("round of 16", "1/8", "eighth", "table of 16")):
        return "Round of 16"
    return "Early Round / Pool"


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


def _eval_match(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    pp = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    preds = (pp >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(yt, pp)), 4),
        "pr_auc": round(float(average_precision_score(yt, pp)), 4),
        "accuracy": round(float(accuracy_score(yt, preds)), 4),
        "brier_score": round(float(brier_score_loss(yt, pp)), 4),
        "log_loss": round(float(log_loss(yt, pp, labels=[0, 1])), 4),
        "ece": round(_compute_ece(yt, pp), 4),
    }


def _build_side_raw_lookups(
    ath: pd.DataFrame, teams: pd.DataFrame
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    bio_score = np.zeros(len(ath), dtype=np.float64)
    for col in BIO_RICHNESS_FIELDS:
        if col in ath.columns:
            bio_score += ath[col].notna().to_numpy(dtype=np.float64)

    ath_lk: dict[str, dict[str, float]] = {}
    ages = pd.to_numeric(ath["age"], errors="coerce").to_numpy(dtype=float)
    n_evs = pd.to_numeric(ath["num_events"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    has_c = ath["coach"].notna().to_numpy(dtype=float)
    n_lng = pd.to_numeric(ath["num_languages"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    codes = ath["code"].astype(str).tolist()
    for i, c in enumerate(codes):
        ath_lk[c] = {
            "age": ages[i],
            "num_events": n_evs[i],
            "roster_size": 1.0,
            "has_coach": has_c[i],
            "bio_richness_score": float(bio_score[i]),
            "num_languages": n_lng[i],
        }

    team_lk: dict[str, dict[str, float]] = {}
    for row in teams.itertuples(index=False):
        tcode = str(getattr(row, "code", ""))
        members = _split_pipe(getattr(row, "athletes_codes", None))
        raw_n = getattr(row, "num_athletes", None)
        roster_sz = float(raw_n) if raw_n is not None and pd.notna(raw_n) else float(max(len(members), 1))
        raw_nc = getattr(row, "num_coaches", None)
        raw_co = getattr(row, "coaches", None)
        has_ct = 1.0 if ((pd.notna(raw_nc) and float(raw_nc) > 0) or (pd.notna(raw_co) and str(raw_co).strip() != "")) else 0.0
        mem_rows = [ath_lk[m] for m in members if m in ath_lk]
        if mem_rows:
            m_ages = [m["age"] for m in mem_rows if np.isfinite(m["age"])]
            team_lk[tcode] = {
                "age": float(np.mean(m_ages)) if m_ages else np.nan,
                "num_events": float(np.mean([m["num_events"] for m in mem_rows])),
                "roster_size": roster_sz,
                "has_coach": max(has_ct, float(np.mean([m["has_coach"] for m in mem_rows]))),
                "bio_richness_score": float(np.mean([m["bio_richness_score"] for m in mem_rows])),
                "num_languages": float(np.mean([m["num_languages"] for m in mem_rows])),
            }
        else:
            team_lk[tcode] = {
                "age": np.nan,
                "num_events": 1.0,
                "roster_size": roster_sz,
                "has_coach": has_ct,
                "bio_richness_score": 3.0,
                "num_languages": 1.0,
            }
    return ath_lk, team_lk


def _compose_side_profile(
    raw_part: dict[str, float],
    cc: str,
    sport: str,
    refs: dict[str, Any],
) -> dict[str, float]:
    defaults = refs["defaults"]
    sp_info = refs["sport_lookup"].get(sport, {})
    noc_info = refs["noc_lookup"].get(cc, {})
    ns_info = refs["noc_sport_lookup"].get(f"{cc}::{sport}", {})

    sp_med_age = float(sp_info.get("sport_age_p50", defaults["age"]))
    age_v = float(raw_part["age"]) if np.isfinite(raw_part["age"]) else sp_med_age
    dsz = max(1.0, float(noc_info.get("noc_delegation_size", defaults["noc_delegation_size"])))
    ns_ath = float(ns_info.get("noc_sport_athletes", 0.0))

    return {
        "age": age_v,
        "age_abs_dev_sport": abs(age_v - sp_med_age),
        "num_events": float(raw_part["num_events"]),
        "roster_size": float(raw_part["roster_size"]),
        "has_coach": float(raw_part["has_coach"]),
        "bio_richness_score": float(raw_part["bio_richness_score"]),
        "num_languages": float(raw_part["num_languages"]),
        "is_host_country": float(noc_info.get("is_host_country", 0.0)),
        "log_noc_delegation_size": float(np.log1p(dsz)),
        "noc_num_sports": float(noc_info.get("noc_num_sports", defaults["noc_num_sports"])),
        "noc_coach_per_athlete": float(noc_info.get("noc_coach_per_athlete", defaults["noc_coach_per_athlete"])),
        "noc_tech_officials_count": float(noc_info.get("noc_tech_officials_count", 0.0)),
        "noc_sport_athletes": ns_ath,
        "log_noc_sport_athletes": float(np.log1p(ns_ath)),
        "noc_sport_teams": float(ns_info.get("noc_sport_teams", 0.0)),
        "noc_sport_coaches": float(ns_info.get("noc_sport_coaches", 0.0)),
        "noc_sport_has_official": float(ns_info.get("noc_sport_has_official", 0.0)),
        "noc_sport_field_share": float(ns_info.get("noc_sport_field_share", 0.0)),
        "noc_sport_specialization": ns_ath / dsz,
    }


def _augment_mirror(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Double training rows with exact mirror (B, A) -> 1 - y by negating diff_* columns."""
    X_flip = X.copy()
    for col in DIFF_FEATURES:
        X_flip[col] = -X_flip[col].to_numpy(dtype=float)
    X_aug = pd.concat([X, X_flip], ignore_index=True)
    y_aug = np.concatenate([y, 1 - y])
    return X_aug, y_aug


def _predict_sym_raw(est: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Exact anti-symmetric wrapper: 0.5 * (p(A,B) + (1 - p(B,A)))."""
    X_flip = X.copy()
    for col in DIFF_FEATURES:
        X_flip[col] = -X_flip[col].to_numpy(dtype=float)
    p_ab = np.clip(np.asarray(est.predict_proba(X)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
    p_ba = np.clip(np.asarray(est.predict_proba(X_flip)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
    return np.clip(0.5 * (p_ab + (1.0 - p_ba)), 1e-6, 1.0 - 1e-6)


def build_matchup_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
    results_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any], dict[str, dict[str, Any]]]:
    """Build strictly pre-match anti-symmetric dataset across all exact 2-sided W/L matches."""
    src = tables if tables is not None else load_ml_source_tables()
    res = results_df.copy() if results_df is not None else pd.read_parquet(PROCESSED_PARQUET_DIR / "results.parquet")
    refs = build_pregames_reference_tables(src)
    ath_lk, team_lk = _build_side_raw_lookups(src["athletes"], src["teams"])

    wl = res[res["result_WLT"].isin(["W", "L"])].copy()
    wl["stage_str"] = wl["stage"].fillna("").astype(str)
    wl["participant_code_str"] = wl["participant_code"].astype(str)
    wl["cc_str"] = wl["participant_country_code"].fillna("UNK").astype(str).str.upper()

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    labels: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    noc_sp_accum: dict[str, list[dict[str, float]]] = {}

    for (disc, ev_code, st_code), grp in wl.groupby(["discipline_name", "event_code", "stage_code"], sort=True):
        if len(grp) != 2:
            continue
        wlt_set = set(grp["result_WLT"].tolist())
        if wlt_set != {"W", "L"}:
            continue

        r0, r1 = grp.iloc[0], grp.iloc[1]
        if rng.random() < 0.5:
            ra, rb = r0, r1
        else:
            ra, rb = r1, r0

        pt_a = str(ra["participant_type"])
        pt_b = str(rb["participant_type"])
        raw_a = (ath_lk if pt_a == "Person" else team_lk).get(str(ra["participant_code_str"])) or {
            "age": np.nan, "num_events": 1.0, "roster_size": 1.0, "has_coach": 0.5, "bio_richness_score": 3.0, "num_languages": 1.0,
        }
        raw_b = (ath_lk if pt_b == "Person" else team_lk).get(str(rb["participant_code_str"])) or {
            "age": np.nan, "num_events": 1.0, "roster_size": 1.0, "has_coach": 0.5, "bio_richness_score": 3.0, "num_languages": 1.0,
        }

        disc_s = str(disc)
        cc_a, cc_b = str(ra["cc_str"]), str(rb["cc_str"])
        prof_a = _compose_side_profile(raw_a, cc_a, disc_s, refs)
        prof_b = _compose_side_profile(raw_b, cc_b, disc_s, refs)

        noc_sp_accum.setdefault(f"{disc_s}::{cc_a}", []).append(prof_a)
        noc_sp_accum.setdefault(f"{disc_s}::{cc_b}", []).append(prof_b)

        stage_tier = _classify_match_stage(str(ra["stage_str"]))
        gender_lbl = str(ra["gender_label"]) if pd.notna(ra["gender_label"]) else "Mixed"

        feat_row: dict[str, Any] = {
            f"diff_{col}": float(prof_a[col] - prof_b[col]) for col in SIDE_PROFILE_FIELDS
        }
        feat_row["discipline_name"] = disc_s
        feat_row["stage_tier"] = stage_tier
        feat_row["participant_type"] = pt_a
        feat_row["gender_label"] = gender_lbl

        rows.append(feat_row)
        labels.append(1 if str(ra["result_WLT"]) == "W" else 0)
        meta_rows.append(
            {
                "discipline_name": disc_s,
                "event_code": str(ev_code),
                "stage_code": str(st_code),
                "stage_tier": stage_tier,
                "gender_label": gender_lbl,
                "participant_type": pt_a,
                "name_a": str(ra["participant_name"]),
                "noc_a": cc_a,
                "name_b": str(rb["participant_name"]),
                "noc_b": cc_b,
                "a_won": int(str(ra["result_WLT"]) == "W"),
            }
        )

    X = pd.DataFrame(rows)[DIFF_FEATURES + MATCH_CONTEXT_CATS].reset_index(drop=True)
    overlap = set(X.columns) & set(EXCLUDED_MATCHUP_LEAKAGE_COLS)
    assert not overlap, f"Zero-leakage violation in Task 5: {overlap}"

    y = pd.Series(labels, dtype=int, name="a_won").reset_index(drop=True)
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)

    # Build averaged pre-Games (sport, noc) profiles for interactive matchup simulation
    noc_sport_profiles: dict[str, dict[str, Any]] = {}
    for key, plist in noc_sp_accum.items():
        avg_prof = {col: float(np.mean([p[col] for p in plist])) for col in SIDE_PROFILE_FIELDS}
        noc_sport_profiles[key] = {**avg_prof, "competed_in_sport": True}

    return X, y, meta_df, refs, noc_sport_profiles


def default_match_params(family: str) -> dict[str, Any]:
    """Return baseline hyperparameters for Task 5 model families."""
    if family == "logreg":
        return {"C": 0.4, "max_iter": 1000, "fit_intercept": False}
    if family == "rf":
        return {"n_estimators": 220, "max_depth": 9, "min_samples_leaf": 8}
    if family == "lgbm":
        return {
            "n_estimators": 180,
            "learning_rate": 0.035,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 25,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 3.0,
        }
    if family == "catboost":
        return {"iterations": 280, "learning_rate": 0.035, "depth": 4, "l2_leaf_reg": 6.0}
    raise ValueError(f"Unknown matchup model family '{family}'.")


def build_match_pipeline(
    family: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a leak-free preprocessing + classifier pipeline for Task 5."""
    p = {**default_match_params(family), **(params or {})}
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [("num", num_pipe, DIFF_FEATURES), ("cat", cat_pipe, MATCH_CONTEXT_CATS)],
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
        raise ValueError(f"Unknown matchup model family '{family}'.")
    return Pipeline([("prep", prep), ("clf", clf)])


def _build_match_pipeline(family: str, random_state: int = 42) -> Pipeline:
    return build_match_pipeline(family, None, random_state=random_state)


def evaluate_match_cv(
    family: str,
    params: dict[str, Any] | None,
    X_tv: pd.DataFrame,
    y_tv: np.ndarray,
    strat_tv: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run mirrored symmetric StratifiedKFold CV over unique matches."""
    pipe = build_match_pipeline(family, params=params, random_state=random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y_tv), dtype=float)
    for tr_i, va_i in skf.split(X_tv, strat_tv):
        X_tr_aug, y_tr_aug = _augment_mirror(X_tv.iloc[tr_i], y_tv[tr_i])
        est = clone(pipe)
        est.fit(X_tr_aug, y_tr_aug)
        oof[va_i] = _predict_sym_raw(est, X_tv.iloc[va_i])
    return oof, _eval_match(y_tv, oof)


def _extract_match_presets(meta_df: pd.DataFrame, valid_sports: list[str]) -> list[dict[str, Any]]:
    candidates = [
        ("Boxing", "ALG", "CHN", "Medal Match", "Women", "Boxing: ALG vs CHN"),
        ("Basketball", "USA", "FRA", "Medal Match", "Men", "Basketball: USA vs FRA"),
        ("Judo", "FRA", "JPN", "Medal Match", "Men", "Judo: FRA vs JPN"),
        ("Tennis", "SRB", "ESP", "Medal Match", "Men", "Tennis: SRB vs ESP"),
        ("Football", "ESP", "FRA", "Medal Match", "Men", "Football: ESP vs FRA"),
        ("Fencing", "FRA", "KOR", "Medal Match", "Women", "Fencing: FRA vs KOR"),
    ]
    presets: list[dict[str, Any]] = []
    for sport, na, nb, st, gen, lbl in candidates:
        if sport not in valid_sports:
            continue
        presets.append(
            {
                "key": f"m_{len(presets) + 1}",
                "label": lbl,
                "sport": sport,
                "noc_a": na,
                "noc_b": nb,
                "stage_tier": st,
                "gender_label": gen,
            }
        )
    if len(presets) < 6:
        top_matches = meta_df[meta_df["noc_a"] != meta_df["noc_b"]].head(6)
        for row in top_matches.itertuples(index=False):
            if len(presets) >= 6:
                break
            presets.append(
                {
                    "key": f"m_{len(presets) + 1}",
                    "label": f"{row.discipline_name}: {row.noc_a} vs {row.noc_b}",
                    "sport": str(row.discipline_name),
                    "noc_a": str(row.noc_a),
                    "noc_b": str(row.noc_b),
                    "stage_tier": str(row.stage_tier),
                    "gender_label": str(row.gender_label),
                }
            )
    return presets


def fit_matchup_bundle(
    tables: dict[str, pd.DataFrame] | None = None,
    results_df: pd.DataFrame | None = None,
    family_params: dict[str, dict[str, Any]] | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Train & benchmark 4 symmetric pairwise classifiers with exact mirror augmentation."""
    X, y, meta_df, refs, noc_sport_profiles = build_matchup_dataset(tables, results_df)
    y_arr = y.to_numpy(dtype=int)
    fparams = family_params or {}

    strat_key = X["discipline_name"].astype(str)
    vc = strat_key.value_counts()
    rare = set(vc[vc < 5].index)
    strat_clean = strat_key.where(~strat_key.isin(rare), "OTHER")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, te_idx = next(sss.split(X, strat_clean))
    X_tv, y_tv = X.iloc[tv_idx].reset_index(drop=True), y_arr[tv_idx]
    X_te, y_te = X.iloc[te_idx].reset_index(drop=True), y_arr[te_idx]
    strat_tv = strat_clean.iloc[tv_idx].reset_index(drop=True)

    bench_rows: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}

    for fam in MATCHUP_FAMILIES:
        oof, metrics = evaluate_match_cv(fam, fparams.get(fam), X_tv, y_tv, strat_tv, n_splits=5, random_state=42)
        oof_map[fam] = oof
        bench_rows.append({"model_family": fam, **metrics})

    bench_rows.sort(key=lambda r: (-r["roc_auc"], r["brier_score"]))
    top2 = [bench_rows[0]["model_family"], bench_rows[1]["model_family"]]
    oof_blend = np.clip(0.60 * oof_map[top2[0]] + 0.40 * oof_map[top2[1]], 1e-6, 1.0 - 1e-6)
    blend_metrics = _eval_match(y_tv, oof_blend)

    if blend_metrics["roc_auc"] >= bench_rows[0]["roc_auc"]:
        chosen_name = f"blend({top2[0]}+{top2[1]})"
        chosen_members = list(zip(top2, [0.60, 0.40]))
        chosen_oof = oof_blend
        chosen_cv_metrics = blend_metrics
    else:
        chosen_name = bench_rows[0]["model_family"]
        chosen_members = [(chosen_name, 1.0)]
        chosen_oof = oof_map[chosen_name]
        chosen_cv_metrics = bench_rows[0]

    # Zero-intercept temperature scaling strictly preserves P(A,B) + P(B,A) == 1.0 and P(A,A) == 0.5
    z_oof = logit(np.clip(chosen_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    temp_cal = LogisticRegression(fit_intercept=False, C=10.0, max_iter=500)
    temp_cal.fit(z_oof, y_tv)
    temp_slope = float(max(0.1, float(temp_cal.coef_[0][0])))
    oof_cal = np.clip(temp_cal.predict_proba(z_oof)[:, 1], 1e-6, 1.0 - 1e-6)
    use_temp = brier_score_loss(y_tv, oof_cal) < brier_score_loss(y_tv, chosen_oof)
    cal_coef = temp_slope if use_temp else 1.0
    cal_method = "zero_intercept_temperature" if use_temp else "none"

    def _apply_temp(p_raw: np.ndarray) -> np.ndarray:
        if cal_coef == 1.0:
            return p_raw
        z = logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6)) * cal_coef
        return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)

    # Evaluate Sealed Test (20% held-out matches, exact symmetry!)
    X_tv_aug, y_tv_aug = _augment_mirror(X_tv, y_tv)
    p_test_raw = np.zeros(len(y_te), dtype=float)
    fitted_tv_map: dict[str, Pipeline] = {}
    for fam, w in chosen_members:
        est = build_match_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X_tv_aug, y_tv_aug)
        fitted_tv_map[fam] = est
        p_test_raw += w * _predict_sym_raw(est, X_te)
    p_test_cal = _apply_temp(p_test_raw)
    test_metrics = _eval_match(y_te, p_test_cal)

    # Fit production estimator(s) on 100% of matches (mirrored)
    X_all_aug, y_all_aug = _augment_mirror(X, y_arr)
    fitted_models: list[tuple[str, float, Pipeline]] = []
    for fam, w in chosen_members:
        est = build_match_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X_all_aug, y_all_aug)
        fitted_models.append((fam, float(w), est))

    valid_sports = sorted(X["discipline_name"].unique().tolist())
    sport_dominant_ptype = (
        X.groupby("discipline_name")["participant_type"]
        .agg(lambda s: str(s.mode().iloc[0]))
        .to_dict()
    )
    presets = _extract_match_presets(meta_df, valid_sports)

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
        "temperature_coef": round(cal_coef, 4),
        "symmetry_guaranteed": True,
        "cv_strategy": "StratifiedKFold(5-fold over unique matches + mirror augmentation inside train folds; 20% sealed test)",
        "n_matches": int(len(X)),
        "n_train_val": int(len(X_tv)),
        "n_test": int(len(X_te)),
        "n_sports": int(len(valid_sports)),
        "n_features": int(X.shape[1]),
        "cv_metrics_oof": {k: float(v) for k, v in chosen_cv_metrics.items() if isinstance(v, (int, float))},
        "test_metrics": test_metrics,
        "benchmark_rows": bench_rows,
    }

    bundle = {
        "fitted_models": fitted_models,
        "temperature_coef": cal_coef,
        "refs": compact_refs,
        "noc_sport_profiles": noc_sport_profiles,
        "sport_dominant_ptype": sport_dominant_ptype,
        "valid_sports": valid_sports,
        "valid_stages": list(MATCHUP_STAGE_TIERS),
        "valid_genders": ["Men", "Women", "Mixed"],
        "presets": presets,
        "benchmark_df": pd.DataFrame(bench_rows),
        "metadata": metadata,
    }
    if not return_diagnostics:
        return bundle

    from src.ml.diagnostics import compute_tree_shap_summary

    shap_family = next((f for f in ("catboost", "lgbm", "rf") if f in fitted_tv_map), None)
    shap_df = pd.DataFrame()
    if shap_family is not None:
        shap_df = compute_tree_shap_summary(fitted_tv_map[shap_family], X_te, max_samples=587, random_state=42)
    diagnostics = {
        "y_test": y_te,
        "p_test_raw": p_test_raw,
        "p_test_cal": p_test_cal,
        "shap_family": shap_family,
        "shap_df": shap_df,
    }
    return bundle, diagnostics


class MatchWinPredictor:
    """Exact anti-symmetric Head-to-Head Match & Team Win Predictor (P(A,B)+P(B,A)=1)."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.fitted_models: list[tuple[str, float, Pipeline]] = bundle["fitted_models"]
        self.temperature_coef: float = float(bundle.get("temperature_coef", 1.0))
        self.refs: dict[str, Any] = bundle["refs"]
        self.noc_sport_profiles: dict[str, dict[str, Any]] = bundle["noc_sport_profiles"]
        self.sport_dominant_ptype: dict[str, str] = bundle["sport_dominant_ptype"]
        self.valid_sports: list[str] = list(bundle["valid_sports"])
        self.valid_stages: list[str] = list(bundle["valid_stages"])
        self.valid_genders: list[str] = list(bundle["valid_genders"])
        self.presets: list[dict[str, Any]] = list(bundle["presets"])
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_MATCHUP_BUNDLE) -> "MatchWinPredictor":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def get_country_label(self, noc: str) -> str:
        cc = str(noc).strip().upper()
        info = self.refs["noc_lookup"].get(cc, {})
        nm = str(info.get("country", cc))
        if cc == "EOR":
            nm = "Refugee Olympic Team"
        elif nm == "UA Emirates":
            nm = "United Arab Emirates"
        return f"{nm} ({cc})"

    def get_side_profile(self, sport: str, noc: str, overrides: dict[str, Any] | None = None) -> dict[str, float]:
        cc = str(noc).strip().upper()
        cached = self.noc_sport_profiles.get(f"{sport}::{cc}")
        if cached is not None:
            prof = {k: float(cached[k]) for k in SIDE_PROFILE_FIELDS}
        else:
            sp_info = self.refs["sport_lookup"].get(sport, {})
            is_team = self.sport_dominant_ptype.get(sport, "Person") == "Team"
            raw_fb = {
                "age": float(sp_info.get("sport_age_p50", self.refs["defaults"]["age"])),
                "num_events": 1.0,
                "roster_size": float(sp_info.get("sport_med_team_roster_size", 4.0)) if is_team else 1.0,
                "has_coach": 0.8,
                "bio_richness_score": 3.5,
                "num_languages": 2.0,
            }
            prof = _compose_side_profile(raw_fb, cc, sport, self.refs)

        if overrides:
            sp_med_age = float(self.refs["sport_lookup"].get(sport, {}).get("sport_age_p50", 25.0))
            if overrides.get("age") is not None:
                prof["age"] = float(overrides["age"])
                prof["age_abs_dev_sport"] = abs(prof["age"] - sp_med_age)
            if overrides.get("num_events") is not None:
                prof["num_events"] = max(1.0, float(overrides["num_events"]))
        return prof

    def _predict_sym_df(self, X: pd.DataFrame) -> np.ndarray:
        p = np.zeros(len(X), dtype=float)
        for _, w, est in self.fitted_models:
            p += w * _predict_sym_raw(est, X)
        if self.temperature_coef != 1.0:
            z = logit(np.clip(p, 1e-6, 1.0 - 1e-6)) * self.temperature_coef
            p = 1.0 / (1.0 + np.exp(-z))
        return np.clip(p, 1e-6, 1.0 - 1e-6)

    def predict_matchup(
        self,
        sport: str,
        noc_a: str,
        noc_b: str,
        stage_tier: str = "Medal Match",
        gender_label: str = "Men",
        overrides_a: dict[str, Any] | None = None,
        overrides_b: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return exact symmetric win probabilities & grouped plain-English edge drivers."""
        t0 = time.perf_counter()
        sp = sport if sport in self.valid_sports else self.valid_sports[0]
        ca = str(noc_a).strip().upper()
        cb = str(noc_b).strip().upper()
        prof_a = self.get_side_profile(sp, ca, overrides_a)
        prof_b = self.get_side_profile(sp, cb, overrides_b)

        base_row: dict[str, Any] = {
            f"diff_{col}": float(prof_a[col] - prof_b[col]) for col in SIDE_PROFILE_FIELDS
        }
        base_row["discipline_name"] = sp
        base_row["stage_tier"] = stage_tier
        base_row["participant_type"] = self.sport_dominant_ptype.get(sp, "Person")
        base_row["gender_label"] = gender_label

        # Construct base + zeroed-group ablation rows in one single batch
        rows = [base_row]
        for _, cols in FACTOR_GROUPS:
            mod = dict(base_row)
            for c in cols:
                mod[c] = 0.0
            rows.append(mod)

        batch_df = pd.DataFrame(rows, columns=DIFF_FEATURES + MATCH_CONTEXT_CATS)
        probs = self._predict_sym_df(batch_df)
        prob_a = float(probs[0])
        prob_b = 1.0 - prob_a
        pct_a = round(prob_a * 100.0, 1)
        pct_b = round(100.0 - pct_a, 1)
        edge_pp = round(abs(pct_a - pct_b), 1)
        abs_edge = edge_pp
        if abs_edge >= 28.0:
            tightness = "Clear Favorite"
            conf_label, conf_tone = "Strong edge", ""
            conf_desc = "Clear gap in pre-match squad depth and federation support"
        elif abs_edge >= 14.0:
            tightness = "Moderate Edge"
            conf_label, conf_tone = "Moderate edge", ""
            conf_desc = "Notable advantage, though upsets happen in single-match knockouts"
        elif abs_edge >= 5.0:
            tightness = "Slight Edge"
            conf_label, conf_tone = "Close match", "gold"
            conf_desc = "Competitive pairing where small moments can flip the winner"
        else:
            tightness = "Coin Flip"
            conf_label, conf_tone = "Toss-up", "warn"
            conf_desc = "Nearly evenly matched teams on pre-match profiles"

        lbl_a = self.get_country_label(ca)
        lbl_b = self.get_country_label(cb)
        if abs(prob_a - prob_b) < 1e-4:
            fav_side, fav_name = "Even", "Even Matchup"
        elif prob_a > prob_b:
            fav_side, fav_name = "A", lbl_a
        else:
            fav_side, fav_name = "B", lbl_b

        edge_factors = []
        for idx, (label, _) in enumerate(FACTOR_GROUPS, start=1):
            delta = (prob_a - float(probs[idx])) * 100.0
            edge_factors.append({"factor": label, "delta_pp": round(float(delta), 1)})

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sport": sp,
            "stage_tier": stage_tier,
            "gender_label": gender_label,
            "noc_a": ca,
            "noc_b": cb,
            "label_a": lbl_a,
            "label_b": lbl_b,
            "prob_a": prob_a,
            "prob_b": prob_b,
            "pct_a": round(prob_a * 100.0, 1),
            "pct_b": round(prob_b * 100.0, 1),
            "favorite_side": fav_side,
            "favorite_name": fav_name,
            "edge_pp": round(abs_edge, 1),
            "tightness_label": tightness,
            "confidence_label": conf_label,
            "confidence_tone": conf_tone,
            "confidence_desc": conf_desc,
            "edge_factors": edge_factors,
            "profile_a": prof_a,
            "profile_b": prof_b,
            "latency_ms": round(latency_ms, 2),
        }

    def plot_matchup_factors(self, result: dict[str, Any], height: int = 255) -> go.Figure:
        """Diverging edge bar chart: Teal favors Side A, Gold favors Side B."""
        factors = sorted(result.get("edge_factors", []), key=lambda d: d["delta_pp"])
        labels = [f["factor"] for f in factors]
        vals = [f["delta_pp"] for f in factors]
        colors = ["#0F766E" if v >= 0 else "#D97706" for v in vals]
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
                hovertemplate="<b>%{y}</b><br>Win-chance swing (+ favors " + result["noc_a"] + ", − favors " + result["noc_b"] + "): %{x:+.1f} pp<extra></extra>",
            )
        )
        fig.add_vline(x=0, line_width=1.1, line_color="#94A3B8")
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=12, r=56, t=14, b=36),
            xaxis=dict(
                title=dict(text=f"← Favors {result['noc_b']}  |  Win-Chance Swing (pp)  |  Favors {result['noc_a']} →", font=dict(size=10.5, color="#475569")),
                range=[-span * 1.38, span * 1.38],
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
