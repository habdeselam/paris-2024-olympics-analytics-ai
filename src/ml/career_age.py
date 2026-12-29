"""Task 8 (#9): Peak Age & Career Window Forecaster (Quantile Peak Age + Smooth Podium Curve)."""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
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
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import ROOT_DIR
from src.ml.features import build_pregames_reference_tables, load_ml_source_tables
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_CAREER_BUNDLE = MODELS_DIR / "peak_age_career_forecaster.joblib"

EXCLUDED_CAREER_LEAKAGE_COLS: tuple[str, ...] = (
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
)

ENG_A_NUM_COLS: list[str] = [
    "is_team_athlete",
    "num_events",
    "sport_num_events",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
    "sport_avg_session_min",
    "is_judged_sport",
]
ENG_A_CAT_COLS: list[str] = ["gender", "continent", "primary_discipline"]

ENG_B_NUM_COLS: list[str] = [
    "age",
    "age_minus_sport_p50",
    "age_minus_sport_p50_sq",
    "age_zscore_in_sport",
    "in_sport_prime_iqr",
    "is_team_athlete",
    "num_events",
    "has_coach",
    "noc_delegation_size",
    "log_noc_delegation_size",
    "noc_sport_field_share",
]
ENG_B_LOW_CATS: list[str] = ["gender", "continent"]
ENG_B_HI_CATS: list[str] = ["primary_discipline"]
CAREER_FAMILIES: tuple[str, ...] = ("logreg", "rf", "lgbm", "catboost")

CAREER_PRESETS: list[dict[str, Any]] = [
    {"key": "ca_nemour", "label": "Kaylia Nemour (17 · Gymnastics)", "name": "Kaylia Nemour", "sport": "Artistic Gymnastics", "age": 17.5, "gender": "Female", "country_code": "ALG", "num_events": 4, "is_team_athlete": False, "has_coach": True},
    {"key": "ca_brown", "label": "Sky Brown (16 · Skateboarding)", "name": "Sky Brown", "sport": "Skateboarding", "age": 16.0, "gender": "Female", "country_code": "GBR", "num_events": 1, "is_team_athlete": False, "has_coach": True},
    {"key": "ca_marchand", "label": "Léon Marchand (22 · Swimming)", "name": "Léon Marchand", "sport": "Swimming", "age": 22.0, "gender": "Male", "country_code": "FRA", "num_events": 6, "is_team_athlete": True, "has_coach": True},
    {"key": "ca_khelif", "label": "Imane Khelif (25 · Boxing)", "name": "Imane Khelif", "sport": "Boxing", "age": 25.0, "gender": "Female", "country_code": "ALG", "num_events": 1, "is_team_athlete": False, "has_coach": True},
    {"key": "ca_djokovic", "label": "Novak Djokovic (37 · Tennis)", "name": "Novak Djokovic", "sport": "Tennis", "age": 37.0, "gender": "Male", "country_code": "SRB", "num_events": 1, "is_team_athlete": False, "has_coach": True},
    {"key": "ca_equest", "label": "Veteran Rider (39 · Equestrian)", "name": "Veteran Rider", "sport": "Equestrian", "age": 39.0, "gender": "Male", "country_code": "GER", "num_events": 2, "is_team_athlete": True, "has_coach": True},
]


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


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
    }


def _compute_sport_age_stats(ath: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sp, grp in ath.groupby("primary_discipline"):
        ages_all = pd.to_numeric(grp["age"], errors="coerce").dropna()
        med_grp = grp[grp["is_medallist"].fillna(False).astype(bool)]
        ages_med = pd.to_numeric(med_grp["age"], errors="coerce").dropna()
        src = ages_med if len(ages_med) >= 5 else ages_all
        p25, p50, p75 = float(src.quantile(0.25)), float(src.median()), float(src.quantile(0.75))
        std = float(ages_all.std(ddof=1)) if len(ages_all) > 1 else 4.0
        out[str(sp)] = {
            "p25": round(p25, 2),
            "p50": round(p50, 2),
            "p75": round(p75, 2),
            "all_mean": round(float(ages_all.mean()), 2),
            "all_std": round(max(std, 1.5), 2),
            "med_count": int(len(ages_med)),
            "all_count": int(len(ages_all)),
        }
    return out


def build_career_datasets(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict[str, dict[str, float]], dict[str, Any]]:
    """Build Engine A (medallist quantile age) & Engine B (career trajectory) matrices."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].dropna(subset=["age", "primary_discipline"]).copy().reset_index(drop=True)
    refs = build_pregames_reference_tables(src)
    sport_age_stats = _compute_sport_age_stats(ath)

    noc_lk = refs["noc_lookup"]
    sp_lk = refs["sport_lookup"]
    ns_lk = refs["noc_sport_lookup"]
    defaults = refs["defaults"]

    # Build Engine B features (all 11,113 athletes)
    ages = pd.to_numeric(ath["age"], errors="coerce").to_numpy(dtype=float)
    sps = ath["primary_discipline"].astype(str).tolist()
    ccs = ath["country_code"].fillna("UNK").astype(str).str.upper().tolist()
    gens = ath["gender"].fillna("Female").astype(str).tolist()
    conts = [str(noc_lk.get(cc, {}).get("continent", defaults["continent"])) for cc in ccs]
    is_tm = ath["is_team_athlete"].fillna(False).astype(bool).astype(float).to_numpy()
    n_evs = pd.to_numeric(ath["num_events"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    has_c = ath["coach"].notna().astype(float).to_numpy()

    p50s = np.array([sport_age_stats[sp]["p50"] for sp in sps], dtype=float)
    p25s = np.array([sport_age_stats[sp]["p25"] for sp in sps], dtype=float)
    p75s = np.array([sport_age_stats[sp]["p75"] for sp in sps], dtype=float)
    means = np.array([sport_age_stats[sp]["all_mean"] for sp in sps], dtype=float)
    stds = np.array([sport_age_stats[sp]["all_std"] for sp in sps], dtype=float)

    delegs = np.array([float(noc_lk.get(cc, {}).get("noc_delegation_size", defaults["noc_delegation_size"])) for cc in ccs], dtype=float)
    ns_shares = np.array([float(ns_lk.get(f"{cc}::{sp}", {}).get("noc_sport_field_share", defaults["noc_sport_field_share"])) for cc, sp in zip(ccs, sps)], dtype=float)

    X_b = pd.DataFrame(
        {
            "age": ages,
            "age_minus_sport_p50": ages - p50s,
            "age_minus_sport_p50_sq": (ages - p50s) ** 2,
            "age_zscore_in_sport": (ages - means) / stds,
            "in_sport_prime_iqr": ((ages >= p25s) & (ages <= p75s)).astype(float),
            "is_team_athlete": is_tm,
            "num_events": n_evs,
            "has_coach": has_c,
            "noc_delegation_size": delegs,
            "log_noc_delegation_size": np.log1p(delegs),
            "noc_sport_field_share": ns_shares,
            "gender": gens,
            "continent": conts,
            "primary_discipline": sps,
        }
    )[ENG_B_NUM_COLS + ENG_B_LOW_CATS + ENG_B_HI_CATS].reset_index(drop=True)
    y_b = ath["is_medallist"].fillna(False).astype(bool).astype(int).reset_index(drop=True)

    # Engine A features (medallists only, predicting P25/P50/P75 age)
    med_mask = y_b == 1
    X_a = pd.DataFrame(
        {
            "is_team_athlete": is_tm[med_mask],
            "num_events": n_evs[med_mask],
            "sport_num_events": [float(sp_lk.get(sp, {}).get("sport_num_events", 5.0)) for sp in np.array(sps)[med_mask]],
            "sport_athletes_per_event": [float(sp_lk.get(sp, {}).get("sport_athletes_per_event", 20.0)) for sp in np.array(sps)[med_mask]],
            "sport_team_athlete_share": [float(sp_lk.get(sp, {}).get("sport_team_athlete_share", 0.3)) for sp in np.array(sps)[med_mask]],
            "sport_avg_session_min": [float(sp_lk.get(sp, {}).get("sport_avg_session_min", 60.0)) for sp in np.array(sps)[med_mask]],
            "is_judged_sport": [float(sp_lk.get(sp, {}).get("is_judged_sport", 0.0)) for sp in np.array(sps)[med_mask]],
            "gender": np.array(gens)[med_mask].tolist(),
            "continent": np.array(conts)[med_mask].tolist(),
            "primary_discipline": np.array(sps)[med_mask].tolist(),
        }
    )[ENG_A_NUM_COLS + ENG_A_CAT_COLS].reset_index(drop=True)
    y_a = pd.Series(ages[med_mask], dtype=float, name="medallist_age").reset_index(drop=True)

    assert not (set(X_a.columns) & set(EXCLUDED_CAREER_LEAKAGE_COLS))
    assert not (set(X_b.columns) & set(EXCLUDED_CAREER_LEAKAGE_COLS))
    return X_a, y_a, X_b, y_b, sport_age_stats, refs


def _build_quantile_pipe(alpha: float, random_state: int = 42) -> Pipeline:
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", num_pipe, ENG_A_NUM_COLS), ("cat", cat_pipe, ENG_A_CAT_COLS)], remainder="drop")
    reg = LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=12,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
    )
    return Pipeline([("prep", prep), ("reg", reg)])


def default_career_params(family: str) -> dict[str, Any]:
    if family == "logreg":
        return {"C": 0.5, "max_iter": 1000}
    if family == "rf":
        return {"n_estimators": 220, "max_depth": 10, "min_samples_leaf": 6}
    if family == "lgbm":
        return {"n_estimators": 200, "learning_rate": 0.035, "num_leaves": 19, "max_depth": 5, "min_child_samples": 20, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_lambda": 2.5}
    if family == "catboost":
        return {"iterations": 300, "learning_rate": 0.04, "depth": 5, "l2_leaf_reg": 5.0}
    raise ValueError(f"Unknown career model family '{family}'.")


def build_career_pipeline(family: str, params: dict[str, Any] | None = None, random_state: int = 42) -> Pipeline:
    p = {**default_career_params(family), **(params or {})}
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    low_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    hi_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("te", TargetEncoder(smooth="auto", cv=5, random_state=random_state))])
    prep = ColumnTransformer([("num", num_pipe, ENG_B_NUM_COLS), ("low", low_pipe, ENG_B_LOW_CATS), ("hi", hi_pipe, ENG_B_HI_CATS)], remainder="drop")
    if family == "logreg":
        clf: Any = LogisticRegression(random_state=random_state, **p)
    elif family == "rf":
        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1, **p)
    elif family == "lgbm":
        clf = LGBMClassifier(random_state=random_state, verbosity=-1, n_jobs=1, **p)
    elif family == "catboost":
        clf = CatBoostClassifier(random_seed=random_state, verbose=0, allow_writing_files=False, thread_count=2, **p)
    else:
        raise ValueError(f"Unknown career model family '{family}'.")
    return Pipeline([("prep", prep), ("clf", clf)])


def evaluate_career_cv(
    family: str,
    params: dict[str, Any] | None,
    X_tv: pd.DataFrame,
    y_tv: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    pipe = build_career_pipeline(family, params=params, random_state=random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y_tv), dtype=float)
    for tr_i, va_i in skf.split(X_tv, y_tv):
        est = clone(pipe)
        est.fit(X_tv.iloc[tr_i], y_tv[tr_i])
        oof[va_i] = np.clip(est.predict_proba(X_tv.iloc[va_i])[:, 1], 1e-6, 1.0 - 1e-6)
    return oof, _eval_binary(y_tv, oof)


def fit_career_age_bundle(
    tables: dict[str, pd.DataFrame] | None = None,
    family_params: dict[str, dict[str, Any]] | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Train Engine A (Q25/Q50/Q75 peak age) & Engine B (career trajectory classifier)."""
    X_a, y_a, X_b, y_b, sport_age_stats, refs = build_career_datasets(tables)
    fparams = family_params or {}

    # Engine A: 5-fold CV + 20% holdout for quantile peak age window
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_a, te_a = next(kf.split(X_a))
    Xa_tr, ya_tr = X_a.iloc[tr_a], y_a.to_numpy()[tr_a]
    Xa_te, ya_te = X_a.iloc[te_a], y_a.to_numpy()[te_a]
    q_preds_te = {}
    q_models: dict[str, Pipeline] = {}
    for key, q in (("q25", 0.25), ("q50", 0.50), ("q75", 0.75)):
        est_tv = _build_quantile_pipe(q, random_state=42)
        est_tv.fit(Xa_tr, ya_tr)
        q_preds_te[key] = est_tv.predict(Xa_te)
        est_full = _build_quantile_pipe(q, random_state=42)
        est_full.fit(X_a, y_a.to_numpy())
        q_models[key] = est_full
    q_lo = np.minimum(q_preds_te["q25"], q_preds_te["q50"])
    q_hi = np.maximum(q_preds_te["q75"], q_preds_te["q50"])
    iqr_cov = float(np.mean((ya_te >= q_lo) & (ya_te <= q_hi)))
    eng_a_metrics = {
        "median_mae_years": round(float(mean_absolute_error(ya_te, q_preds_te["q50"])), 3),
        "pinball_q25": round(_pinball_loss(ya_te, q_preds_te["q25"], 0.25), 3),
        "pinball_q50": round(_pinball_loss(ya_te, q_preds_te["q50"], 0.50), 3),
        "pinball_q75": round(_pinball_loss(ya_te, q_preds_te["q75"], 0.75), 3),
        "empirical_iqr_coverage": round(iqr_cov, 4),
    }

    # Engine B: 4-family benchmark + Platt + Sealed Test
    yb_arr = y_b.to_numpy(dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_i, te_i = next(sss.split(X_b, yb_arr))
    Xb_tv, yb_tv = X_b.iloc[tv_i].reset_index(drop=True), yb_arr[tv_i]
    Xb_te, yb_te = X_b.iloc[te_i].reset_index(drop=True), yb_arr[te_i]

    bench_rows: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}
    for fam in CAREER_FAMILIES:
        oof, m = evaluate_career_cv(fam, fparams.get(fam), Xb_tv, yb_tv)
        oof_map[fam] = oof
        bench_rows.append({"model_family": fam, **m})
    bench_rows.sort(key=lambda r: (-(r["pr_auc"] + r["roc_auc"]), r["brier_score"]))
    top2 = [bench_rows[0]["model_family"], bench_rows[1]["model_family"]]
    oof_blend = np.clip(0.60 * oof_map[top2[0]] + 0.40 * oof_map[top2[1]], 1e-6, 1.0 - 1e-6)
    blend_m = _eval_binary(yb_tv, oof_blend)

    if blend_m["pr_auc"] >= bench_rows[0]["pr_auc"]:
        chosen_name = f"blend({top2[0]}+{top2[1]})"
        chosen_members = list(zip(top2, [0.60, 0.40]))
        chosen_oof = oof_blend
        chosen_cv = blend_m
    else:
        chosen_name = bench_rows[0]["model_family"]
        chosen_members = [(chosen_name, 1.0)]
        chosen_oof = oof_map[chosen_name]
        chosen_cv = bench_rows[0]

    z_oof = logit(np.clip(chosen_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    platt = LogisticRegression(C=10.0, max_iter=500)
    platt.fit(z_oof, yb_tv)
    use_platt = brier_score_loss(yb_tv, platt.predict_proba(z_oof)[:, 1]) < brier_score_loss(yb_tv, chosen_oof)
    calibrator = platt if use_platt else None
    cal_method = "platt_sigmoid" if use_platt else "none"

    p_test_raw = np.zeros(len(yb_te), dtype=float)
    fitted_tv_map: dict[str, Pipeline] = {}
    for fam, w in chosen_members:
        est = build_career_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(Xb_tv, yb_tv)
        fitted_tv_map[fam] = est
        p_test_raw += w * np.clip(est.predict_proba(Xb_te)[:, 1], 1e-6, 1.0 - 1e-6)
    p_test_cal = (
        np.clip(calibrator.predict_proba(logit(np.clip(p_test_raw, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        if calibrator is not None
        else p_test_raw.copy()
    )
    test_metrics = _eval_binary(yb_te, p_test_cal)

    fitted_models: list[tuple[str, float, Pipeline]] = []
    for fam, w in chosen_members:
        est = build_career_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X_b, yb_arr)
        fitted_models.append((fam, float(w), est))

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
        "cv_strategy": "Engine A: KFold(5) Quantile LGBM on medallists | Engine B: StratifiedKFold(5) on 11,113 athletes",
        "n_medallists_engine_a": int(len(X_a)),
        "n_athletes_engine_b": int(len(X_b)),
        "engine_a_metrics": eng_a_metrics,
        "cv_metrics_oof": {k: float(v) for k, v in chosen_cv.items() if isinstance(v, (int, float))},
        "test_metrics": test_metrics,
        "benchmark_rows": bench_rows,
    }
    bundle = {
        "q_models": q_models,
        "fitted_models": fitted_models,
        "calibrator": calibrator,
        "sport_age_stats": sport_age_stats,
        "refs": compact_refs,
        "valid_sports": sorted(sport_age_stats.keys()),
        "valid_genders": ["Female", "Male"],
        "presets": list(CAREER_PRESETS),
        "benchmark_df": pd.DataFrame(bench_rows),
        "metadata": metadata,
    }
    if not return_diagnostics:
        return bundle

    from src.ml.diagnostics import compute_tree_shap_summary

    shap_fam = next((f for f in ("catboost", "lgbm", "rf") if f in fitted_tv_map), None)
    shap_df = compute_tree_shap_summary(fitted_tv_map[shap_fam], Xb_te, max_samples=500, random_state=42) if shap_fam else pd.DataFrame()
    return bundle, {
        "y_test": yb_te,
        "p_test_raw": p_test_raw,
        "p_test_cal": p_test_cal,
        "shap_family": shap_fam,
        "shap_df": shap_df,
    }


class PeakAgeCareerForecaster:
    """Interactive Peak Age Window & 8-Year Career Trajectory Forecaster."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.q_models: dict[str, Pipeline] = bundle["q_models"]
        self.fitted_models: list[tuple[str, float, Pipeline]] = bundle["fitted_models"]
        self.calibrator: LogisticRegression | None = bundle.get("calibrator")
        self.sport_age_stats: dict[str, dict[str, float]] = bundle["sport_age_stats"]
        self.refs: dict[str, Any] = bundle["refs"]
        self.valid_sports: list[str] = list(bundle["valid_sports"])
        self.valid_genders: list[str] = list(bundle["valid_genders"])
        self.presets: list[dict[str, Any]] = list(bundle.get("presets", CAREER_PRESETS))
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_CAREER_BUNDLE) -> "PeakAgeCareerForecaster":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def _predict_curve_probs(self, df: pd.DataFrame) -> np.ndarray:
        p = np.zeros(len(df), dtype=float)
        for _, w, est in self.fitted_models:
            p += w * np.clip(np.asarray(est.predict_proba(df)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
        if self.calibrator is not None:
            p = np.asarray(self.calibrator.predict_proba(logit(np.clip(p, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], dtype=float)
        return np.clip(p, 0.0, 1.0)

    def forecast_career(
        self,
        sport: str,
        current_age: float,
        gender: str = "Female",
        country_code: str = "ALG",
        num_events: int = 2,
        is_team_athlete: bool = False,
        has_coach: bool = True,
    ) -> dict[str, Any]:
        """Forecast sport prime window (P25–P75) & smooth career podium curve (2024–2032)."""
        t0 = time.perf_counter()
        sp = sport if sport in self.sport_age_stats else self.valid_sports[0]
        cc = str(country_code).strip().upper()
        cur_age = float(np.clip(current_age, 14.0, 55.0))
        sp_stats = self.sport_age_stats[sp]
        sp_i = self.refs["sport_lookup"].get(sp, {})
        noc_i = self.refs["noc_lookup"].get(cc, {})
        ns_i = self.refs["noc_sport_lookup"].get(f"{cc}::{sp}", {})
        defaults = self.refs["defaults"]

        row_a = pd.DataFrame(
            [
                {
                    "is_team_athlete": 1.0 if bool(is_team_athlete) else 0.0,
                    "num_events": float(num_events),
                    "sport_num_events": float(sp_i.get("sport_num_events", 5.0)),
                    "sport_athletes_per_event": float(sp_i.get("sport_athletes_per_event", 20.0)),
                    "sport_team_athlete_share": float(sp_i.get("sport_team_athlete_share", 0.3)),
                    "sport_avg_session_min": float(sp_i.get("sport_avg_session_min", 60.0)),
                    "is_judged_sport": float(sp_i.get("is_judged_sport", 0.0)),
                    "gender": str(gender),
                    "continent": str(noc_i.get("continent", defaults["continent"])),
                    "primary_discipline": sp,
                }
            ],
            columns=ENG_A_NUM_COLS + ENG_A_CAT_COLS,
        )
        p25 = float(self.q_models["q25"].predict(row_a)[0])
        p50 = float(self.q_models["q50"].predict(row_a)[0])
        p75 = float(self.q_models["q75"].predict(row_a)[0])
        prime_peak = round(float(0.6 * p50 + 0.4 * sp_stats["p50"]), 1)
        prime_low = round(min(float(0.6 * p25 + 0.4 * sp_stats["p25"]), prime_peak - 0.8), 1)
        prime_high = round(max(float(0.6 * p75 + 0.4 * sp_stats["p75"]), prime_peak + 0.8), 1)

        # Build smooth age grid spanning current_age - 2 .. current_age + 10
        start_a = max(14.0, round(cur_age - 2.0))
        end_a = min(56.0, max(start_a + 10.0, round(cur_age + 10.0)))
        age_grid = np.arange(start_a, end_a + 0.5, 1.0)
        key_ages = [cur_age, min(56.0, cur_age + 4.0), min(56.0, cur_age + 8.0)]
        all_eval_ages = np.array(sorted(set(age_grid.tolist() + key_ages)), dtype=float)

        dsz = float(noc_i.get("noc_delegation_size", defaults["noc_delegation_size"]))
        b_rows = [
            {
                "age": float(a),
                "age_minus_sport_p50": float(a - sp_stats["p50"]),
                "age_minus_sport_p50_sq": float((a - sp_stats["p50"]) ** 2),
                "age_zscore_in_sport": float((a - sp_stats["all_mean"]) / sp_stats["all_std"]),
                "in_sport_prime_iqr": 1.0 if (prime_low <= a <= prime_high) else 0.0,
                "is_team_athlete": 1.0 if bool(is_team_athlete) else 0.0,
                "num_events": float(num_events),
                "has_coach": 1.0 if bool(has_coach) else 0.0,
                "noc_delegation_size": dsz,
                "log_noc_delegation_size": float(np.log1p(dsz)),
                "noc_sport_field_share": float(ns_i.get("noc_sport_field_share", defaults["noc_sport_field_share"])),
                "gender": str(gender),
                "continent": str(noc_i.get("continent", defaults["continent"])),
                "primary_discipline": sp,
            }
            for a in all_eval_ages
        ]
        probs = self._predict_curve_probs(pd.DataFrame(b_rows, columns=ENG_B_NUM_COLS + ENG_B_LOW_CATS + ENG_B_HI_CATS))
        prob_by_age = {float(a): round(float(p * 100.0), 1) for a, p in zip(all_eval_ages, probs)}

        p_now = prob_by_age[float(key_ages[0])]
        p_2028 = prob_by_age[float(key_ages[1])]
        p_2032 = prob_by_age[float(key_ages[2])]

        games_opts = [
            ("Paris 2024 (Now)", cur_age, p_now),
            ("LA 2028 (+4 yrs)", key_ages[1], p_2028),
            ("Brisbane 2032 (+8 yrs)", key_ages[2], p_2032),
        ]
        best_game = max(games_opts, key=lambda t: (t[2], -abs(t[1] - prime_peak)))[0]

        if cur_age < prime_low - 2.0:
            phase, phase_tone = "Rising Prospect", "gold"
            phase_desc = f"About {prime_low - cur_age:.1f} years ahead of the sport's typical prime window"
        elif cur_age < prime_low:
            phase, phase_tone = "Entering Prime", ""
            phase_desc = "Approaching peak performance years heading into LA 2028"
        elif cur_age <= prime_high:
            phase, phase_tone = "In Peak Window", ""
            phase_desc = "Right inside the typical age band of Paris 2024 medallists"
        else:
            phase, phase_tone = "Experienced Contender", "warn"
            phase_desc = f"Above the typical peak window ({prime_low:.0f}–{prime_high:.0f} yrs) — veteran edge matters"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sport": sp,
            "country_code": cc,
            "current_age": round(cur_age, 1),
            "prime_low": prime_low,
            "prime_peak": prime_peak,
            "prime_high": prime_high,
            "career_phase": phase,
            "phase_tone": phase_tone,
            "phase_desc": phase_desc,
            "best_games": best_game,
            "prob_now": p_now,
            "prob_2028": p_2028,
            "prob_2032": p_2032,
            "curve_ages": [float(a) for a in all_eval_ages],
            "curve_probs": [round(float(p * 100.0), 1) for p in probs],
            "games_markers": [{"label": lbl, "age": float(a), "pct": float(v)} for lbl, a, v in games_opts],
            "latency_ms": round(latency_ms, 2),
        }

    def plot_career_trajectory(self, res: dict[str, Any], height: int = 275) -> go.Figure:
        """Smooth career contender curve with shaded Gold Prime Window & Games markers."""
        ages = res["curve_ages"]
        probs = res["curve_probs"]
        markers = res["games_markers"]
        mx = max(probs + [15.0])

        fig = go.Figure()
        fig.add_vrect(
            x0=res["prime_low"],
            x1=res["prime_high"],
            fillcolor="rgba(217, 119, 6, 0.12)",
            line_width=1,
            line_dash="dot",
            line_color="#D97706",
            annotation_text=f"Prime Window ({res['prime_low']:.0f}–{res['prime_high']:.0f})",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#92400E", family=PLOTLY_FONT_FAMILY),
        )
        fig.add_trace(
            go.Scatter(
                x=ages,
                y=probs,
                mode="lines",
                name="Estimated Podium Odds",
                line=dict(color="#0F766E", width=2.8, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(15, 118, 110, 0.08)",
                hovertemplate="Age %{x:.0f}<br>Estimated chance: %{y:.1f}%<extra></extra>",
            )
        )
        colors_m = ["#0F172A", "#0F766E", "#D97706"]
        for m, c in zip(markers, colors_m):
            short = m["label"].split(" (")[0]
            fig.add_trace(
                go.Scatter(
                    x=[m["age"]],
                    y=[m["pct"]],
                    mode="markers+text",
                    name=short,
                    marker=dict(size=10, color=c, line=dict(color="#FFFFFF", width=1.8)),
                    text=[f"{short}<br>{m['pct']:.1f}%"],
                    textposition="top center",
                    textfont=dict(size=9.5, color="#0F172A", family=PLOTLY_FONT_FAMILY),
                    hovertemplate=f"<b>{m['label']}</b><br>Age: {m['age']:.1f}<br>Chance: {m['pct']:.1f}%<extra></extra>",
                )
            )
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=48, r=24, t=30, b=40),
            xaxis=dict(title=dict(text="Athlete Age (years)", font=dict(size=10.5, color="#475569")), gridcolor="#EDF2F7", tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(title=dict(text="Estimated Podium Chance (%)", font=dict(size=10.5, color="#475569")), range=[0, min(100.0, mx * 1.48)], gridcolor="#EDF2F7", tickfont=dict(size=10, color="#64748B")),
            show_top_legend=False,
        )
        return fig
