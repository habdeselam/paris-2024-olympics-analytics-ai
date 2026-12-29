"""Task 7: Country Sport Investment Advisor (NOC x Sport podium ROI, country-grouped CV)."""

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
from src.ml.features import build_pregames_reference_tables, load_ml_source_tables
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_INVESTMENT_BUNDLE = MODELS_DIR / "sport_investment_advisor.joblib"

EXCLUDED_INV_LEAKAGE_COLS: tuple[str, ...] = (
    "won_medal_in_sport",
    "event_medals",
    "gold",
    "silver",
    "bronze",
    "total_medals",
    "medal_rank",
    "medals_per_athlete",
    "athletes_per_medal",
    "n_medallists",
    "is_medallist",
    "gold_count",
    "silver_count",
    "bronze_count",
    "best_rank",
)

INV_NUMERIC_FEATURES: list[str] = [
    "noc_sport_athletes",
    "log_noc_sport_athletes",
    "noc_sport_teams",
    "noc_sport_coaches",
    "noc_sport_has_official",
    "noc_sport_field_share",
    "noc_sport_specialization",
    "noc_sport_avg_age",
    "noc_sport_female_pct",
    "noc_sport_multi_event_pct",
    "noc_sport_has_coach_pct",
    "noc_sport_avg_events",
    "noc_delegation_size",
    "log_noc_delegation_size",
    "noc_num_sports",
    "noc_total_teams",
    "noc_total_coaches",
    "noc_coach_per_athlete",
    "noc_tech_officials_count",
    "is_host_country",
    "sport_num_events",
    "sport_num_athletes",
    "sport_athletes_per_event",
    "sport_team_athlete_share",
    "sport_comp_days",
    "is_judged_sport",
]

INV_LOW_CATS: list[str] = ["continent"]
INV_HI_CATS: list[str] = ["discipline_name"]
INV_FAMILIES: tuple[str, ...] = ("logreg", "rf", "lgbm", "catboost")


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 8) -> float:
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


def build_investment_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
    medals_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Build strictly pre-Games NOC x Sport matrix (NO country_code feature so levers generalize)."""
    src = tables if tables is not None else load_ml_source_tables()
    med = medals_df.copy() if medals_df is not None else pd.read_parquet(PROCESSED_PARQUET_DIR / "medals.parquet")
    ath = src["athletes"].copy()
    refs = build_pregames_reference_tables(src)

    noc_lk = refs["noc_lookup"]
    sp_lk = refs["sport_lookup"]
    ns_lk = refs["noc_sport_lookup"]
    defaults = refs["defaults"]

    ath_agg = ath.groupby(["country_code", "primary_discipline"], as_index=False).agg(
        noc_sport_athletes=("code", "size"),
        noc_sport_avg_age=("age", "mean"),
        noc_sport_female_pct=("gender", lambda s: float((s == "Female").mean() * 100.0)),
        noc_sport_multi_event_pct=("num_events", lambda s: float((s > 1).mean() * 100.0)),
        noc_sport_has_coach_pct=("coach", lambda s: float(s.notna().mean() * 100.0)),
        noc_sport_avg_events=("num_events", "mean"),
    )

    med_ns = (
        med.groupby(["country_code", "discipline"], as_index=False)
        .size()
        .rename(columns={"size": "event_medals", "discipline": "primary_discipline"})
    )
    df = ath_agg.merge(med_ns, on=["country_code", "primary_discipline"], how="left")
    df["event_medals"] = df["event_medals"].fillna(0).astype(int)
    df["won_medal_in_sport"] = (df["event_medals"] > 0).astype(int)

    rows: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        cc = str(r.country_code).upper()
        sp = str(r.primary_discipline)
        noc_i = noc_lk.get(cc, {})
        sp_i = sp_lk.get(sp, {})
        ns_i = ns_lk.get(f"{cc}::{sp}", {})

        ns_ath = float(r.noc_sport_athletes)
        dsz = max(1.0, float(noc_i.get("noc_delegation_size", defaults["noc_delegation_size"])))
        sp_ath = max(1.0, float(sp_i.get("sport_num_athletes", defaults["sport_num_athletes"])))

        rows.append(
            {
                "noc_sport_athletes": ns_ath,
                "log_noc_sport_athletes": float(np.log1p(ns_ath)),
                "noc_sport_teams": float(ns_i.get("noc_sport_teams", 0.0)),
                "noc_sport_coaches": float(ns_i.get("noc_sport_coaches", 0.0)),
                "noc_sport_has_official": float(ns_i.get("noc_sport_has_official", 0.0)),
                "noc_sport_field_share": ns_ath / sp_ath,
                "noc_sport_specialization": ns_ath / dsz,
                "noc_sport_avg_age": float(r.noc_sport_avg_age) if pd.notna(r.noc_sport_avg_age) else float(sp_i.get("sport_age_p50", 25.0)),
                "noc_sport_female_pct": float(r.noc_sport_female_pct),
                "noc_sport_multi_event_pct": float(r.noc_sport_multi_event_pct),
                "noc_sport_has_coach_pct": float(r.noc_sport_has_coach_pct),
                "noc_sport_avg_events": float(r.noc_sport_avg_events),
                "noc_delegation_size": dsz,
                "log_noc_delegation_size": float(np.log1p(dsz)),
                "noc_num_sports": float(noc_i.get("noc_num_sports", defaults["noc_num_sports"])),
                "noc_total_teams": float(noc_i.get("noc_total_teams", 0.0)),
                "noc_total_coaches": float(noc_i.get("noc_total_coaches", 0.0)),
                "noc_coach_per_athlete": float(noc_i.get("noc_coach_per_athlete", 0.0)),
                "noc_tech_officials_count": float(noc_i.get("noc_tech_officials_count", 0.0)),
                "is_host_country": float(noc_i.get("is_host_country", 0.0)),
                "sport_num_events": float(sp_i.get("sport_num_events", defaults["sport_num_events"])),
                "sport_num_athletes": sp_ath,
                "sport_athletes_per_event": float(sp_i.get("sport_athletes_per_event", defaults["sport_athletes_per_event"])),
                "sport_team_athlete_share": float(sp_i.get("sport_team_athlete_share", 0.3)),
                "sport_comp_days": float(sp_i.get("sport_comp_days", 5.0)),
                "is_judged_sport": float(sp_i.get("is_judged_sport", 0.0)),
                "continent": str(noc_i.get("continent", defaults["continent"])),
                "discipline_name": sp,
            }
        )

    X = pd.DataFrame(rows)[INV_NUMERIC_FEATURES + INV_LOW_CATS + INV_HI_CATS].reset_index(drop=True)
    overlap = set(X.columns) & set(EXCLUDED_INV_LEAKAGE_COLS)
    assert not overlap, f"Zero-leakage violation in Task 7: {overlap}"

    y = df["won_medal_in_sport"].astype(int).reset_index(drop=True)
    groups = df["country_code"].astype(str).str.upper().reset_index(drop=True)
    meta_df = df[["country_code", "primary_discipline", "noc_sport_athletes", "event_medals", "won_medal_in_sport"]].reset_index(drop=True)
    return X, y, groups, meta_df, refs


def default_inv_params(family: str) -> dict[str, Any]:
    if family == "logreg":
        return {"C": 0.5, "max_iter": 1000}
    if family == "rf":
        return {"n_estimators": 240, "max_depth": 9, "min_samples_leaf": 6}
    if family == "lgbm":
        return {
            "n_estimators": 180,
            "learning_rate": 0.035,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 18,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 3.0,
        }
    if family == "catboost":
        return {"iterations": 280, "learning_rate": 0.035, "depth": 5, "l2_leaf_reg": 5.0}
    raise ValueError(f"Unknown investment model family '{family}'.")


def build_inv_pipeline(
    family: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    p = {**default_inv_params(family), **(params or {})}
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    low_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    hi_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("te", TargetEncoder(smooth="auto", cv=5, random_state=random_state))])
    prep = ColumnTransformer(
        [("num", num_pipe, INV_NUMERIC_FEATURES), ("low", low_pipe, INV_LOW_CATS), ("hi", hi_pipe, INV_HI_CATS)],
        remainder="drop",
    )
    if family == "logreg":
        clf: Any = LogisticRegression(random_state=random_state, **p)
    elif family == "rf":
        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1, **p)
    elif family == "lgbm":
        clf = LGBMClassifier(random_state=random_state, verbosity=-1, n_jobs=1, **p)
    elif family == "catboost":
        clf = CatBoostClassifier(random_seed=random_state, verbose=0, allow_writing_files=False, thread_count=2, **p)
    else:
        raise ValueError(f"Unknown investment model family '{family}'.")
    return Pipeline([("prep", prep), ("clf", clf)])


def evaluate_inv_cv(
    family: str,
    params: dict[str, Any] | None,
    X_tv: pd.DataFrame,
    y_tv: np.ndarray,
    g_tv: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    pipe = build_inv_pipeline(family, params=params, random_state=random_state)
    inner = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y_tv), dtype=float)
    for tr_i, va_i in inner.split(X_tv, y_tv, g_tv):
        est = clone(pipe)
        est.fit(X_tv.iloc[tr_i], y_tv[tr_i])
        oof[va_i] = np.clip(est.predict_proba(X_tv.iloc[va_i])[:, 1], 1e-6, 1.0 - 1e-6)
    return oof, _eval_binary(y_tv, oof)


def fit_investment_bundle(
    tables: dict[str, pd.DataFrame] | None = None,
    medals_df: pd.DataFrame | None = None,
    family_params: dict[str, dict[str, Any]] | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Train country-grouped NOC x Sport podium ROI model + Platt + TreeSHAP."""
    X, y, groups, meta_df, refs = build_investment_dataset(tables, medals_df)
    y_arr = y.to_numpy(dtype=int)
    fparams = family_params or {}

    outer = StratifiedGroupKFold(n_splits=5)
    tv_idx, te_idx = next(outer.split(X, y_arr, groups))
    X_tv, y_tv, g_tv = X.iloc[tv_idx].reset_index(drop=True), y_arr[tv_idx], groups.iloc[tv_idx].reset_index(drop=True)
    X_te, y_te = X.iloc[te_idx].reset_index(drop=True), y_arr[te_idx]

    bench_rows: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}
    for fam in INV_FAMILIES:
        oof, m = evaluate_inv_cv(fam, fparams.get(fam), X_tv, y_tv, g_tv)
        oof_map[fam] = oof
        bench_rows.append({"model_family": fam, **m})

    bench_rows.sort(key=lambda r: (-(r["pr_auc"] + r["roc_auc"]), r["brier_score"]))
    top2 = [bench_rows[0]["model_family"], bench_rows[1]["model_family"]]
    oof_blend = np.clip(0.60 * oof_map[top2[0]] + 0.40 * oof_map[top2[1]], 1e-6, 1.0 - 1e-6)
    blend_m = _eval_binary(y_tv, oof_blend)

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

    platt = LogisticRegression(C=10.0, max_iter=500)
    z_oof = logit(np.clip(chosen_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    platt.fit(z_oof, y_tv)
    oof_cal = np.clip(platt.predict_proba(z_oof)[:, 1], 1e-6, 1.0 - 1e-6)
    use_platt = brier_score_loss(y_tv, oof_cal) < brier_score_loss(y_tv, chosen_oof)
    calibrator = platt if use_platt else None
    cal_method = "platt_sigmoid" if use_platt else "none"

    p_test_raw = np.zeros(len(y_te), dtype=float)
    fitted_tv_map: dict[str, Pipeline] = {}
    for fam, w in chosen_members:
        est = build_inv_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X_tv, y_tv)
        fitted_tv_map[fam] = est
        p_test_raw += w * np.clip(est.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    p_test_cal = (
        np.clip(calibrator.predict_proba(logit(np.clip(p_test_raw, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        if calibrator is not None
        else p_test_raw.copy()
    )
    test_metrics = _eval_binary(y_te, p_test_cal)

    fitted_models: list[tuple[str, float, Pipeline]] = []
    for fam, w in chosen_members:
        est = build_inv_pipeline(fam, params=fparams.get(fam), random_state=42)
        est.fit(X, y_arr)
        fitted_models.append((fam, float(w), est))

    # Build lookup of exact active (NOC, Sport) stats + actual 2024 medals for UI comparisons
    active_entries: dict[str, dict[str, Any]] = {}
    for i in range(len(meta_df)):
        cc = str(meta_df.iloc[i]["country_code"])
        sp = str(meta_df.iloc[i]["primary_discipline"])
        row_d = {col: float(X.iloc[i][col]) for col in INV_NUMERIC_FEATURES}
        active_entries[f"{cc}::{sp}"] = {
            **row_d,
            "actual_medals_2024": int(meta_df.iloc[i]["event_medals"]),
        }

    compact_refs = {
        "noc_lookup": refs["noc_lookup"],
        "sport_lookup": refs["sport_lookup"],
        "defaults": refs["defaults"],
        "country_labels": refs["country_labels"],
    }
    valid_sports = sorted(refs["sport_lookup"].keys())

    metadata = {
        "chosen_model": chosen_name,
        "members": {f: w for f, w in chosen_members},
        "tuned_families": sorted(fparams.keys()),
        "calibration_method": cal_method,
        "cv_strategy": "StratifiedGroupKFold(5-fold grouped by country_code; outer fold 0 unseen countries)",
        "n_rows": int(len(X)),
        "n_train_val": int(len(X_tv)),
        "n_test": int(len(X_te)),
        "n_nocs": int(groups.nunique()),
        "n_sports": int(len(valid_sports)),
        "positive_rate": round(float(y_arr.mean()), 4),
        "cv_metrics_oof": {k: float(v) for k, v in chosen_cv.items() if isinstance(v, (int, float))},
        "test_metrics": test_metrics,
        "benchmark_rows": bench_rows,
    }

    bundle = {
        "fitted_models": fitted_models,
        "calibrator": calibrator,
        "refs": compact_refs,
        "active_entries": active_entries,
        "valid_sports": valid_sports,
        "valid_nocs": sorted(refs["noc_lookup"].keys()),
        "benchmark_df": pd.DataFrame(bench_rows),
        "metadata": metadata,
    }
    if not return_diagnostics:
        return bundle

    from src.ml.diagnostics import compute_tree_shap_summary

    shap_fam = next((f for f in ("catboost", "lgbm", "rf") if f in fitted_tv_map), None)
    shap_df = compute_tree_shap_summary(fitted_tv_map[shap_fam], X_te, max_samples=500, random_state=42) if shap_fam else pd.DataFrame()
    return bundle, {
        "y_test": y_te,
        "p_test_raw": p_test_raw,
        "p_test_cal": p_test_cal,
        "shap_family": shap_fam,
        "shap_df": shap_df,
    }


class SportInvestmentAdvisor:
    """Counterfactual NOC x Sport ROI advisor ('Best Next Sport to Fund')."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.fitted_models: list[tuple[str, float, Pipeline]] = bundle["fitted_models"]
        self.calibrator: LogisticRegression | None = bundle.get("calibrator")
        self.refs: dict[str, Any] = bundle["refs"]
        self.active_entries: dict[str, dict[str, Any]] = bundle["active_entries"]
        self.valid_sports: list[str] = list(bundle["valid_sports"])
        self.valid_nocs: list[str] = list(bundle["valid_nocs"])
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_INVESTMENT_BUNDLE) -> "SportInvestmentAdvisor":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def _predict_df(self, df: pd.DataFrame) -> np.ndarray:
        p = np.zeros(len(df), dtype=float)
        for _, w, est in self.fitted_models:
            p += w * np.clip(np.asarray(est.predict_proba(df)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
        if self.calibrator is not None:
            p = np.asarray(self.calibrator.predict_proba(logit(np.clip(p, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1], dtype=float)
        return np.clip(p, 0.0, 1.0)

    def _build_entry_row(self, cc: str, sp: str, add_ath: float = 0.0, add_co: float = 0.0, add_tm: float = 0.0) -> tuple[dict[str, Any], bool, int]:
        noc_i = self.refs["noc_lookup"].get(cc, {})
        sp_i = self.refs["sport_lookup"].get(sp, {})
        defaults = self.refs["defaults"]
        key = f"{cc}::{sp}"
        cached = self.active_entries.get(key)
        is_active = cached is not None
        actual_medals = int(cached["actual_medals_2024"]) if cached else 0

        sp_ath = max(1.0, float(sp_i.get("sport_num_athletes", defaults["sport_num_athletes"])))
        base_dsz = max(1.0, float(noc_i.get("noc_delegation_size", defaults["noc_delegation_size"])))
        base_co = float(noc_i.get("noc_total_coaches", 0.0))
        base_tm = float(noc_i.get("noc_total_teams", 0.0))
        base_ns_sp = float(noc_i.get("noc_num_sports", 1.0))

        ns_ath = (float(cached["noc_sport_athletes"]) if cached else 0.0) + add_ath
        ns_co = (float(cached["noc_sport_coaches"]) if cached else 0.0) + add_co
        ns_tm = (float(cached["noc_sport_teams"]) if cached else 0.0) + add_tm
        new_dsz = max(1.0, base_dsz + add_ath)
        new_co = base_co + add_co
        new_tm = base_tm + add_tm
        new_n_sp = base_ns_sp + (1.0 if (not is_active and add_ath > 0) else 0.0)

        row = {
            "noc_sport_athletes": ns_ath,
            "log_noc_sport_athletes": float(np.log1p(ns_ath)),
            "noc_sport_teams": ns_tm,
            "noc_sport_coaches": ns_co,
            "noc_sport_has_official": float(cached["noc_sport_has_official"]) if cached else 0.0,
            "noc_sport_field_share": ns_ath / sp_ath,
            "noc_sport_specialization": ns_ath / new_dsz,
            "noc_sport_avg_age": float(cached["noc_sport_avg_age"]) if cached else float(sp_i.get("sport_age_p50", 25.0)),
            "noc_sport_female_pct": float(cached["noc_sport_female_pct"]) if cached else float(noc_i.get("noc_female_pct", 50.0)),
            "noc_sport_multi_event_pct": float(cached["noc_sport_multi_event_pct"]) if cached else 18.0,
            "noc_sport_has_coach_pct": min(100.0, float(cached["noc_sport_has_coach_pct"]) if cached else (100.0 if add_co > 0 else 50.0)),
            "noc_sport_avg_events": float(cached["noc_sport_avg_events"]) if cached else 1.2,
            "noc_delegation_size": new_dsz,
            "log_noc_delegation_size": float(np.log1p(new_dsz)),
            "noc_num_sports": new_n_sp,
            "noc_total_teams": new_tm,
            "noc_total_coaches": new_co,
            "noc_coach_per_athlete": new_co / new_dsz,
            "noc_tech_officials_count": float(noc_i.get("noc_tech_officials_count", 0.0)),
            "is_host_country": float(noc_i.get("is_host_country", 0.0)),
            "sport_num_events": float(sp_i.get("sport_num_events", defaults["sport_num_events"])),
            "sport_num_athletes": sp_ath,
            "sport_athletes_per_event": float(sp_i.get("sport_athletes_per_event", defaults["sport_athletes_per_event"])),
            "sport_team_athlete_share": float(sp_i.get("sport_team_athlete_share", 0.3)),
            "sport_comp_days": float(sp_i.get("sport_comp_days", 5.0)),
            "is_judged_sport": float(sp_i.get("is_judged_sport", 0.0)),
            "continent": str(noc_i.get("continent", defaults["continent"])),
            "discipline_name": sp,
        }
        return row, is_active, actual_medals

    def recommend_sports(
        self,
        noc: str,
        add_athletes: int = 3,
        add_coaches: int = 1,
        add_teams: int = 0,
        scope: str = "all",
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Rank sports by marginal medal-chance uplift under a funding package."""
        t0 = time.perf_counter()
        cc = str(noc).strip().upper()
        base_rows, fund_rows, meta_list = [], [], []

        for sp in self.valid_sports:
            b_row, is_active, act_m = self._build_entry_row(cc, sp, 0.0, 0.0, 0.0)
            if scope == "existing" and not is_active:
                continue
            if scope == "new_entry" and is_active:
                continue
            f_row, _, _ = self._build_entry_row(cc, sp, float(add_athletes), float(add_coaches), float(add_teams))
            base_rows.append(b_row)
            fund_rows.append(f_row)
            meta_list.append((sp, is_active, act_m, int(round(b_row["noc_sport_athletes"]))))

        if not base_rows:
            return {"noc": cc, "recommendations": [], "top_sport": "None", "latency_ms": 0.0}

        cols = INV_NUMERIC_FEATURES + INV_LOW_CATS + INV_HI_CATS
        p_base = self._predict_df(pd.DataFrame(base_rows, columns=cols))
        p_fund = self._predict_df(pd.DataFrame(fund_rows, columns=cols))

        recs: list[dict[str, Any]] = []
        for (sp, is_active, act_m, cur_ath), pb, pf in zip(meta_list, p_base, p_fund):
            b_pct = round(float(pb * 100.0), 1)
            f_pct = round(float(pf * 100.0), 1)
            uplift = round(f_pct - b_pct, 1)
            recs.append(
                {
                    "sport": sp,
                    "status": "Active" if is_active else "New Entry",
                    "current_athletes": cur_ath,
                    "actual_medals_2024": act_m,
                    "baseline_pct": b_pct,
                    "funded_pct": f_pct,
                    "uplift_pp": uplift,
                    "roi_per_athlete_pp": round(uplift / max(add_athletes, 1), 2),
                }
            )
        recs.sort(key=lambda r: (r["uplift_pp"], r["funded_pct"]), reverse=True)
        top_recs = recs[: max(1, int(top_k))]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        info = self.refs["noc_lookup"].get(cc, {})
        c_name = "Refugee Olympic Team" if cc == "EOR" else str(info.get("country", cc))
        return {
            "noc": cc,
            "country_label": f"{c_name} ({cc})",
            "add_athletes": int(add_athletes),
            "add_coaches": int(add_coaches),
            "add_teams": int(add_teams),
            "scope": scope,
            "recommendations": top_recs,
            "top_sport": top_recs[0]["sport"],
            "top_uplift_pp": top_recs[0]["uplift_pp"],
            "top_funded_pct": top_recs[0]["funded_pct"],
            "top_baseline_pct": top_recs[0]["baseline_pct"],
            "latency_ms": round(latency_ms, 2),
        }

    def plot_investment_roi(self, rec_result: dict[str, Any], height: int = 295) -> go.Figure:
        """Grouped horizontal bars comparing Baseline vs Funded medal chance for Top 8 sports."""
        recs = list(reversed(rec_result.get("recommendations", [])[:8]))
        if not recs:
            return go.Figure()
        labels = [r["sport"] for r in recs]
        base_v = [r["baseline_pct"] for r in recs]
        fund_v = [r["funded_pct"] for r in recs]
        mx = max(fund_v + base_v + [20.0])

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=labels,
                x=base_v,
                name="Current 2024 Chance",
                orientation="h",
                marker=dict(color="#94A3B8"),
                hovertemplate="<b>%{y}</b><br>Current: %{x:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                y=labels,
                x=fund_v,
                name="After Funding Package",
                orientation="h",
                marker=dict(color="#0F766E"),
                text=[f"{f:.1f}% ({u:+.1f} pts)" for f, u in zip(fund_v, [r["uplift_pp"] for r in recs])],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.8, color="#0F172A", family=PLOTLY_FONT_FAMILY),
                hovertemplate="<b>%{y}</b><br>Funded: %{x:.1f}%<extra></extra>",
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            barmode="group",
            margin=dict(l=12, r=86, t=34, b=36),
            xaxis=dict(
                title=dict(text="Estimated Chance to Win at Least 1 Medal (%)", font=dict(size=10.5, color="#475569")),
                range=[0, min(105.0, mx * 1.38)],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
            show_top_legend=True,
        )
        return fig
