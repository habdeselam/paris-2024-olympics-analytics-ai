"""Model training, CatBoost, calibrated ensembling, Mondrian conformal sets, and plots."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.ml.features import build_preprocessor
from src.ui.chart_theme import configure_matplotlib_theme

SUPPORTED_MODEL_FAMILIES: tuple[str, ...] = ("logreg", "rf", "xgb", "lgbm", "catboost")


class WeightedEnsembleClassifier(BaseEstimator, ClassifierMixin):
    """Pickleable soft-voting ensemble over heterogeneous fitted sklearn Pipelines."""

    def __init__(self, members: list[tuple[str, Pipeline]], weights: list[float]) -> None:
        self.members = members
        self.weights = weights
        self.classes_ = np.array([0, 1], dtype=int)

    def _normalized_weights(self) -> list[float]:
        total = float(sum(self.weights))
        if total <= 1e-12:
            return [1.0 / max(len(self.weights), 1)] * len(self.weights)
        return [float(w) / total for w in self.weights]

    def fit(self, X: pd.DataFrame, y: Any) -> "WeightedEnsembleClassifier":
        fitted: list[tuple[str, Pipeline]] = []
        for name, pipe in self.members:
            est = clone(pipe)
            est.fit(X, y)
            fitted.append((name, est))
        self.members_ = fitted
        self.weights_ = self._normalized_weights()
        self.classes_ = np.array([0, 1], dtype=int)
        return self

    def _active_members(self) -> tuple[list[tuple[str, Pipeline]], list[float]]:
        if hasattr(self, "members_"):
            return self.members_, self.weights_
        return self.members, self._normalized_weights()

    def predict_member_probas(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        members, _ = self._active_members()
        out: dict[str, np.ndarray] = {}
        for name, pipe in members:
            out[name] = np.asarray(pipe.predict_proba(X)[:, 1], dtype=float)
        return out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        members, weights = self._active_members()
        p1 = np.zeros(len(X), dtype=float)
        for (_, pipe), w in zip(members, weights):
            p1 += w * np.asarray(pipe.predict_proba(X)[:, 1], dtype=float)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def optimize_ensemble_weights(
    oof_probs_by_family: dict[str, np.ndarray],
    y_true: Any,
    min_weight: float = 0.05,
) -> dict[str, float]:
    """Find non-negative simplex weights minimizing LogLoss + 0.5 * Brier on OOF predictions."""
    names = list(oof_probs_by_family.keys())
    k = len(names)
    if k == 1:
        return {names[0]: 1.0}

    y_t = np.asarray(y_true, dtype=int)
    P = np.column_stack([np.clip(np.asarray(oof_probs_by_family[n], dtype=float), 1e-6, 1.0 - 1e-6) for n in names])

    def _objective(w: np.ndarray) -> float:
        blend = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_t, blend, labels=[0, 1]) + 0.5 * brier_score_loss(y_t, blend))

    init = np.ones(k, dtype=float) / k
    bounds = [(min_weight, 1.0)] * k
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(_objective, init, method="SLSQP", bounds=bounds, constraints=constraints)
    w_opt = np.clip(res.x if res.success else init, 0.0, 1.0)
    w_opt = w_opt / float(np.sum(w_opt))
    return {n: round(float(v), 5) for n, v in zip(names, w_opt)}


def fit_mondrian_conformal(
    y_cal: Any,
    p_cal: Any,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Class-conditional (Mondrian) split conformal quantiles on the held-out Cal split."""
    y_c = np.asarray(y_cal, dtype=int)
    p_c = np.clip(np.asarray(p_cal, dtype=float), 1e-6, 1.0 - 1e-6)

    def _quantile(scores: np.ndarray) -> float:
        n = len(scores)
        if n == 0:
            return 0.95
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    scores_0 = p_c[y_c == 0]  # nonconformity for class 0 is 1 - (1 - p) = p
    scores_1 = 1.0 - p_c[y_c == 1]  # nonconformity for class 1 is 1 - p
    q0 = _quantile(scores_0)
    q1 = _quantile(scores_1)

    covered = 0
    for yi, pi in zip(y_c, p_c):
        pred_set = []
        if pi <= q0:
            pred_set.append(0)
        if (1.0 - pi) <= q1:
            pred_set.append(1)
        if yi in pred_set:
            covered += 1

    return {
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 4),
        "empirical_cal_coverage": round(covered / max(len(y_c), 1), 5),
        "q0_max_prob_non_medal": round(q0, 5),
        "q1_max_nonconf_medal": round(q1, 5),
        "medal_min_prob": round(max(0.0, 1.0 - q1), 5),
        "n_cal": int(len(y_c)),
    }


def predict_conformal_set(prob: float, conformal_cfg: dict[str, float] | None) -> dict[str, Any]:
    """Return finite-sample class-conditional conformal prediction set for a single probability."""
    if not conformal_cfg:
        return {"set": [0, 1], "label": "Uncertain (No Conformal)", "tier": "uncertain"}

    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    q0 = float(conformal_cfg["q0_max_prob_non_medal"])
    q1 = float(conformal_cfg["q1_max_nonconf_medal"])
    pset: list[int] = []
    if p <= q0:
        pset.append(0)
    if (1.0 - p) <= q1:
        pset.append(1)
    if not pset:
        # Empty set fallback: assign most plausible single class
        pset = [1] if p >= 0.5 else [0]

    if pset == [1]:
        return {"set": pset, "label": "Confident Medallist", "tier": "medallist"}
    if pset == [0]:
        return {"set": pset, "label": "Confident Non-Medallist", "tier": "non_medallist"}
    return {"set": pset, "label": "Uncertain / Toss-Up", "tier": "uncertain"}


def create_data_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = 0.16,
    cal_size: float = 0.16,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create deterministic 3-way stratified split: 68% Train / 16% Cal / 16% Sealed Test."""
    idx = np.arange(len(y))
    rem_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=random_state
    )
    rel_cal = cal_size / (1.0 - test_size)
    train_idx, cal_idx = train_test_split(
        rem_idx, test_size=rel_cal, stratify=y.iloc[rem_idx], random_state=random_state
    )
    return {
        "train_idx": train_idx,
        "cal_idx": cal_idx,
        "test_idx": test_idx,
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "y_train": y.iloc[train_idx].reset_index(drop=True),
        "groups_train": groups.iloc[train_idx].reset_index(drop=True),
        "X_cal": X.iloc[cal_idx].reset_index(drop=True),
        "y_cal": y.iloc[cal_idx].reset_index(drop=True),
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_test": y.iloc[test_idx].reset_index(drop=True),
    }


def default_model_params(model_family: str) -> dict[str, Any]:
    """Return sensible regularized baseline hyperparameters for each model family."""
    if model_family == "logreg":
        return {"C": 0.5, "max_iter": 1000, "solver": "lbfgs"}
    if model_family == "rf":
        return {
            "n_estimators": 350,
            "max_depth": 14,
            "min_samples_leaf": 6,
            "max_features": "sqrt",
        }
    if model_family == "xgb":
        return {
            "n_estimators": 350,
            "learning_rate": 0.04,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
    if model_family == "lgbm":
        return {
            "n_estimators": 350,
            "learning_rate": 0.04,
            "num_leaves": 23,
            "max_depth": 6,
            "min_child_samples": 25,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
    if model_family == "catboost":
        return {
            "iterations": 450,
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 3.0,
        }
    raise ValueError(
        f"Unsupported model_family '{model_family}'. Expected one of {SUPPORTED_MODEL_FAMILIES}."
    )


def build_model_pipeline(
    model_family: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Assemble fold-safe preprocessor + estimator inside one sklearn Pipeline."""
    cfg = default_model_params(model_family)
    if params:
        cfg.update(params)

    if model_family == "logreg":
        estimator: Any = LogisticRegression(**cfg, random_state=random_state)
    elif model_family == "rf":
        estimator = RandomForestClassifier(**cfg, random_state=random_state, n_jobs=-1)
    elif model_family == "xgb":
        estimator = XGBClassifier(
            **cfg,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_family == "lgbm":
        estimator = LGBMClassifier(
            **cfg,
            objective="binary",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
    elif model_family == "catboost":
        estimator = CatBoostClassifier(
            **cfg,
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=random_state,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        )
    else:
        raise ValueError(f"Unsupported model_family '{model_family}'.")

    prep = build_preprocessor(scale_numeric=(model_family == "logreg"))
    return Pipeline([("prep", prep), ("model", estimator)])


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return float(ece)


def _precision_lift_at_frac(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> tuple[float, float]:
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-y_prob)
    prec = float(np.mean(y_true[order[:k]]))
    base = float(np.mean(y_true))
    lift = prec / base if base > 1e-12 else 0.0
    return prec, lift


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thr: float = 0.15,
    max_thr: float = 0.70,
) -> tuple[float, float]:
    """Find operating threshold maximizing F1 within a stable probability band."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(min_thr, max_thr, 111):
        preds = (y_p >= thr).astype(int)
        score = float(f1_score(y_t, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4), round(best_f1, 4)


def evaluate_binary_predictions(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute imbalanced-aware ranking, calibration, and thresholded metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_p >= threshold).astype(int)

    p10, l10 = _precision_lift_at_frac(y_t, y_p, 0.10)
    p20, l20 = _precision_lift_at_frac(y_t, y_p, 0.20)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    return {
        "pr_auc": float(average_precision_score(y_t, y_p)),
        "roc_auc": float(roc_auc_score(y_t, y_p)),
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "log_loss": float(log_loss(y_t, y_p, labels=[0, 1])),
        "ece": compute_ece(y_t, y_p, n_bins=10),
        "precision_at_10pct": p10,
        "lift_at_10pct": l10,
        "precision_at_20pct": p20,
        "lift_at_20pct": l20,
        "threshold": float(threshold),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "accuracy": float(np.mean(y_pred == y_t)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "positive_rate_pred": float(np.mean(y_pred)),
        "base_rate": float(np.mean(y_t)),
    }


def cross_validate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    fold_callback: Callable[[int, dict[str, float], float], None] | None = None,
) -> dict[str, Any]:
    """Run leak-free StratifiedKFold CV (n_jobs=1 outer loop to avoid Windows contention)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
        est = clone(pipeline)
        est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        probs = est.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_prob[va_idx] = probs
        _, fold_f1_opt = find_optimal_f1_threshold(y_train.iloc[va_idx], probs)
        m = evaluate_binary_predictions(y_train.iloc[va_idx], probs, threshold=0.5)
        m["f1_opt"] = fold_f1_opt
        fold_metrics.append(m)
        if fold_callback is not None:
            running_pr = float(np.mean([fm["pr_auc"] for fm in fold_metrics]))
            fold_callback(fold_idx, m, running_pr)

    summary: dict[str, float] = {}
    for key in ("pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "f1_opt", "lift_at_10pct", "precision_at_10pct"):
        vals = [fm[key] for fm in fold_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    oof_thr, oof_f1 = find_optimal_f1_threshold(y_train, oof_prob)
    oof_metrics = evaluate_binary_predictions(y_train, oof_prob, threshold=oof_thr)
    oof_metrics["f1_opt"] = oof_f1
    return {
        "summary": summary,
        "oof_metrics": oof_metrics,
        "oof_prob": oof_prob,
        "fold_metrics": fold_metrics,
    }


def audit_group_generalization(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate generalization to unseen (NOC × Sport × Gender) team cohorts."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_prob = np.zeros(len(y_train), dtype=float)
    fold_pr: list[float] = []
    fold_roc: list[float] = []
    for tr_idx, va_idx in sgkf.split(X_train, y_train, groups_train):
        est = clone(pipeline)
        est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        probs = est.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_prob[va_idx] = probs
        fold_pr.append(float(average_precision_score(y_train.iloc[va_idx], probs)))
        fold_roc.append(float(roc_auc_score(y_train.iloc[va_idx], probs)))

    oof_metrics = evaluate_binary_predictions(y_train, oof_prob, threshold=0.5)
    return {
        "pr_auc_mean": float(np.mean(fold_pr)),
        "pr_auc_std": float(np.std(fold_pr, ddof=1)),
        "roc_auc_mean": float(np.mean(fold_roc)),
        "roc_auc_std": float(np.std(fold_roc, ddof=1)),
        "brier_score": float(oof_metrics["brier_score"]),
        "log_loss": float(oof_metrics["log_loss"]),
        "ece": float(oof_metrics["ece"]),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


class PostHocCalibratedModel(BaseEstimator, ClassifierMixin):
    """Explicit, monotonic post-hoc calibrator immune to sklearn FrozenEstimator quirks."""

    def __init__(self, base_model: Any, method: str, calibrator: Any) -> None:
        self.base_model = base_model
        self.method = method
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1], dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_raw = np.clip(np.asarray(self.base_model.predict_proba(X)[:, 1], dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "sigmoid":
            p_cal = np.asarray(self.calibrator.predict_proba(_logit(p_raw))[:, 1], dtype=float)
        elif self.method == "isotonic":
            p_cal = np.asarray(self.calibrator.predict(p_raw), dtype=float)
        else:
            p_cal = p_raw
        p_cal = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_cal, p_cal])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def fit_calibrated_model(
    base_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    random_state: int = 42,
    already_fitted: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Fit base model on Train, select calibration via inner CV on Cal, pick threshold & conformal."""
    if not already_fitted:
        base_pipeline.fit(X_train, y_train)
    p_cal_raw = np.clip(base_pipeline.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
    y_cal_arr = np.asarray(y_cal, dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_sig = np.zeros(len(y_cal_arr), dtype=float)
    oof_iso = np.zeros(len(y_cal_arr), dtype=float)
    for tr_i, va_i in skf.split(p_cal_raw.reshape(-1, 1), y_cal_arr):
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(_logit(p_cal_raw[tr_i]), y_cal_arr[tr_i])
        oof_sig[va_i] = lr.predict_proba(_logit(p_cal_raw[va_i]))[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
        iso.fit(p_cal_raw[tr_i], y_cal_arr[tr_i])
        oof_iso[va_i] = iso.predict(p_cal_raw[va_i])

    brier_raw = float(brier_score_loss(y_cal_arr, p_cal_raw))
    brier_sig = float(brier_score_loss(y_cal_arr, oof_sig))
    brier_iso = float(brier_score_loss(y_cal_arr, oof_iso))

    candidates = [("none", brier_raw, p_cal_raw), ("sigmoid", brier_sig, oof_sig), ("isotonic", brier_iso, oof_iso)]
    best_method, best_brier, best_oof_cal = min(candidates, key=lambda x: x[1])

    decision_threshold, cal_f1_opt = find_optimal_f1_threshold(y_cal_arr, best_oof_cal)
    conformal_cfg = fit_mondrian_conformal(y_cal_arr, best_oof_cal, alpha=0.10)

    if best_method == "none":
        calibrated_model: Any = base_pipeline
    elif best_method == "sigmoid":
        lr_full = LogisticRegression(C=1.0, solver="lbfgs")
        lr_full.fit(_logit(p_cal_raw), y_cal_arr)
        calibrated_model = PostHocCalibratedModel(base_pipeline, "sigmoid", lr_full)
    else:
        iso_full = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
        iso_full.fit(p_cal_raw, y_cal_arr)
        calibrated_model = PostHocCalibratedModel(base_pipeline, "isotonic", iso_full)

    # Monotonicity sanity assertion (prevents any class-column inversion)
    p_chk = calibrated_model.predict_proba(X_cal)[:, 1]
    corr = float(np.corrcoef(p_cal_raw, p_chk)[0, 1])
    if not np.isfinite(corr) or corr < 0.85:
        raise AssertionError(f"Post-hoc calibration failed monotonicity check: corr={corr:.4f}")

    summary = {
        "calibration_method": best_method,
        "decision_threshold": float(decision_threshold),
        "cal_oof_f1_opt": float(cal_f1_opt),
        "conformal": conformal_cfg,
        "cal_raw_corr": round(corr, 5),
        "cal_brier_comparison": {
            "uncalibrated": round(brier_raw, 6),
            "sigmoid_cv": round(brier_sig, 6),
            "isotonic_cv": round(brier_iso, 6),
            "selected_brier": round(best_brier, 6),
        },
        "cal_uncalibrated_metrics": evaluate_binary_predictions(
            y_cal_arr, p_cal_raw, threshold=decision_threshold
        ),
        "cal_calibrated_metrics": evaluate_binary_predictions(
            y_cal_arr, best_oof_cal, threshold=decision_threshold
        ),
    }
    return base_pipeline, calibrated_model, summary


def save_evaluation_plots(
    y_test: Any,
    p_raw: Any,
    p_cal: Any,
    threshold: float,
    output_dir: Path,
    model_label: str = "Promoted Model",
) -> dict[str, Path]:
    """Generate PR/ROC, calibration reliability, and confusion matrix plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_theme()
    output_dir.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_test, dtype=int)
    pr = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    pc = np.clip(np.asarray(p_cal, dtype=float), 1e-6, 1.0 - 1e-6)
    base_rate = float(np.mean(y_t))

    paths: dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    prec, rec, _ = precision_recall_curve(y_t, pc)
    ap = average_precision_score(y_t, pc)
    axes[0].plot(rec, prec, color="#0F5C6E", lw=2.2, label=f"{model_label} (AP={ap:.3f})")
    axes[0].axhline(base_rate, color="#94A3B8", ls="--", lw=1.2, label=f"Base rate ({base_rate:.3f})")
    axes[0].set_title("Precision-Recall Curve (Sealed Test)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=9)

    fpr, tpr, _ = roc_curve(y_t, pc)
    auc_val = roc_auc_score(y_t, pc)
    axes[1].plot(fpr, tpr, color="#0F5C6E", lw=2.2, label=f"{model_label} (AUC={auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.2, label="Random (0.500)")
    axes[1].set_title("ROC Curve (Sealed Test)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    pr_roc_path = output_dir / "pr_roc_curves.png"
    fig.savefig(pr_roc_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["pr_roc_curves"] = pr_roc_path

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    frac_raw, mean_raw = calibration_curve(y_t, pr, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_t, pc, n_bins=10, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.2, label="Perfect calibration")
    axes[0].plot(mean_raw, frac_raw, marker="o", color="#B85D4B", lw=1.8, label=f"Uncalibrated (Brier={brier_score_loss(y_t, pr):.3f})")
    axes[0].plot(mean_cal, frac_cal, marker="s", color="#0F5C6E", lw=2.0, label=f"Calibrated (Brier={brier_score_loss(y_t, pc):.3f})")
    axes[0].set_title("Reliability Diagram (Quantile Bins)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Medallist Rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")

    axes[1].hist(pc[y_t == 0], bins=24, alpha=0.55, color="#64748B", density=True, label="Non-Medallist")
    axes[1].hist(pc[y_t == 1], bins=24, alpha=0.65, color="#C59B27", density=True, label="Medallist")
    axes[1].axvline(threshold, color="#B91C1C", ls="--", lw=1.5, label=f"Threshold={threshold:.2f}")
    axes[1].set_title("Predicted Probability Distribution", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Calibrated P(Medallist)")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    cal_path = output_dir / "calibration_curve.png"
    fig.savefig(cal_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["calibration_curve"] = cal_path

    y_pred = (pc >= threshold).astype(int)
    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Non-Medal", "Medallist"])
    ax.set_yticks([0, 1], labels=["Non-Medal", "Medallist"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(f"Confusion Matrix (thr={threshold:.2f})", fontsize=11, fontweight="bold")
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            pct = val / max(cm[r].sum(), 1) * 100.0
            color = "#FFFFFF" if val > cm.max() * 0.55 else "#0F172A"
            ax.text(c, r, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["confusion_matrix"] = cm_path

    return paths


def fit_with_learning_curves(
    model_family: str,
    params: dict[str, Any] | None,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = 42,
    run: Any = None,
    log_every: int = 10,
    prefix: str = "",
) -> dict[str, Any]:
    """Fit a GBDT on preprocessed features while recording and optionally logging per-iteration loss curves."""
    if model_family not in ("lgbm", "xgb", "catboost"):
        raise ValueError(f"Learning curves support 'lgbm', 'xgb', or 'catboost', got '{model_family}'.")

    cfg = default_model_params(model_family)
    if params:
        cfg.update(params)

    prep = build_preprocessor(scale_numeric=False)
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)
    X_tr = prep.fit_transform(X_train, y_tr)
    X_va = prep.transform(X_val)

    if model_family == "lgbm":
        est: Any = LGBMClassifier(
            **cfg,
            objective="binary",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
        est.fit(
            X_tr,
            y_tr,
            eval_set=[(X_tr, y_tr), (X_va, y_va)],
            eval_names=["train", "val"],
            eval_metric="binary_logloss",
        )
        ev = est.evals_result_
        train_loss = [float(v) for v in ev["train"]["binary_logloss"]]
        val_loss = [float(v) for v in ev["val"]["binary_logloss"]]
    elif model_family == "xgb":
        est = XGBClassifier(
            **cfg,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
        est.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
        ev = est.evals_result()
        train_loss = [float(v) for v in ev["validation_0"]["logloss"]]
        val_loss = [float(v) for v in ev["validation_1"]["logloss"]]
    else:
        est = CatBoostClassifier(
            **cfg,
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=random_state,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        )
        est.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=0)
        ev = est.get_evals_result()
        train_loss = [float(v) for v in ev["learn"]["Logloss"]]
        val_loss = [float(v) for v in ev["validation"]["Logloss"]]

    n_steps = len(val_loss)
    steps = list(range(1, n_steps + 1))
    best_idx = int(np.argmin(val_loss))
    val_prob = np.asarray(est.predict_proba(X_va)[:, 1], dtype=float)

    if run is not None and n_steps > 0:
        stride = max(1, int(log_every))
        for i in range(n_steps):
            step = i + 1
            if step == 1 or step % stride == 0 or step == n_steps:
                run.log(
                    {
                        "iter/step": step,
                        f"iter/{prefix}train_logloss": round(train_loss[i], 6),
                        f"iter/{prefix}val_logloss": round(val_loss[i], 6),
                    }
                )

    return {
        "family": model_family,
        "steps": steps,
        "train_logloss": train_loss,
        "val_logloss": val_loss,
        "best_val_logloss": round(float(val_loss[best_idx]), 6),
        "best_iteration": int(best_idx + 1),
        "val_pr_auc": round(float(average_precision_score(y_va, val_prob)), 5),
        "val_roc_auc": round(float(roc_auc_score(y_va, val_prob)), 5),
    }
