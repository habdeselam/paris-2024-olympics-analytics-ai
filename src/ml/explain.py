"""SHAP 0.52 explainability utilities with explicit background masking & additivity checks."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

from src.ml.features import humanize_feature_name
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout, configure_matplotlib_theme

NON_CAUSAL_DISCLAIMER = (
    "SHAP values describe how this predictive model allocates credit relative to the "
    "training background distribution; they do not establish causality or fairness."
)


def _positive_class_index(estimator: Any) -> int:
    classes = list(getattr(estimator, "classes_", [0, 1]))
    if 1 in classes:
        return classes.index(1)
    return len(classes) - 1


def _extract_positive_explanation(exp: shap.Explanation, pos_idx: int) -> shap.Explanation:
    vals = np.asarray(exp.values)
    if vals.ndim == 3:
        return exp[..., pos_idx]
    return exp


def _expected_model_output(estimator: Any, X_df: pd.DataFrame, output_space: str, pos_idx: int) -> np.ndarray:
    if output_space == "probability":
        return np.asarray(estimator.predict_proba(X_df)[:, pos_idx], dtype=float)
    # Raw margin / log-odds fallback
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X_df), dtype=float)
    try:
        return np.asarray(estimator.predict(X_df, raw_score=True), dtype=float)
    except TypeError:
        return np.asarray(estimator.predict(X_df, output_margin=True), dtype=float)


def build_tree_explainer_from_transformed(
    estimator: Any,
    X_bg_df: pd.DataFrame,
) -> tuple[shap.TreeExplainer, str, int]:
    """Construct an exact TreeExplainer (machine-epsilon additivity on float64 boosters)."""
    pos_idx = _positive_class_index(estimator)
    probe = X_bg_df.iloc[: min(64, len(X_bg_df))]

    # 1. Exact tree-path-dependent raw log-odds (avoids SHAP interventional float32 downcast on GBDTs)
    try:
        explainer = shap.TreeExplainer(
            estimator,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        probe_exp = _extract_positive_explanation(explainer(probe), pos_idx)
        reconstructed = np.asarray(probe_exp.base_values, dtype=float) + np.asarray(
            probe_exp.values, dtype=float
        ).sum(axis=1)
        expected = _expected_model_output(estimator, probe, "raw_log_odds", pos_idx)
        if np.max(np.abs(reconstructed - expected)) < 1e-5:
            return explainer, "raw_log_odds", pos_idx
    except Exception:
        pass

    # 2. Fallback: interventional probability space (for sklearn forests verified across probe)
    masker = shap.maskers.Independent(X_bg_df, max_samples=len(X_bg_df))
    explainer = shap.TreeExplainer(
        estimator,
        data=masker,
        feature_perturbation="interventional",
        model_output="probability",
    )
    return explainer, "probability", pos_idx


def build_tree_explainer(
    base_pipeline: Any,
    X_train_raw: pd.DataFrame,
    background_size: int = 200,
    random_state: int = 42,
) -> tuple[shap.TreeExplainer, pd.DataFrame, str, int]:
    """Transform a representative training background sample and build TreeExplainer."""
    prep = base_pipeline.named_steps["prep"]
    estimator = base_pipeline.named_steps["model"]
    n_bg = min(int(background_size), len(X_train_raw))
    bg_raw = shap.sample(X_train_raw, n_bg, random_state=random_state)
    X_bg_df = prep.transform(bg_raw)
    if not isinstance(X_bg_df, pd.DataFrame):
        X_bg_df = pd.DataFrame(X_bg_df)
    explainer, output_space, pos_idx = build_tree_explainer_from_transformed(estimator, X_bg_df)
    return explainer, X_bg_df, output_space, pos_idx


def compute_global_shap(
    base_pipeline: Any,
    X_train_raw: pd.DataFrame,
    X_eval_raw: pd.DataFrame,
    background_size: int = 200,
    max_eval: int = 300,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute held-out SHAP Explanation with strict additivity verification."""
    prep = base_pipeline.named_steps["prep"]
    estimator = base_pipeline.named_steps["model"]

    explainer, X_bg_df, output_space, pos_idx = build_tree_explainer(
        base_pipeline, X_train_raw, background_size=background_size, random_state=random_state
    )

    n_eval = min(int(max_eval), len(X_eval_raw))
    eval_raw = X_eval_raw.iloc[:n_eval]
    X_eval_df = prep.transform(eval_raw)
    if not isinstance(X_eval_df, pd.DataFrame):
        X_eval_df = pd.DataFrame(X_eval_df, columns=X_bg_df.columns)

    raw_exp = explainer(X_eval_df)
    pos_exp = _extract_positive_explanation(raw_exp, pos_idx)
    pos_exp.feature_names = [humanize_feature_name(str(c)) for c in X_eval_df.columns]

    vals = np.asarray(pos_exp.values, dtype=float)
    base = np.asarray(pos_exp.base_values, dtype=float)
    reconstructed = base + vals.sum(axis=1)
    expected = _expected_model_output(estimator, X_eval_df, output_space, pos_idx)
    max_err = float(np.max(np.abs(reconstructed - expected)))
    if not np.isfinite(max_err) or max_err >= 1e-3:
        raise AssertionError(
            f"SHAP additivity check failed ({output_space}): max_abs_err={max_err:.6e} >= 1e-3"
        )

    importance_df = (
        pd.DataFrame(
            {
                "feature": list(X_eval_df.columns),
                "label": [humanize_feature_name(str(c)) for c in X_eval_df.columns],
                "mean_abs_shap": np.mean(np.abs(vals), axis=0),
                "mean_signed_shap": np.mean(vals, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    perturbation = (
        "tree_path_dependent" if output_space == "raw_log_odds" else "interventional"
    )
    masker_desc = (
        "tree_path_dependent (training leaf counts)"
        if perturbation == "tree_path_dependent"
        else f"Independent(max_samples={len(X_bg_df)})"
    )
    audit_metadata = {
        "shap_version": shap.__version__,
        "explainer_type": type(explainer).__name__,
        "feature_perturbation": perturbation,
        "masker": masker_desc,
        "background_size": int(len(X_bg_df)),
        "eval_rows": int(len(X_eval_df)),
        "output_space": output_space,
        "positive_class_index": int(pos_idx),
        "max_additivity_error": max_err,
        "mean_base_value": float(np.mean(base)),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }

    return {
        "explanation": pos_exp,
        "importance_df": importance_df,
        "audit_metadata": audit_metadata,
        "background_df": X_bg_df,
        "output_space": output_space,
        "pos_idx": pos_idx,
    }


def explain_single_row(
    explainer: shap.TreeExplainer,
    base_pipeline: Any,
    calibrated_model: Any,
    X_row_raw: pd.DataFrame,
    output_space: str = "probability",
    top_k: int = 10,
) -> dict[str, Any]:
    """Explain one athlete profile row and verify single-row additivity."""
    prep = base_pipeline.named_steps["prep"]
    estimator = base_pipeline.named_steps["model"]
    pos_idx = _positive_class_index(estimator)

    X_row_df = prep.transform(X_row_raw)
    if not isinstance(X_row_df, pd.DataFrame):
        X_row_df = pd.DataFrame(X_row_df)

    raw_prob = float(estimator.predict_proba(X_row_df)[0, pos_idx])
    if calibrated_model is base_pipeline:
        cal_prob = raw_prob
    else:
        cal_prob = float(calibrated_model.predict_proba(X_row_raw)[0, pos_idx])

    pos_exp = _extract_positive_explanation(explainer(X_row_df), pos_idx)
    vals = np.asarray(pos_exp.values[0], dtype=float)
    base_val = float(np.asarray(pos_exp.base_values).ravel()[0])
    reconstructed = base_val + float(np.sum(vals))
    expected = float(_expected_model_output(estimator, X_row_df, output_space, pos_idx)[0])
    add_err = abs(reconstructed - expected)

    contribs = []
    for col, sv, fv in zip(X_row_df.columns, vals, X_row_df.iloc[0].tolist()):
        contribs.append(
            {
                "feature": str(col),
                "label": humanize_feature_name(str(col)),
                "shap_value": float(sv),
                "abs_shap": float(abs(sv)),
                "feature_value": float(fv) if np.isfinite(fv) else 0.0,
            }
        )
    contribs.sort(key=lambda d: d["abs_shap"], reverse=True)

    return {
        "calibrated_probability": cal_prob,
        "raw_probability": raw_prob,
        "base_value": base_val,
        "additivity_error": float(add_err),
        "output_space": output_space,
        "contributions": contribs[:top_k],
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }


def plot_local_shap_plotly(
    explanation_dict: dict[str, Any],
    top_k: int = 10,
) -> go.Figure:
    """Interactive editorial Plotly bar breakdown for one athlete prediction."""
    items = list(reversed(explanation_dict.get("contributions", [])[:top_k]))
    if not items:
        fig = go.Figure()
        return apply_editorial_layout(fig, height=None)

    labels = [it["label"] for it in items]
    values = [it["shap_value"] for it in items]
    colors = ["#0F5C6E" if v >= 0 else "#B85D4B" for v in values]
    unit = "pp" if explanation_dict.get("output_space") == "probability" else "log-odds"
    display_vals = [v * 100.0 if unit == "pp" else v for v in values]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=display_vals,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=[f"{v:+.1f} {unit}" if unit == "pp" else f"{v:+.2f}" for v in display_vals],
            textposition="outside",
            textfont=dict(size=9.5, color="#1E293B", family=PLOTLY_FONT_FAMILY),
            customdata=[it["feature_value"] for it in items],
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Impact: %{{x:+.2f}} {unit}<br>"
                "Encoded value: %{customdata:.3f}<extra></extra>"
            ),
        )
    )
    min_x = min(min(display_vals), 0.0)
    max_x = max(max(display_vals), 0.0)
    span = max(max_x - min_x, 1.0)
    fig.add_vline(x=0, line_width=1.0, line_color="#94A3B8")
    apply_editorial_layout(
        fig,
        height=None,
        margin=dict(l=8, r=24, t=12, b=24),
        xaxis=dict(
            title=dict(text=f"Contribution to Medal Prediction ({unit})", font=dict(size=10, color="#64748B")),
            range=[min_x - span * 0.25, max_x + span * 0.28],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=9.5, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=9.5, color="#1E293B"), automargin=True),
    )
    return fig


def save_global_shap_plots(
    explanation: shap.Explanation,
    output_dir: Path,
    output_space: str = "probability",
    max_display: int = 15,
) -> dict[str, Path]:
    """Export SHAP bar, beeswarm, and top waterfall PNG plots for W&B reporting."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_theme()
    output_dir.mkdir(parents=True, exist_ok=True)
    unit_lbl = "P(Medallist)" if output_space == "probability" else "Log-Odds Margin"
    paths: dict[str, Path] = {}

    # 1. Global mean |SHAP| bar
    fig = plt.figure(figsize=(8.6, 5.4), dpi=160)
    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.title(f"Global Feature Importance — Mean |SHAP| ({unit_lbl})", fontsize=11, fontweight="bold", pad=10)
    bar_path = output_dir / "shap_bar.png"
    plt.savefig(bar_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["shap_bar"] = bar_path

    # 2. Beeswarm distribution
    fig = plt.figure(figsize=(8.8, 5.8), dpi=160)
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title(f"SHAP Beeswarm — Held-Out Test Set ({unit_lbl})", fontsize=11, fontweight="bold", pad=10)
    bee_path = output_dir / "shap_beeswarm.png"
    plt.savefig(bee_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["shap_beeswarm"] = bee_path

    # 3. Top predicted medallist waterfall
    preds = np.asarray(explanation.base_values, dtype=float) + np.asarray(explanation.values, dtype=float).sum(axis=1)
    top_idx = int(np.argmax(preds))
    fig = plt.figure(figsize=(8.8, 5.4), dpi=160)
    shap.plots.waterfall(explanation[top_idx], max_display=12, show=False)
    plt.title(f"Local Waterfall — Highest-Scoring Test Athlete ({unit_lbl})", fontsize=11, fontweight="bold", pad=12)
    wf_path = output_dir / "shap_waterfall_top.png"
    plt.savefig(wf_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["shap_waterfall_top"] = wf_path

    return paths
