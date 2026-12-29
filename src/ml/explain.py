"""SHAP 0.52 explainability utilities with single-pipeline & exact weighted-ensemble support."""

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
    # CatBoost exposes predict(..., prediction_type="RawFormulaVal")
    cls_name = type(estimator).__name__.lower()
    if "catboost" in cls_name:
        return np.asarray(estimator.predict(X_df, prediction_type="RawFormulaVal"), dtype=float)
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

    # 1. Exact tree-path-dependent raw log-odds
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
        if np.max(np.abs(reconstructed - expected)) < 1e-4:
            return explainer, "raw_log_odds", pos_idx
    except Exception:
        pass

    # 2. Fallback: interventional probability space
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


def build_ensemble_explainers(
    ensemble_model: Any,
    X_train_raw: pd.DataFrame,
    background_size: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Build exact TreeExplainers for every member of a WeightedEnsembleClassifier."""
    n_bg = min(int(background_size), len(X_train_raw))
    bg_raw = shap.sample(X_train_raw, n_bg, random_state=random_state)

    member_bundles: list[dict[str, Any]] = []
    for (name, pipe), w in zip(ensemble_model.members, ensemble_model.weights):
        prep = pipe.named_steps["prep"]
        est = pipe.named_steps["model"]
        X_bg_df = prep.transform(bg_raw)
        if not isinstance(X_bg_df, pd.DataFrame):
            X_bg_df = pd.DataFrame(X_bg_df)
        explainer, out_space, pos_idx = build_tree_explainer_from_transformed(est, X_bg_df)
        member_bundles.append(
            {
                "name": name,
                "weight": float(w),
                "explainer": explainer,
                "background_df": X_bg_df,
                "output_space": out_space,
                "pos_idx": int(pos_idx),
            }
        )
    common_space = (
        "raw_log_odds"
        if all(b["output_space"] == "raw_log_odds" for b in member_bundles)
        else "mixed"
    )
    return {"members": member_bundles, "output_space": common_space, "background_df": member_bundles[0]["background_df"]}


def compute_global_shap_ensemble(
    ensemble_model: Any,
    X_train_raw: pd.DataFrame,
    X_eval_raw: pd.DataFrame,
    background_size: int = 200,
    max_eval: int = 300,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute weighted exact TreeSHAP across ensemble members with strict additivity check."""
    ens_bundle = build_ensemble_explainers(
        ensemble_model, X_train_raw, background_size=background_size, random_state=random_state
    )
    n_eval = min(int(max_eval), len(X_eval_raw))
    eval_raw = X_eval_raw.iloc[:n_eval]

    agg_vals: np.ndarray | None = None
    agg_base: np.ndarray | None = None
    agg_expected: np.ndarray | None = None
    ref_cols: list[str] = []
    ref_data: np.ndarray | None = None
    member_errors: dict[str, float] = {}

    for (name, pipe), mb in zip(ensemble_model.members, ens_bundle["members"]):
        w = mb["weight"]
        prep = pipe.named_steps["prep"]
        est = pipe.named_steps["model"]
        X_eval_df = prep.transform(eval_raw)
        if not isinstance(X_eval_df, pd.DataFrame):
            X_eval_df = pd.DataFrame(X_eval_df, columns=mb["background_df"].columns)

        pos_exp = _extract_positive_explanation(mb["explainer"](X_eval_df), mb["pos_idx"])
        vals = np.asarray(pos_exp.values, dtype=float)
        base = np.asarray(pos_exp.base_values, dtype=float)
        expected = _expected_model_output(est, X_eval_df, mb["output_space"], mb["pos_idx"])
        m_err = float(np.max(np.abs((base + vals.sum(axis=1)) - expected)))
        member_errors[name] = m_err
        if not np.isfinite(m_err) or m_err >= 1e-3:
            raise AssertionError(
                f"SHAP additivity failed for ensemble member '{name}' ({mb['output_space']}): max_abs_err={m_err:.6e}"
            )

        cols = [str(c) for c in X_eval_df.columns]
        if agg_vals is None:
            ref_cols = cols
            ref_data = X_eval_df.to_numpy(dtype=float)
            agg_vals = w * vals
            agg_base = w * base
            agg_expected = w * expected
        else:
            # Align column order identically if needed
            if cols != ref_cols:
                col_idx = [cols.index(c) for c in ref_cols]
                vals = vals[:, col_idx]
            agg_vals += w * vals
            agg_base += w * base
            agg_expected += w * expected

    assert agg_vals is not None and agg_base is not None and agg_expected is not None
    max_err = float(np.max(np.abs((agg_base + agg_vals.sum(axis=1)) - agg_expected)))
    if not np.isfinite(max_err) or max_err >= 1e-3:
        raise AssertionError(f"Ensemble SHAP additivity failed: max_abs_err={max_err:.6e}")

    labels = [humanize_feature_name(c) for c in ref_cols]
    comb_exp = shap.Explanation(
        values=agg_vals,
        base_values=agg_base,
        data=ref_data,
        feature_names=labels,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": ref_cols,
                "label": labels,
                "mean_abs_shap": np.mean(np.abs(agg_vals), axis=0),
                "mean_signed_shap": np.mean(agg_vals, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    audit_metadata = {
        "shap_version": shap.__version__,
        "explainer_type": "WeightedTreeExplainerEnsemble",
        "members": {n: round(float(w), 5) for (n, _), w in zip(ensemble_model.members, ensemble_model.weights)},
        "member_max_additivity_errors": {k: float(v) for k, v in member_errors.items()},
        "feature_perturbation": "tree_path_dependent",
        "masker": "tree_path_dependent (weighted member leaf counts)",
        "background_size": int(len(ens_bundle["background_df"])),
        "eval_rows": int(n_eval),
        "output_space": ens_bundle["output_space"],
        "positive_class_index": 1,
        "max_additivity_error": max_err,
        "mean_base_value": float(np.mean(agg_base)),
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
    return {
        "explanation": comb_exp,
        "importance_df": importance_df,
        "audit_metadata": audit_metadata,
        "background_df": ens_bundle["background_df"],
        "member_explainers": ens_bundle["members"],
        "output_space": ens_bundle["output_space"],
        "pos_idx": 1,
    }


def compute_global_shap(
    base_pipeline: Any,
    X_train_raw: pd.DataFrame,
    X_eval_raw: pd.DataFrame,
    background_size: int = 200,
    max_eval: int = 300,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute held-out SHAP Explanation with strict additivity verification."""
    if hasattr(base_pipeline, "members"):
        return compute_global_shap_ensemble(
            base_pipeline,
            X_train_raw,
            X_eval_raw,
            background_size=background_size,
            max_eval=max_eval,
            random_state=random_state,
        )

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

    perturbation = "tree_path_dependent" if output_space == "raw_log_odds" else "interventional"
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


def explain_single_row_ensemble(
    ensemble_model: Any,
    member_explainers: dict[str, Any],
    calibrated_model: Any,
    X_row_raw: pd.DataFrame,
    output_space: str = "raw_log_odds",
    top_k: int = 15,
) -> dict[str, Any]:
    """Explain one athlete profile across all ensemble members with exact weighted SHAP."""
    raw_prob = float(ensemble_model.predict_proba(X_row_raw)[0, 1])
    cal_prob = (
        raw_prob
        if calibrated_model is ensemble_model
        else float(calibrated_model.predict_proba(X_row_raw)[0, 1])
    )

    agg_vals: np.ndarray | None = None
    agg_base = 0.0
    agg_expected = 0.0
    ref_cols: list[str] = []
    ref_vals_encoded: np.ndarray | None = None

    for (name, pipe), w in zip(ensemble_model.members, ensemble_model.weights):
        explainer = member_explainers[name]
        prep = pipe.named_steps["prep"]
        est = pipe.named_steps["model"]
        pos_idx = _positive_class_index(est)
        X_row_df = prep.transform(X_row_raw)
        if not isinstance(X_row_df, pd.DataFrame):
            X_row_df = pd.DataFrame(X_row_df)

        pos_exp = _extract_positive_explanation(explainer(X_row_df), pos_idx)
        vals = np.asarray(pos_exp.values[0], dtype=float)
        base_v = float(np.asarray(pos_exp.base_values).ravel()[0])
        exp_v = float(_expected_model_output(est, X_row_df, output_space, pos_idx)[0])

        cols = [str(c) for c in X_row_df.columns]
        if agg_vals is None:
            ref_cols = cols
            ref_vals_encoded = X_row_df.iloc[0].to_numpy(dtype=float)
            agg_vals = float(w) * vals
        else:
            if cols != ref_cols:
                col_idx = [cols.index(c) for c in ref_cols]
                vals = vals[col_idx]
            agg_vals += float(w) * vals
        agg_base += float(w) * base_v
        agg_expected += float(w) * exp_v

    assert agg_vals is not None and ref_vals_encoded is not None
    add_err = abs((agg_base + float(np.sum(agg_vals))) - agg_expected)
    all_contribs = []
    for col, sv, fv in zip(ref_cols, agg_vals, ref_vals_encoded):
        all_contribs.append(
            {
                "feature": col,
                "label": humanize_feature_name(col),
                "shap_value": float(sv),
                "abs_shap": float(abs(sv)),
                "feature_value": float(fv) if np.isfinite(fv) else 0.0,
            }
        )
    all_contribs.sort(key=lambda d: d["abs_shap"], reverse=True)

    return {
        "calibrated_probability": cal_prob,
        "raw_probability": raw_prob,
        "base_value": agg_base,
        "additivity_error": float(add_err),
        "output_space": output_space,
        "contributions": all_contribs[:top_k],
        "all_contributions": {c["feature"]: c for c in all_contribs},
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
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
    cal_prob = (
        raw_prob
        if calibrated_model is base_pipeline
        else float(calibrated_model.predict_proba(X_row_raw)[0, pos_idx])
    )

    pos_exp = _extract_positive_explanation(explainer(X_row_df), pos_idx)
    vals = np.asarray(pos_exp.values[0], dtype=float)
    base_val = float(np.asarray(pos_exp.base_values).ravel()[0])
    reconstructed = base_val + float(np.sum(vals))
    expected = float(_expected_model_output(estimator, X_row_df, output_space, pos_idx)[0])
    add_err = abs(reconstructed - expected)

    all_contribs = []
    for col, sv, fv in zip(X_row_df.columns, vals, X_row_df.iloc[0].tolist()):
        all_contribs.append(
            {
                "feature": str(col),
                "label": humanize_feature_name(str(col)),
                "shap_value": float(sv),
                "abs_shap": float(abs(sv)),
                "feature_value": float(fv) if np.isfinite(fv) else 0.0,
            }
        )
    all_contribs.sort(key=lambda d: d["abs_shap"], reverse=True)

    return {
        "calibrated_probability": cal_prob,
        "raw_probability": raw_prob,
        "base_value": base_val,
        "additivity_error": float(add_err),
        "output_space": output_space,
        "contributions": all_contribs[:top_k],
        "all_contributions": {c["feature"]: c for c in all_contribs},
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
        return apply_editorial_layout(fig, height=320)

    labels = [it["label"] for it in items]
    values = [it["shap_value"] for it in items]
    colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in values]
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
            cliponaxis=False,
            textfont=dict(size=10, color="#0F172A", family=PLOTLY_FONT_FAMILY),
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
    span = max(max_x - min_x, 0.5)
    fig.add_vline(x=0, line_width=1.0, line_color="#94A3B8")
    apply_editorial_layout(
        fig,
        height=330,
        margin=dict(l=10, r=36, t=14, b=34),
        xaxis=dict(
            title=dict(text=f"Feature Impact ({unit}) · Teal = Lift, Crimson = Drag", font=dict(size=10.5, color="#64748B")),
            range=[min_x - span * 0.28, max_x + span * 0.30],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=10, color="#0F172A"), automargin=True),
    )
    return fig


def plot_duel_shap_plotly(
    exp_a: dict[str, Any],
    exp_b: dict[str, Any],
    name_a: str,
    name_b: str,
    top_k: int = 10,
) -> go.Figure:
    """Differential SHAP tug-of-war chart: ΔSHAP = SHAP(A) - SHAP(B)."""
    map_a = exp_a.get("all_contributions") or {c["feature"]: c for c in exp_a.get("contributions", [])}
    map_b = exp_b.get("all_contributions") or {c["feature"]: c for c in exp_b.get("contributions", [])}
    keys = sorted(set(map_a.keys()) | set(map_b.keys()))
    diffs = []
    for k in keys:
        va = float(map_a.get(k, {}).get("shap_value", 0.0))
        vb = float(map_b.get(k, {}).get("shap_value", 0.0))
        lbl = map_a.get(k, map_b.get(k, {})).get("label", humanize_feature_name(k))
        d = va - vb
        diffs.append((lbl, d))
    diffs.sort(key=lambda t: abs(t[1]), reverse=True)
    top = list(reversed(diffs[:top_k]))
    if not top:
        return apply_editorial_layout(go.Figure(), height=340)

    labels = [t[0] for t in top]
    vals = [t[1] for t in top]
    colors = ["#0F766E" if v >= 0 else "#D97706" for v in vals]
    max_abs = max(max(abs(v) for v in vals), 0.3)

    short_a = name_a.split("(")[0].strip().split()[0][:12]
    short_b = name_b.split("(")[0].strip().split()[0][:12]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=[f"+{v:.2f}" if v >= 0 else f"−{abs(v):.2f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color="#0F172A", family=PLOTLY_FONT_FAMILY),
            hovertemplate="<b>%{y}</b><br>ΔSHAP (A−B): %{x:+.3f} log-odds<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#475569")
    apply_editorial_layout(
        fig,
        height=350,
        margin=dict(l=12, r=48, t=18, b=46),
        xaxis=dict(
            title=dict(
                text=f"← Favors {short_b} (Gold)   |   ΔSHAP   |   Favors {short_a} (Teal) →",
                font=dict(size=10.5, color="#475569"),
            ),
            range=[-max_abs * 1.40, max_abs * 1.40],
            gridcolor="#EDF2F7",
            zeroline=False,
            automargin=True,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=10, color="#0F172A"), automargin=True),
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

    fig = plt.figure(figsize=(8.6, 5.4), dpi=160)
    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.title(f"Global Feature Importance — Mean |SHAP| ({unit_lbl})", fontsize=11, fontweight="bold", pad=10)
    bar_path = output_dir / "shap_bar.png"
    plt.savefig(bar_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["shap_bar"] = bar_path

    fig = plt.figure(figsize=(8.8, 5.8), dpi=160)
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title(f"SHAP Beeswarm — Held-Out Test Set ({unit_lbl})", fontsize=11, fontweight="bold", pad=10)
    bee_path = output_dir / "shap_beeswarm.png"
    plt.savefig(bee_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["shap_beeswarm"] = bee_path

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
