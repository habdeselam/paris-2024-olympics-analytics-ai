"""Shared high-DPI diagnostic plot helpers for binary classification tasks."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.ui.chart_theme import configure_matplotlib_theme


def clean_feature_label(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into clean readable chart labels."""
    txt = str(raw_name)
    for pref in ("num__", "low__", "hi__", "cat__"):
        if txt.startswith(pref):
            txt = txt[len(pref) :]
    if txt.startswith("diff_"):
        txt = txt[5:] + " (A − B)"
    return (
        txt.replace("_", " ")
        .replace("noc ", "NOC ")
        .replace("Noc ", "NOC ")
        .replace("discipline name ", "Sport: ")
        .replace("stage bucket ", "Round: ")
        .replace("stage tier ", "Round: ")
        .replace("gender label ", "Gender: ")
        .replace("participant type ", "Format: ")
        .replace("continent ", "Region: ")
        .replace("pct", "%")
        .strip()
        .title()
        .replace("Noc", "NOC")
        .replace("A − B", "A − B")
    )


def compute_tree_shap_summary(
    fitted_pipeline: Any,
    X_eval: pd.DataFrame,
    max_samples: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute global TreeSHAP mean |SHAP| & signed direction on a fitted sklearn Pipeline."""
    import shap

    if len(X_eval) > max_samples:
        X_s = X_eval.sample(n=max_samples, random_state=random_state)
    else:
        X_s = X_eval

    prep = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]
    X_tr = prep.transform(X_s)
    if hasattr(X_tr, "toarray"):
        X_tr = X_tr.toarray()
    X_tr = np.asarray(X_tr, dtype=float)

    try:
        raw_names = list(prep.get_feature_names_out())
    except Exception:
        raw_names = [f"feature_{i}" for i in range(X_tr.shape[1])]
    labels = [clean_feature_label(n) for n in raw_names]

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_tr)
    if isinstance(sv, list):
        arr = np.asarray(sv[-1], dtype=float)
    else:
        arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]

    mean_abs = np.mean(np.abs(arr), axis=0)
    mean_signed = np.mean(arr, axis=0)
    df = pd.DataFrame(
        {
            "feature": raw_names,
            "label": labels,
            "mean_abs_shap": np.round(mean_abs, 5),
            "mean_signed_shap": np.round(mean_signed, 5),
        }
    )
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def save_binary_diagnostic_plots(
    y_test: Any,
    p_raw: Any,
    p_cal: Any,
    shap_df: pd.DataFrame,
    out_dir: Path,
    prefix: str,
    model_label: str,
    pos_label: str,
    neg_label: str,
    threshold: float = 0.5,
) -> dict[str, Path]:
    """Generate PR/ROC, calibration reliability, confusion matrix, and global SHAP PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_theme()
    out_dir.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_test, dtype=int)
    pr = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    pc = np.clip(np.asarray(p_cal, dtype=float), 1e-6, 1.0 - 1e-6)
    base_rate = float(np.mean(y_t))
    paths: dict[str, Path] = {}

    # 1. PR & ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    prec, rec, _ = precision_recall_curve(y_t, pc)
    ap = average_precision_score(y_t, pc)
    axes[0].plot(rec, prec, color="#0F766E", lw=2.2, label=f"{model_label} (AP={ap:.3f})")
    axes[0].axhline(base_rate, color="#94A3B8", ls="--", lw=1.2, label=f"Base rate ({base_rate:.3f})")
    axes[0].set_title("Precision-Recall Curve (Sealed Test)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=9)

    fpr, tpr, _ = roc_curve(y_t, pc)
    auc_val = roc_auc_score(y_t, pc)
    axes[1].plot(fpr, tpr, color="#0F766E", lw=2.2, label=f"{model_label} (AUC={auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.2, label="Random (0.500)")
    axes[1].set_title("ROC Curve (Sealed Test)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    pr_roc_path = out_dir / f"{prefix}_pr_roc_curves.png"
    fig.savefig(pr_roc_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["pr_roc_curves"] = pr_roc_path

    # 2. Calibration Reliability Diagram & Probability Histogram
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    frac_raw, mean_raw = calibration_curve(y_t, pr, n_bins=8, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_t, pc, n_bins=8, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.2, label="Perfect calibration")
    axes[0].plot(mean_raw, frac_raw, marker="o", color="#B91C1C", lw=1.8, label=f"Uncalibrated (Brier={brier_score_loss(y_t, pr):.3f})")
    axes[0].plot(mean_cal, frac_cal, marker="s", color="#0F766E", lw=2.0, label=f"Calibrated (Brier={brier_score_loss(y_t, pc):.3f})")
    axes[0].set_title("Reliability Diagram (Quantile Bins)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel(f"Observed {pos_label} Rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")

    axes[1].hist(pc[y_t == 0], bins=20, alpha=0.55, color="#64748B", density=True, label=neg_label)
    axes[1].hist(pc[y_t == 1], bins=20, alpha=0.65, color="#D97706", density=True, label=pos_label)
    axes[1].axvline(threshold, color="#B91C1C", ls="--", lw=1.5, label=f"Threshold={threshold:.2f}")
    axes[1].set_title("Predicted Probability Distribution", fontsize=11, fontweight="bold")
    axes[1].set_xlabel(f"Calibrated P({pos_label})")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    cal_path = out_dir / f"{prefix}_calibration_curve.png"
    fig.savefig(cal_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["calibration_curve"] = cal_path

    # 3. Confusion Matrix
    y_pred = (pc >= threshold).astype(int)
    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.3), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=[neg_label, pos_label])
    ax.set_yticks([0, 1], labels=[neg_label, pos_label])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(f"{model_label} — Confusion Matrix (thr={threshold:.2f})", fontsize=10.5, fontweight="bold")
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            pct = val / max(cm[r].sum(), 1) * 100.0
            color = "#FFFFFF" if val > cm.max() * 0.55 else "#0F172A"
            ax.text(c, r, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = out_dir / f"{prefix}_confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["confusion_matrix"] = cm_path

    # 4. Global TreeSHAP Importance
    if shap_df is not None and not shap_df.empty:
        top = shap_df.head(15).iloc[::-1]
        colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in top["mean_signed_shap"]]
        fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=160)
        ax.barh(top["label"], top["mean_abs_shap"], color=colors)
        ax.set_title(f"{model_label} — Global TreeSHAP Importance (Top 15)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean |SHAP| Impact on Log-Odds (Teal: +avg, Crimson: −avg)")
        fig.tight_layout()
        shap_path = out_dir / f"{prefix}_shap_importance.png"
        fig.savefig(shap_path, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)
        paths["shap_importance"] = shap_path

    return paths
