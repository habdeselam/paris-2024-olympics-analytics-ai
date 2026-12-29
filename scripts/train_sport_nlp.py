"""Task 6 training script: NLP Bio -> 45-Sport Classifier with full W&B diagnostics."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.sport_nlp import fit_sport_nlp_bundle
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _load_tuned_params() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    path = MODELS_DIR / "best_params_t6_logreg.json"
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if float(data.get("cv_top3_accuracy", -1.0)) >= float(data.get("baseline_cv_top3", 0.0)):
        return {"logreg_tfidf": dict(data["params"])}, {"logreg_tfidf": str(data.get("sweep_id", ""))}
    return {}, {}


def _save_nlp_plots(bench_df, y_test, p_test, classes, out_dir: Path) -> dict[str, Path]:
    configure_matplotlib_theme()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Leaderboard
    df = bench_df.sort_values("top3_accuracy", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=160)
    yp = np.arange(len(df))
    ax.barh(yp - 0.22, df["top1_accuracy"], height=0.21, color="#334155", label="Top-1 Acc")
    ax.barh(yp, df["top3_accuracy"], height=0.21, color="#0F766E", label="Top-3 Acc")
    ax.barh(yp + 0.22, df["top5_accuracy"], height=0.21, color="#D97706", label="Top-5 Acc")
    ax.set_yticks(yp)
    ax.set_yticklabels(df["model_family"].str.upper())
    ax.set_xlim(0.0, 1.0)
    ax.set_title("Task 6: NLP Bio → 45-Sport Classifier (5-Fold CV)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Accuracy")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    p1 = out_dir / "t6_nlp_leaderboard.png"
    fig.savefig(p1, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["leaderboard"] = p1

    # 2. Top-K accuracy curve on Sealed Test
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[str(lbl)] for lbl in y_test], dtype=int)
    order = np.argsort(-p_test, axis=1)
    ks = [1, 2, 3, 5, 8, 10]
    accs = [float(np.mean([y_idx[i] in order[i, :k] for i in range(len(y_idx))])) * 100.0 for k in ks]
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=160)
    ax.plot(ks, accs, marker="o", color="#0F766E", lw=2.3)
    for k, a in zip(ks, accs):
        ax.text(k, a + 2.2, f"{a:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xticks(ks)
    ax.set_ylim(0, 105)
    ax.set_title("Sealed Test Top-K Sport Recovery Curve (45 Sports)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Top-K Predicted Sports")
    ax.set_ylabel("Correct Sport in Top-K (%)")
    fig.tight_layout()
    p2 = out_dir / "t6_topk_accuracy.png"
    fig.savefig(p2, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["topk_curve"] = p2

    # 3. Top-12 Sports Confusion Matrix
    vals, cnts = np.unique(y_test, return_counts=True)
    top12 = [str(v) for v in vals[np.argsort(-cnts)[:12]]]
    mask = np.isin(y_test, top12)
    y_pred_lbl = np.array([classes[i] for i in order[:, 0]])
    cm = confusion_matrix(y_test[mask], y_pred_lbl[mask], labels=top12, normalize="true")
    short = [s.replace("Artistic ", "Art. ").replace("Cycling ", "Cyc. ")[:14] for s in top12]
    fig, ax = plt.subplots(figsize=(8.0, 6.8), dpi=160)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(top12)), labels=short, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(top12)), labels=short, fontsize=8)
    ax.set_xlabel("Predicted Sport")
    ax.set_ylabel("Actual Sport")
    ax.set_title("Top-12 Olympic Sports Confusion Matrix (Normalized Rows)", fontsize=10.5, fontweight="bold")
    for r in range(len(top12)):
        for c in range(len(top12)):
            if cm[r, c] >= 0.08:
                ax.text(c, r, f"{cm[r, c]*100:.0f}%", ha="center", va="center", fontsize=6.8, color="#FFFFFF" if cm[r, c] > 0.5 else "#0F172A")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p3 = out_dir / "t6_top12_confusion_matrix.png"
    fig.savefig(p3, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    paths["confusion_matrix"] = p3
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    fparams, sweep_ids = _load_tuned_params()
    print(f"Training Task 6: NLP Bio -> 45-Sport Classifier (tuned={sorted(fparams.keys())})...")
    bundle, diag = fit_sport_nlp_bundle(family_params=fparams or None, return_diagnostics=True)
    meta = bundle["metadata"]
    if sweep_ids:
        meta["sweep_ids"] = sweep_ids
    bench_df = bundle["benchmark_df"]

    print("\nCV Leaderboard (45 sports):")
    print(bench_df.to_string(index=False))
    print(f"\nPromoted: {meta['chosen_model']} | Sealed Test: {meta['test_metrics']}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "nlp_sport_classifier.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 6 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    plots = _save_nlp_plots(bench_df, diag["y_test"], diag["p_test"], diag["classes"], REPORTS_DIR)

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        for row in bench_df.itertuples(index=False):
            r = init_named_run(
                name=f"t6-nlp-{row.model_family}-cv5",
                job_type="classification-cv",
                group="step6-t6-nlp-sport-classifier",
                tags=["step6", "task6", "nlp", row.model_family, "paris-2024"],
                config={"model_family": row.model_family, "n_classes": meta["n_classes"], "n_rows": meta["n_rows"]},
                notes=f"5-fold stratified CV for 45-sport NLP+profile classifier ({row.model_family}).",
            )
            try:
                use_named_dataset_artifact(r, args.dataset_artifact)
                r.log(
                    {
                        "cv/top1_accuracy": float(row.top1_accuracy),
                        "cv/top3_accuracy": float(row.top3_accuracy),
                        "cv/top5_accuracy": float(row.top5_accuracy),
                        "cv/macro_f1": float(row.macro_f1),
                        "cv/log_loss": float(row.log_loss),
                    }
                )
            finally:
                r.finish()

        run = init_named_run(
            name="t6-promote-nlp-sport-classifier-v1",
            job_type="model-promotion",
            group="step6-t6-nlp-sport-classifier",
            tags=["step6", "task6", "nlp", "promotion", "tuned", "paris-2024"],
            config=meta,
            notes="Task 6 promoted NLP Bio + Profile -> 45-Sport Classifier with Top-K curve & confusion matrix.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "top1_accuracy", "top3_accuracy", "top5_accuracy", "macro_f1", "log_loss"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.top1_accuracy, row.top3_accuracy, row.top5_accuracy, row.macro_f1, row.log_loss)

            tm = meta["test_metrics"]
            cm = meta["cv_metrics_oof"]
            run.log(
                {
                    "cv_oof/top1_accuracy": cm["top1_accuracy"],
                    "cv_oof/top3_accuracy": cm["top3_accuracy"],
                    "cv_oof/top5_accuracy": cm["top5_accuracy"],
                    "test/top1_accuracy": tm["top1_accuracy"],
                    "test/top3_accuracy": tm["top3_accuracy"],
                    "test/top5_accuracy": tm["top5_accuracy"],
                    "test/macro_f1": tm["macro_f1"],
                    "test/log_loss": tm["log_loss"],
                    "eval/t6_nlp_cv_leaderboard": lb_t,
                    "eval/t6_nlp_leaderboard": wandb.Image(str(plots["leaderboard"])),
                    "eval/t6_topk_accuracy": wandb.Image(str(plots["topk_curve"])),
                    "eval/t6_top12_confusion_matrix": wandb.Image(str(plots["confusion_matrix"])),
                    "model/bundle_size_mb": round(bundle_mb, 3),
                }
            )
            aliases = ["production", "latest", "v1-tuned"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="nlp-sport-classifier",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "test_top1_accuracy": tm["top1_accuracy"],
                    "test_top3_accuracy": tm["top3_accuracy"],
                    "test_top5_accuracy": tm["top5_accuracy"],
                    "n_classes": meta["n_classes"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="NLP TF-IDF + Profile 45-Sport Classifier (zero sport-name leakage).",
                aliases=aliases,
                registry_collection="nlp-sport-classifier",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 6 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "sport_nlp_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
