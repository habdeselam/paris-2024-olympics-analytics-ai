"""Task 4 training script: Road-to-Final / Advancement Predictor & W&B logging."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.advancement import fit_advancement_bundle
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _save_leaderboard_png(bench_df, out_path: Path) -> Path:
    configure_matplotlib_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = bench_df.sort_values("pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    y_pos = range(len(df))
    ax.barh([y - 0.18 for y in y_pos], df["pr_auc"], height=0.35, color="#0F766E", label="CV PR-AUC")
    ax.barh([y + 0.18 for y in y_pos], df["roc_auc"], height=0.35, color="#D97706", label="CV ROC-AUC")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(df["model_family"].str.upper())
    ax.set_xlim(0.0, 1.0)
    ax.set_title("Task 4: Road-to-Final Predictor — Event-Grouped 5-Fold CV", fontsize=11, fontweight="bold")
    ax.set_xlabel("Score")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    print("Training Task 4: Road-to-Final / Advancement Predictor (event-grouped CV + sealed test)...")
    bundle = fit_advancement_bundle()
    meta = bundle["metadata"]
    bench_df = bundle["benchmark_df"]

    print("\nCV Leaderboard (higher PR-AUC / ROC-AUC better):")
    print(bench_df.to_string(index=False))
    print(
        f"\nPromoted: {meta['chosen_model']} | Calibration: {meta['calibration_method']} "
        f"| Rows: {meta['n_rows']} (Train+Val {meta['n_train_val']}, Test {meta['n_test']})"
    )
    print(f"CV OOF Metrics: {meta['cv_metrics_oof']}")
    print(f"Sealed Test Metrics: {meta['test_metrics']}")
    print(f"Presets extracted: {[p['label'] for p in bundle['presets']]}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "road_to_final_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 4 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    png_path = _save_leaderboard_png(bench_df, REPORTS_DIR / "t4_advancement_leaderboard.png")

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        for row in bench_df.itertuples(index=False):
            r = init_named_run(
                name=f"t4-adv-{row.model_family}-cv5",
                job_type="classification-cv",
                group="step4-t4-road-to-final",
                tags=["step4", "task4", "advancement", row.model_family, "paris-2024"],
                config={"model_family": row.model_family, "cv": "StratifiedGroupKFold(5, event_code)", "n_rows": meta["n_rows"]},
                notes=f"Event-grouped 5-fold CV for Road-to-Final classifier ({row.model_family}).",
            )
            try:
                use_named_dataset_artifact(r, args.dataset_artifact)
                r.log(
                    {
                        "cv/pr_auc": float(row.pr_auc),
                        "cv/roc_auc": float(row.roc_auc),
                        "cv/brier_score": float(row.brier_score),
                        "cv/log_loss": float(row.log_loss),
                        "cv/ece": float(row.ece),
                        "cv/f1": float(row.f1),
                    }
                )
            finally:
                r.finish()

        run = init_named_run(
            name="t4-promote-road-to-final-v1",
            job_type="model-promotion",
            group="step4-t4-road-to-final",
            tags=["step4", "task4", "promotion", "road-to-final", "paris-2024"],
            config=meta,
            notes="Task 4 promoted Road-to-Final / Advancement Predictor (zero post-round leakage, sealed test event-grouped).",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "f1", "accuracy"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.pr_auc, row.roc_auc, row.brier_score, row.log_loss, row.ece, row.f1, row.accuracy)

            tm = meta["test_metrics"]
            cm = meta["cv_metrics_oof"]
            run.log(
                {
                    "cv_oof/pr_auc": cm["pr_auc"],
                    "cv_oof/roc_auc": cm["roc_auc"],
                    "cv_oof/brier_score": cm["brier_score"],
                    "test/pr_auc": tm["pr_auc"],
                    "test/roc_auc": tm["roc_auc"],
                    "test/brier_score": tm["brier_score"],
                    "test/ece": tm["ece"],
                    "test/f1": tm["f1"],
                    "test/accuracy": tm["accuracy"],
                    "eval/t4_advancement_cv_leaderboard": lb_t,
                    "eval/t4_advancement_leaderboard": wandb.Image(str(png_path)),
                    "model/bundle_size_mb": round(bundle_mb, 3),
                }
            )
            aliases = ["production", "latest", "v1-final"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="road-to-final-predictor",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "test_pr_auc": tm["pr_auc"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_brier_score": tm["brier_score"],
                    "n_rows": meta["n_rows"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="Calibrated Road-to-Final / Advancement Predictor (zero post-round leakage).",
                aliases=aliases,
                registry_collection="road-to-final-predictor",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 4 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "advancement_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
