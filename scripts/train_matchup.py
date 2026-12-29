"""Task 5 training script: Symmetric Match & Team Win Predictor A vs. B & W&B logging."""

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

from src.ml.matchup import MatchWinPredictor, fit_matchup_bundle
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _save_leaderboard_png(bench_df, out_path: Path) -> Path:
    configure_matplotlib_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = bench_df.sort_values("roc_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    y_pos = range(len(df))
    ax.barh([y - 0.18 for y in y_pos], df["roc_auc"], height=0.35, color="#0F766E", label="CV ROC-AUC")
    ax.barh([y + 0.18 for y in y_pos], df["accuracy"], height=0.35, color="#D97706", label="CV Accuracy")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(df["model_family"].str.upper())
    ax.set_xlim(0.0, 1.0)
    ax.set_title("Task 5: Match & Team Win Predictor (A vs B) — 5-Fold CV", fontsize=11, fontweight="bold")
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

    print("Training Task 5: Symmetric Match & Team Win Predictor (A vs B, 2,935 matches)...")
    bundle = fit_matchup_bundle()
    meta = bundle["metadata"]
    bench_df = bundle["benchmark_df"]

    print("\nCV Leaderboard (higher ROC-AUC / accuracy better):")
    print(bench_df.to_string(index=False))
    print(
        f"\nPromoted: {meta['chosen_model']} | Calibration: {meta['calibration_method']} (coef={meta['temperature_coef']}) "
        f"| Matches: {meta['n_matches']} (Train+Val {meta['n_train_val']}, Test {meta['n_test']})"
    )
    print(f"CV OOF Metrics: {meta['cv_metrics_oof']}")
    print(f"Sealed Test Metrics: {meta['test_metrics']}")
    print(f"Presets: {[p['label'] for p in bundle['presets']]}")

    # Quick runtime symmetry check
    pred = MatchWinPredictor(bundle)
    p1 = pred.predict_matchup("Judo", "FRA", "JPN", "Medal Match", "Men")
    p2 = pred.predict_matchup("Judo", "JPN", "FRA", "Medal Match", "Men")
    sym_err = abs((p1["prob_a"] + p2["prob_a"]) - 1.0)
    print(f"Symmetry check FRA vs JPN ({p1['pct_a']:.1f}%) + JPN vs FRA ({p2['pct_a']:.1f}%) | err={sym_err:.2e}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "match_win_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 5 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    png_path = _save_leaderboard_png(bench_df, REPORTS_DIR / "t5_matchup_leaderboard.png")

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        for row in bench_df.itertuples(index=False):
            r = init_named_run(
                name=f"t5-match-{row.model_family}-cv5",
                job_type="classification-cv",
                group="step5-t5-match-win",
                tags=["step5", "task5", "matchup", row.model_family, "paris-2024"],
                config={"model_family": row.model_family, "cv": "StratifiedKFold(5, mirrored)", "n_matches": meta["n_matches"]},
                notes=f"Symmetric 5-fold CV for Match & Team Win Predictor ({row.model_family}).",
            )
            try:
                use_named_dataset_artifact(r, args.dataset_artifact)
                r.log(
                    {
                        "cv/roc_auc": float(row.roc_auc),
                        "cv/pr_auc": float(row.pr_auc),
                        "cv/accuracy": float(row.accuracy),
                        "cv/brier_score": float(row.brier_score),
                        "cv/log_loss": float(row.log_loss),
                        "cv/ece": float(row.ece),
                    }
                )
            finally:
                r.finish()

        run = init_named_run(
            name="t5-promote-match-win-v1",
            job_type="model-promotion",
            group="step5-t5-match-win",
            tags=["step5", "task5", "promotion", "match-win", "paris-2024"],
            config=meta,
            notes="Task 5 promoted exact anti-symmetric Match & Team Win Predictor A vs B (zero leakage, sealed test).",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "roc_auc", "pr_auc", "accuracy", "brier_score", "log_loss", "ece"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.roc_auc, row.pr_auc, row.accuracy, row.brier_score, row.log_loss, row.ece)

            tm = meta["test_metrics"]
            cm = meta["cv_metrics_oof"]
            run.log(
                {
                    "cv_oof/roc_auc": cm["roc_auc"],
                    "cv_oof/accuracy": cm["accuracy"],
                    "cv_oof/brier_score": cm["brier_score"],
                    "test/roc_auc": tm["roc_auc"],
                    "test/pr_auc": tm["pr_auc"],
                    "test/accuracy": tm["accuracy"],
                    "test/brier_score": tm["brier_score"],
                    "test/ece": tm["ece"],
                    "symmetry/max_err": float(sym_err),
                    "eval/t5_matchup_cv_leaderboard": lb_t,
                    "eval/t5_matchup_leaderboard": wandb.Image(str(png_path)),
                    "model/bundle_size_mb": round(bundle_mb, 3),
                }
            )
            aliases = ["production", "latest", "v1-final"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="match-win-predictor",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_accuracy": tm["accuracy"],
                    "test_brier_score": tm["brier_score"],
                    "n_matches": meta["n_matches"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="Exact anti-symmetric Match & Team Win Predictor A vs B (zero leakage).",
                aliases=aliases,
                registry_collection="match-win-predictor",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 5 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "matchup_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
