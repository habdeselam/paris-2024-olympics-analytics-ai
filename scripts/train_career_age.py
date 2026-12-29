"""Task 8 (#9) training script: Peak Age & Career Window Forecaster with W&B diagnostics."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.career_age import fit_career_age_bundle
from src.ml.diagnostics import save_binary_diagnostic_plots
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _load_tuned_params() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    path = MODELS_DIR / "best_params_t8_catboost.json"
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if float(data.get("cv_pr_auc", -1.0)) >= float(data.get("baseline_cv_pr_auc", 0.0)):
        return {"catboost": dict(data["params"])}, {"catboost": str(data.get("sweep_id", ""))}
    return {}, {}


def _save_peak_age_bands_png(sport_age_stats: dict[str, dict[str, float]], out_path: Path) -> Path:
    configure_matplotlib_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(sport_age_stats.items(), key=lambda kv: kv[1]["p50"])
    # Show youngest 10 + oldest 10 for crisp readability
    picked = items[:10] + items[-10:]
    labels = [sp for sp, _ in picked]
    p25 = [d["p25"] for _, d in picked]
    p50 = [d["p50"] for _, d in picked]
    p75 = [d["p75"] for _, d in picked]

    fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=160)
    y = range(len(labels))
    for i in y:
        ax.plot([p25[i], p75[i]], [i, i], color="#D97706", lw=4.0, solid_capstyle="round", alpha=0.65)
    ax.scatter(p50, list(y), color="#0F766E", s=55, zorder=5, label="Median Medallist Age (P50)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Age (Years)")
    ax.set_title("Paris 2024 Peak Age Bands — Youngest 10 vs Oldest 10 Sports (P25–P75 IQR)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    fparams, sweep_ids = _load_tuned_params()
    print(f"Training Task 8 (#9): Peak Age & Career Window Forecaster (tuned={sorted(fparams.keys())})...")
    bundle, diag = fit_career_age_bundle(family_params=fparams or None, return_diagnostics=True)
    meta = bundle["metadata"]
    if sweep_ids:
        meta["sweep_ids"] = sweep_ids
    bench_df = bundle["benchmark_df"]
    shap_df = diag["shap_df"]

    print("\nEngine A (Quantile Peak Age) Test Metrics:", meta["engine_a_metrics"])
    print("\nEngine B (Career Trajectory) CV Leaderboard:")
    print(bench_df.to_string(index=False))
    print(f"\nPromoted: {meta['chosen_model']} | Sealed Test: {meta['test_metrics']}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "peak_age_career_forecaster.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 8 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    bands_png = _save_peak_age_bands_png(bundle["sport_age_stats"], REPORTS_DIR / "t8_peak_age_bands.png")
    diag_paths = save_binary_diagnostic_plots(
        y_test=diag["y_test"],
        p_raw=diag["p_test_raw"],
        p_cal=diag["p_test_cal"],
        shap_df=shap_df,
        out_dir=REPORTS_DIR,
        prefix="t8",
        model_label=meta["chosen_model"],
        pos_label="Medallist",
        neg_label="Non-Medal",
        threshold=0.5,
    )
    (MODELS_DIR / "t8_shap_summary.json").write_text(
        json.dumps({"shap_family": diag["shap_family"], "top_features": shap_df.head(20).to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        for row in bench_df.itertuples(index=False):
            r = init_named_run(
                name=f"t8-age-{row.model_family}-cv5",
                job_type="classification-cv",
                group="step8-t8-peak-age-career",
                tags=["step8", "task8", "career-age", row.model_family, "paris-2024"],
                config={"model_family": row.model_family, "n_rows": meta["n_athletes_engine_b"]},
                notes=f"5-fold CV for Peak Age Career Trajectory Classifier ({row.model_family}).",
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
            name="t8-promote-peak-age-career-v1",
            job_type="model-promotion",
            group="step8-t8-peak-age-career",
            tags=["step8", "task8", "career-age", "promotion", "tuned", "shap", "paris-2024"],
            config=meta,
            notes="Task 8 promoted dual-engine Peak Age Quantile Regressor + Career Trajectory Forecaster.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "f1", "accuracy"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.pr_auc, row.roc_auc, row.brier_score, row.log_loss, row.ece, row.f1, row.accuracy)

            sp_t = wandb.Table(columns=["sport", "p25_age", "p50_peak_age", "p75_age", "all_mean_age", "medallists"])
            for sp, d in sorted(bundle["sport_age_stats"].items(), key=lambda kv: kv[1]["p50"]):
                sp_t.add_data(sp, d["p25"], d["p50"], d["p75"], d["all_mean"], d["med_count"])

            shap_t = wandb.Table(columns=["rank", "feature", "label", "mean_abs_shap", "mean_signed_shap"])
            for i, row in enumerate(shap_df.head(20).itertuples(index=False), start=1):
                shap_t.add_data(i, row.feature, row.label, float(row.mean_abs_shap), float(row.mean_signed_shap))

            tm, cm, ea = meta["test_metrics"], meta["cv_metrics_oof"], meta["engine_a_metrics"]
            payload: dict[str, Any] = {
                "engine_a/median_mae_years": ea["median_mae_years"],
                "engine_a/iqr_coverage": ea["empirical_iqr_coverage"],
                "engine_a/pinball_q50": ea["pinball_q50"],
                "cv_oof/pr_auc": cm["pr_auc"],
                "cv_oof/roc_auc": cm["roc_auc"],
                "test/pr_auc": tm["pr_auc"],
                "test/roc_auc": tm["roc_auc"],
                "test/brier_score": tm["brier_score"],
                "test/ece": tm["ece"],
                "test/f1": tm["f1"],
                "test/accuracy": tm["accuracy"],
                "eval/t8_career_cv_leaderboard": lb_t,
                "eval/t8_sport_peak_windows_45": sp_t,
                "eval/t8_shap_global_table": shap_t,
                "eval/t8_peak_age_bands": wandb.Image(str(bands_png)),
                "model/bundle_size_mb": round(bundle_mb, 3),
            }
            for k, path in diag_paths.items():
                payload[f"eval/t8_{k}"] = wandb.Image(str(path))
            run.log(payload)

            aliases = ["production", "latest", "v1-tuned"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="peak-age-career-forecaster",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "engine_a_mae_years": ea["median_mae_years"],
                    "test_pr_auc": tm["pr_auc"],
                    "test_roc_auc": tm["roc_auc"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="Dual-engine Peak Age Quantile Window & 8-Year Career Trajectory Forecaster.",
                aliases=aliases,
                registry_collection="peak-age-career-forecaster",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 8 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "career_age_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
