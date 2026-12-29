"""Task 3 training script: 206-NOC Delegation Forecaster CV, OOF index & W&B logging."""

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

from src.ml.delegation import DelegationForecaster, fit_delegation_bundle
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _save_overperformers_png(ov_df, out_path: Path) -> Path:
    configure_matplotlib_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = ov_df.sort_values("overperformance_z", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    colors = ["#C59B27" if z >= 1.2 else "#0F5C6E" for z in top["overperformance_z"]]
    ax.barh(top["country"] + " (" + top["country_code"] + ")", top["overperformance_z"], color=colors)
    ax.set_title("Task 3: Top 'Punching Above Their Weight' Delegations (OOF Z-Score)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Standardized Log-Residual Overperformance Z-Score (Out-of-Fold)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    print("Training Task 3: 206-NOC Delegation Medal Forecaster (5x5 Repeated Stratified CV)...")
    bundle = fit_delegation_bundle()
    meta = bundle["metadata"]
    bench_df = bundle["benchmark_df"]
    ov_df = bundle["overperformance_df"]

    print(f"\nBenchmark leaderboard (lower RMSLE is better):")
    print(bench_df.to_string(index=False))
    print(f"\nPromoted model: {meta['chosen_model']} | OOF metrics={meta['metrics_oof']} | q80_log={meta['q80_log_conformal']}")
    print("Top 5 overperformers (OOF Z):", [(r["country_code"], r["actual_medals"], r["expected_medals_oof"], r["overperformance_z"]) for r in meta["top_overperformers"][:5]])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "delegation_forecaster.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 3 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    bar_png = _save_overperformers_png(ov_df, REPORTS_DIR / "t3_overperformers_bar.png")

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            log_plotly_html,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        for row in bench_df.itertuples(index=False):
            r = init_named_run(
                name=f"t3-reg-{row.model_family}-cv5",
                job_type="regression-cv",
                group="step3-t3-delegation-reg",
                tags=["step3", "task3", "regression", row.model_family, "paris-2024"],
                config={"model_family": row.model_family, "cv": "RepeatedStratifiedKFold(5x5)", "n_nocs": 206},
                notes=f"Repeated 5x5 Stratified CV on 206 NOCs (zero medal leakage) for {row.model_family}.",
            )
            try:
                use_named_dataset_artifact(r, args.dataset_artifact)
                r.log(
                    {
                        "cv/rmse": float(row.rmse),
                        "cv/mae": float(row.mae),
                        "cv/rmsle": float(row.rmsle),
                        "cv/r2": float(row.r2),
                        "cv/spearman_rho": float(row.spearman_rho),
                        "cv/medalling_f1": float(row.medalling_f1),
                    }
                )
            finally:
                r.finish()

        run = init_named_run(
            name="t3-promote-delegation-v1",
            job_type="model-promotion",
            group="step3-t3-delegation-reg",
            tags=["step3", "task3", "promotion", "regression", "overperformance", "paris-2024"],
            config=meta,
            notes="Task 3 promoted 206-NOC Delegation Medal Forecaster with strictly OOF Overperformance Index & 80% conformal band.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "rmse", "mae", "rmsle", "r2", "spearman_rho", "medalling_f1"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.rmse, row.mae, row.rmsle, row.r2, row.spearman_rho, row.medalling_f1)

            ov_t = wandb.Table(
                columns=["country_code", "country", "continent", "total_athletes", "actual_medals", "expected_oof", "delta", "ratio", "z_score"]
            )
            for row in ov_df.sort_values("overperformance_z", ascending=False).itertuples(index=False):
                ov_t.add_data(
                    row.country_code,
                    row.country,
                    row.continent,
                    int(row.total_athletes),
                    int(row.actual_medals),
                    float(row.expected_medals_oof),
                    float(row.overperformance_delta),
                    float(row.overperformance_ratio),
                    float(row.overperformance_z),
                )

            m_oof = meta["metrics_oof"]
            run.log(
                {
                    "oof/rmse": m_oof["rmse"],
                    "oof/mae": m_oof["mae"],
                    "oof/rmsle": m_oof["rmsle"],
                    "oof/r2": m_oof["r2"],
                    "oof/spearman_rho": m_oof["spearman_rho"],
                    "oof/medalling_f1": m_oof["medalling_f1"],
                    "conformal/q80_log": meta["q80_log_conformal"],
                    "eval/t3_regression_cv_leaderboard": lb_t,
                    "eval/t3_overperformance_index_206_nocs": ov_t,
                    "eval/t3_overperformers_bar": wandb.Image(str(bar_png)),
                    "model/bundle_size_mb": round(bundle_mb, 3),
                }
            )
            fc = DelegationForecaster(bundle)
            log_plotly_html(run, "eval/t3_actual_vs_expected_scatter", fc.plot_overperformance_scatter(scope="all"))

            aliases = ["production", "latest", "v1-final"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="delegation-medal-forecaster",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "oof_rmsle": m_oof["rmsle"],
                    "oof_r2": m_oof["r2"],
                    "oof_spearman_rho": m_oof["spearman_rho"],
                    "n_nocs": 206,
                    "dataset_artifact": args.dataset_artifact,
                },
                description="206-NOC Delegation Medal Forecaster & OOF Overperformance Index (zero medal leakage).",
                aliases=aliases,
                registry_collection="delegation-medal-forecaster",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 3 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "delegation_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
