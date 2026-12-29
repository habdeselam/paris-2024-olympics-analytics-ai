"""Task 4 training script: Road-to-Final Predictor (tuned params, SHAP, full W&B diagnostics)."""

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

from src.ml.advancement import fit_advancement_bundle
from src.ml.diagnostics import save_binary_diagnostic_plots
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _load_tuned_params() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    fparams: dict[str, dict[str, Any]] = {}
    sweep_ids: dict[str, str] = {}
    for fam in ("catboost", "lgbm"):
        path = MODELS_DIR / f"best_params_t4_{fam}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if float(data.get("cv_pr_auc", -1.0)) >= float(data.get("baseline_cv_pr_auc", 0.0)):
            fparams[fam] = dict(data["params"])
            if data.get("sweep_id"):
                sweep_ids[fam] = str(data["sweep_id"])
    return fparams, sweep_ids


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

    family_params, sweep_ids = _load_tuned_params()
    if family_params:
        print(f"Loaded tuned T4 params for {sorted(family_params.keys())} (sweeps={sweep_ids})")
    print("Training Task 4: Road-to-Final / Advancement Predictor (event-grouped CV + sealed test + TreeSHAP)...")

    bundle, diag = fit_advancement_bundle(family_params=family_params or None, return_diagnostics=True)
    meta = bundle["metadata"]
    if sweep_ids:
        meta["sweep_ids"] = sweep_ids
    bench_df = bundle["benchmark_df"]
    shap_df = diag["shap_df"]

    print("\nCV Leaderboard (higher PR-AUC / ROC-AUC better):")
    print(bench_df.to_string(index=False))
    print(
        f"\nPromoted: {meta['chosen_model']} | Calibration: {meta['calibration_method']} "
        f"| Rows: {meta['n_rows']} (Train+Val {meta['n_train_val']}, Test {meta['n_test']})"
    )
    print(f"CV OOF Metrics: {meta['cv_metrics_oof']}")
    print(f"Sealed Test Metrics: {meta['test_metrics']}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "road_to_final_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 4 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    lb_png = _save_leaderboard_png(bench_df, REPORTS_DIR / "t4_advancement_leaderboard.png")
    diag_paths = save_binary_diagnostic_plots(
        y_test=diag["y_test"],
        p_raw=diag["p_test_raw"],
        p_cal=diag["p_test_cal"],
        shap_df=shap_df,
        out_dir=REPORTS_DIR,
        prefix="t4",
        model_label=meta["chosen_model"],
        pos_label="Reached Final",
        neg_label="Eliminated",
        threshold=0.5,
    )
    shap_json_path = MODELS_DIR / "t4_shap_summary.json"
    shap_json_path.write_text(
        json.dumps(
            {
                "shap_family": diag["shap_family"],
                "top_features": shap_df.head(20).to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        is_tuned = bool(family_params)
        run_name = "t4-promote-road-to-final-v2-tuned" if is_tuned else "t4-promote-road-to-final-v1"
        tags = ["step4", "task4", "promotion", "shap", "paris-2024"] + (["tuned"] if is_tuned else [])
        aliases = ["production", "latest", "v2-tuned"] if is_tuned else ["production", "latest", "v1-final"]

        run = init_named_run(
            name=run_name,
            job_type="model-promotion",
            group="step4-t4-road-to-final",
            tags=tags,
            config=meta,
            notes="Task 4 promoted Road-to-Final Predictor with sweep-tuned params, calibration curve, ROC/PR, CM & TreeSHAP.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            lb_t = wandb.Table(columns=["model_family", "pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "f1", "accuracy"])
            for row in bench_df.itertuples(index=False):
                lb_t.add_data(row.model_family, row.pr_auc, row.roc_auc, row.brier_score, row.log_loss, row.ece, row.f1, row.accuracy)

            shap_t = wandb.Table(columns=["rank", "feature", "label", "mean_abs_shap", "mean_signed_shap"])
            for i, row in enumerate(shap_df.head(20).itertuples(index=False), start=1):
                shap_t.add_data(i, row.feature, row.label, float(row.mean_abs_shap), float(row.mean_signed_shap))

            tm = meta["test_metrics"]
            cm = meta["cv_metrics_oof"]
            payload: dict[str, Any] = {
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
                "eval/t4_shap_global_table": shap_t,
                "eval/t4_advancement_leaderboard": wandb.Image(str(lb_png)),
                "model/bundle_size_mb": round(bundle_mb, 3),
            }
            for key, path in diag_paths.items():
                payload[f"eval/t4_{key}"] = wandb.Image(str(path))
            run.log(payload)

            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="road-to-final-predictor",
                model_path=bundle_path,
                metadata={
                    "chosen_model": meta["chosen_model"],
                    "tuned_families": meta["tuned_families"],
                    "test_pr_auc": tm["pr_auc"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_brier_score": tm["brier_score"],
                    "n_rows": meta["n_rows"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="Tuned & calibrated Road-to-Final / Advancement Predictor (full diagnostics + TreeSHAP).",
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
