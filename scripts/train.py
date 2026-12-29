"""Task 1a: 5-fold Stratified CV baseline benchmark across 5 model families (v2 features)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.features import (
    EXCLUDED_LEAKAGE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_modeling_dataset,
    load_ml_source_tables,
)
from src.ml.models import (
    SUPPORTED_MODEL_FAMILIES,
    build_model_pipeline,
    create_data_splits,
    cross_validate_pipeline,
    default_model_params,
)

MODELS_DIR = ROOT_DIR / "models"


def _log_baseline_run(
    model_family: str,
    params: dict[str, Any],
    cv_res: dict[str, Any],
    split_sizes: dict[str, Any],
    elapsed_sec: float,
    dataset_artifact: str,
    comparison_rows: list[dict[str, Any]] | None = None,
) -> str | None:
    import wandb

    from src.mlops.wandb_registry import init_named_run, use_named_dataset_artifact

    run_name = f"t1-baseline-{model_family}-cv5-v2"
    config = {
        "pipeline": "step3-t1-baseline-cv5-v2",
        "model_family": model_family,
        "params": params,
        "n_splits": 5,
        "cv_strategy": "StratifiedKFold",
        "n_raw_features": len(RAW_FEATURE_COLUMNS),
        "split_sizes": split_sizes,
        "dataset_artifact": dataset_artifact,
        "leakage_excluded_count": len(EXCLUDED_LEAKAGE_COLUMNS),
    }
    run = init_named_run(
        name=run_name,
        job_type="baseline-cv",
        group="step3-t1-baseline-cv5-v2",
        tags=["step3", "task1", "baseline", "v2", model_family, "paris-2024"],
        config=config,
        notes=f"5-fold Stratified CV baseline (v2 pre-Games features) for {model_family}. Sealed Test untouched.",
    )
    try:
        use_named_dataset_artifact(run, dataset_artifact)
        s = cv_res["summary"]
        oof = cv_res["oof_metrics"]
        run.log(
            {
                "cv/pr_auc": s["pr_auc_mean"],
                "cv/pr_auc_std": s["pr_auc_std"],
                "cv/roc_auc": s["roc_auc_mean"],
                "cv/roc_auc_std": s["roc_auc_std"],
                "cv/brier_score": s["brier_score_mean"],
                "cv/brier_score_std": s["brier_score_std"],
                "cv/log_loss": s["log_loss_mean"],
                "cv/ece": s["ece_mean"],
                "cv/f1_opt": s["f1_opt_mean"],
                "cv/lift_at_10pct": s["lift_at_10pct_mean"],
                "cv/precision_at_10pct": s["precision_at_10pct_mean"],
                "oof/pr_auc": oof["pr_auc"],
                "oof/roc_auc": oof["roc_auc"],
                "oof/brier_score": oof["brier_score"],
                "oof/ece": oof["ece"],
                "oof/f1_opt": oof["f1_opt"],
                "oof/optimal_threshold": oof["threshold"],
                "runtime/cv_seconds": round(elapsed_sec, 2),
            }
        )
        fold_table = wandb.Table(
            columns=["fold", "pr_auc", "roc_auc", "brier_score", "log_loss", "ece", "f1_opt", "lift_at_10pct"]
        )
        for i, fm in enumerate(cv_res["fold_metrics"], start=1):
            fold_table.add_data(
                i,
                round(fm["pr_auc"], 5),
                round(fm["roc_auc"], 5),
                round(fm["brier_score"], 5),
                round(fm["log_loss"], 5),
                round(fm["ece"], 5),
                round(fm["f1_opt"], 5),
                round(fm["lift_at_10pct"], 4),
            )
        run.log({"eval/cv_folds": fold_table})

        if comparison_rows:
            comp_table = wandb.Table(
                columns=[
                    "model_family",
                    "cv_pr_auc_mean",
                    "cv_pr_auc_std",
                    "cv_roc_auc_mean",
                    "cv_brier_mean",
                    "cv_log_loss_mean",
                    "cv_ece_mean",
                    "cv_f1_opt_mean",
                    "cv_lift_at_10pct",
                    "runtime_sec",
                ]
            )
            for row in comparison_rows:
                comp_table.add_data(
                    row["model_family"],
                    row["cv_pr_auc_mean"],
                    row["cv_pr_auc_std"],
                    row["cv_roc_auc_mean"],
                    row["cv_brier_mean"],
                    row["cv_log_loss_mean"],
                    row["cv_ece_mean"],
                    row["cv_f1_opt_mean"],
                    row["cv_lift_at_10pct"],
                    row["runtime_sec"],
                )
            run.log({"eval/baseline_comparison": comp_table})
        return str(run.url)
    finally:
        run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true", help="Log each named baseline CV run to W&B.")
    parser.add_argument(
        "--dataset-artifact",
        default="paris-2024-clean-dataset:v3-step1-final",
        help="W&B dataset artifact ref for lineage linking.",
    )
    parser.add_argument(
        "--models",
        default=",".join(SUPPORTED_MODEL_FAMILIES),
        help="Comma-separated model families (logreg,rf,xgb,lgbm,catboost).",
    )
    args = parser.parse_args()

    families = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for fam in families:
        if fam not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"Invalid model family '{fam}'. Choose from {SUPPORTED_MODEL_FAMILIES}.")

    print("Loading processed Paris 2024 tables and building v2 pre-Games features...")
    tables = load_ml_source_tables()
    X, y, groups, _ = build_modeling_dataset(tables)
    splits = create_data_splits(X, y, groups, test_size=0.16, cal_size=0.16, random_state=42)
    split_sizes = {
        "total": int(len(y)),
        "train": int(len(splits["y_train"])),
        "cal": int(len(splits["y_cal"])),
        "test_sealed": int(len(splits["y_test"])),
        "positive_rate_total": round(float(y.mean()), 5),
        "positive_rate_train": round(float(splits["y_train"].mean()), 5),
        "positive_rate_cal": round(float(splits["y_cal"].mean()), 5),
        "positive_rate_test": round(float(splits["y_test"].mean()), 5),
    }
    print(
        f"Dataset v2: {len(X):,} rows x {X.shape[1]} raw pre-Games features "
        f"| pos_rate={y.mean()*100:.2f}% "
        f"| Train={split_sizes['train']:,} / Cal={split_sizes['cal']:,} / Sealed Test={split_sizes['test_sealed']:,}"
    )

    results_cache: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []
    comparison_rows: list[dict[str, Any]] = []

    print("\nRunning 5-fold Stratified CV on Train split (Sealed Test untouched):")
    print(f"{'Model':9s} {'PR-AUC':>14s} {'ROC-AUC':>14s} {'Brier':>8s} {'LogLoss':>8s} {'ECE':>8s} {'F1*':>8s} {'Lift@10%':>9s} {'Sec':>6s}")
    for fam in families:
        params = default_model_params(fam)
        pipe = build_model_pipeline(fam, params=params, random_state=42)
        t0 = time.perf_counter()
        cv_res = cross_validate_pipeline(pipe, splits["X_train"], splits["y_train"], n_splits=5, random_state=42)
        elapsed = time.perf_counter() - t0
        s = cv_res["summary"]
        row = {
            "model_family": fam,
            "params": params,
            "cv_pr_auc_mean": round(s["pr_auc_mean"], 5),
            "cv_pr_auc_std": round(s["pr_auc_std"], 5),
            "cv_roc_auc_mean": round(s["roc_auc_mean"], 5),
            "cv_roc_auc_std": round(s["roc_auc_std"], 5),
            "cv_brier_mean": round(s["brier_score_mean"], 5),
            "cv_log_loss_mean": round(s["log_loss_mean"], 5),
            "cv_ece_mean": round(s["ece_mean"], 5),
            "cv_f1_opt_mean": round(s["f1_opt_mean"], 5),
            "cv_lift_at_10pct": round(s["lift_at_10pct_mean"], 4),
            "cv_precision_at_10pct": round(s["precision_at_10pct_mean"], 5),
            "oof_threshold": round(cv_res["oof_metrics"]["threshold"], 4),
            "runtime_sec": round(elapsed, 2),
        }
        comparison_rows.append(row)
        results_cache.append((fam, params, cv_res, elapsed))
        print(
            f"{fam:9s} {s['pr_auc_mean']:.4f}±{s['pr_auc_std']:.4f} "
            f"{s['roc_auc_mean']:.4f}±{s['roc_auc_std']:.4f} "
            f"{s['brier_score_mean']:8.4f} {s['log_loss_mean']:8.4f} "
            f"{s['ece_mean']:8.4f} {s['f1_opt_mean']:8.4f} "
            f"{s['lift_at_10pct_mean']:8.2f}x {elapsed:6.1f}"
        )

    ranked = sorted(comparison_rows, key=lambda r: r["cv_pr_auc_mean"], reverse=True)
    winner = ranked[0]
    best_gbdt = next((r for r in ranked if r["model_family"] in ("lgbm", "catboost", "xgb")), winner)
    print(f"\nBest overall baseline by CV PR-AUC: {winner['model_family']} ({winner['cv_pr_auc_mean']:.4f})")
    print(f"Best GBDT baseline:                 {best_gbdt['model_family']} ({best_gbdt['cv_pr_auc_mean']:.4f})")

    run_urls: dict[str, str] = {}
    if args.log_wandb:
        print("\nLogging named baseline runs to W&B...")
        for fam, params, cv_res, elapsed in results_cache:
            comp_arg = ranked if fam == winner["model_family"] else None
            url = _log_baseline_run(
                model_family=fam,
                params=params,
                cv_res=cv_res,
                split_sizes=split_sizes,
                elapsed_sec=elapsed,
                dataset_artifact=args.dataset_artifact,
                comparison_rows=comp_arg,
            )
            if url:
                run_urls[fam] = url
                print(f"  t1-baseline-{fam}-cv5-v2 -> {url}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "baseline_comparison.json"
    payload = {
        "feature_version": "v2",
        "split_sizes": split_sizes,
        "dataset_artifact": args.dataset_artifact,
        "winner_family": winner["model_family"],
        "best_gbdt_family": best_gbdt["model_family"],
        "raw_features": RAW_FEATURE_COLUMNS,
        "excluded_leakage_columns": list(EXCLUDED_LEAKAGE_COLUMNS),
        "results": ranked,
        "wandb_run_urls": run_urls,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved baseline comparison to {out_path}")


if __name__ == "__main__":
    main()
