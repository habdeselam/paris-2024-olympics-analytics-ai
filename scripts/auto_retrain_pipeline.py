"""Continuous Training (CT) pipeline: drift check -> learning curves -> :challenger -> promotion gate."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import wandb

from src.ml.features import build_modeling_dataset, load_ml_source_tables
from src.ml.models import create_data_splits, default_model_params, fit_with_learning_curves
from src.ml.predict import MedalPredictor
from src.mlops.monitoring import get_monitor
from src.mlops.wandb_registry import (
    configure_wandb_metrics,
    evaluate_and_promote_model,
    init_named_run,
    register_challenger_artifact,
    send_wandb_alert,
    use_named_dataset_artifact,
)

MODELS_DIR = ROOT_DIR / "models"


def _load_member_params(family: str) -> dict[str, Any]:
    path = MODELS_DIR / f"best_params_{family}_v2.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return dict(data.get("params", default_model_params(family)))
        except Exception:
            pass
    return default_model_params(family)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Run CT check even if live PSI < 0.25.")
    parser.add_argument(
        "--demo-challenger",
        action="store_true",
        help="Log real CatBoost/LightGBM/XGBoost learning curves, register :challenger, and dry-run the promotion gate.",
    )
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--max-ece", type=float, default=0.02)
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    predictor = MedalPredictor.load_default()
    mon = get_monitor()
    drift = mon.compute_drift_report(predictor.train_feature_stats)
    print(
        f"Drift check: status={drift['overall_status']} | max_psi={drift['max_psi']:.4f} "
        f"| n_queries={drift['n_queries']}"
    )

    if not args.force and not args.demo_challenger and drift["overall_status"] != "Drift Alert":
        print("No Drift Alert detected. Nothing to retrain. (Use --force or --demo-challenger to run anyway.)")
        return

    tables = load_ml_source_tables()
    X, y, groups, _ = build_modeling_dataset(tables)
    splits = create_data_splits(X, y, groups, test_size=0.16, cal_size=0.16, random_state=42)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_cal, y_cal = splits["X_cal"], splits["y_cal"]

    run = init_named_run(
        name="ct-challenger-gate-t1-v2",
        job_type="ct-gate",
        group="step5-continuous-training",
        tags=["step5", "ct", "challenger-gate", "learning-curves", "paris-2024"],
        config={
            "mode": "demo-challenger" if args.demo_challenger else "drift-triggered",
            "min_improvement": args.min_improvement,
            "max_ece": args.max_ece,
            "drift_status": drift["overall_status"],
            "drift_max_psi": drift["max_psi"],
        },
        notes="Logs per-iteration boosting learning curves, registers :staging/:challenger, and runs Champion-Challenger gate.",
    )
    try:
        configure_wandb_metrics(run)
        use_named_dataset_artifact(run, args.dataset_artifact)

        curve_summary: dict[str, dict[str, Any]] = {}
        print("\nRecording real per-iteration train/val boosting curves (Train -> Cal):")
        for fam in ("catboost", "lgbm", "xgb"):
            params = _load_member_params(fam)
            res = fit_with_learning_curves(
                model_family=fam,
                params=params,
                X_train=X_train,
                y_train=y_train,
                X_val=X_cal,
                y_val=y_cal,
                random_state=42,
                run=run,
                log_every=15,
                prefix=f"{fam}_",
            )
            curve_summary[fam] = {
                "best_iteration": res["best_iteration"],
                "best_val_logloss": res["best_val_logloss"],
                "val_pr_auc": res["val_pr_auc"],
                "val_roc_auc": res["val_roc_auc"],
                "n_iterations": len(res["steps"]),
            }
            print(
                f"  {fam:9s}: best_iter={res['best_iteration']:3d}/{len(res['steps'])} "
                f"| best_val_logloss={res['best_val_logloss']:.5f} "
                f"| cal_PR-AUC={res['val_pr_auc']:.4f} | cal_ROC-AUC={res['val_roc_auc']:.4f}"
            )

        lc_table = wandb.Table(
            columns=["model_family", "n_iterations", "best_iteration", "best_val_logloss", "cal_pr_auc", "cal_roc_auc"]
        )
        for fam, cs in curve_summary.items():
            lc_table.add_data(
                fam,
                cs["n_iterations"],
                cs["best_iteration"],
                cs["best_val_logloss"],
                cs["val_pr_auc"],
                cs["val_roc_auc"],
            )
        run.log({"eval/ct_learning_curves_summary": lc_table})

        meta_path = MODELS_DIR / "metadata.json"
        prod_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        tm = prod_meta.get("test_metrics_calibrated", {})
        challenger_meta = {
            "feature_version": prod_meta.get("feature_version", "v2"),
            "model_family": prod_meta.get("model_family", "ensemble_v2"),
            "members": prod_meta.get("members", {}),
            "dataset_artifact": args.dataset_artifact,
            "calibration_method": prod_meta.get("calibration_method", "isotonic"),
            "decision_threshold": prod_meta.get("decision_threshold", 0.28),
            "test_pr_auc": tm.get("pr_auc"),
            "test_roc_auc": tm.get("roc_auc"),
            "test_brier_score": tm.get("brier_score"),
            "test_ece": tm.get("ece"),
            "ct_origin": "demo-challenger" if args.demo_challenger else "drift-triggered",
            "drift_max_psi": drift["max_psi"],
        }

        bundle_path = MODELS_DIR / "athlete_medal_model.joblib"
        art, reg_path = register_challenger_artifact(
            run=run,
            task_key="task1",
            model_path=bundle_path,
            metadata=challenger_meta,
            description=(
                "CT challenger snapshot registered with :staging/:challenger aliases "
                "for Champion-Challenger gate verification (production untouched)."
            ),
            version_tag="challenger-ct-demo" if args.demo_challenger else "challenger-ct-auto",
        )
        print(f"\nRegistered challenger artifact: {art.name} ({art.aliases}) -> {reg_path}")

        decision = evaluate_and_promote_model(
            task_key="task1",
            challenger_alias="challenger",
            production_alias="production",
            min_improvement=args.min_improvement,
            max_ece=args.max_ece,
            dry_run=True if args.demo_challenger else False,
            run=run,
        )
        print("\nChampion-Challenger Gate Decision:")
        print(json.dumps(decision, indent=2))

        gate_table = wandb.Table(
            columns=["task_key", "challenger_version", "production_version", "metric_key", "challenger_val", "prod_val", "delta", "approved", "dry_run", "reason"]
        )
        gate_table.add_data(
            decision["task_key"],
            str(decision.get("challenger_version")),
            str(decision.get("production_version")),
            decision["metric_key"],
            decision.get("challenger_value"),
            decision.get("production_value"),
            decision.get("delta"),
            decision["approved"],
            decision["dry_run"],
            decision["reason"],
        )
        run.log({"governance/promotion_gate_decision": gate_table})

        if not decision["approved"]:
            # Already emitted WARN alert inside evaluate_and_promote_model when run is passed
            pass
        elif args.demo_challenger:
            send_wandb_alert(
                run,
                title="CT Gate Demo Complete (Dry-Run)",
                text=decision["reason"],
                level="INFO",
                wait_duration_minutes=0,
            )
    finally:
        run.finish()


if __name__ == "__main__":
    main()
