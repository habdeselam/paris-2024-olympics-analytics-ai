"""Step 3b: Named W&B Bayesian hyperparameter sweep, calibration, sealed test, SHAP & Registry."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import WANDB_ENTITY, WANDB_PROJECT
from src.ml.explain import compute_global_shap, save_global_shap_plots
from src.ml.features import (
    EXCLUDED_LEAKAGE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_modeling_dataset,
    compute_training_feature_stats,
    load_ml_source_tables,
)
from src.ml.models import (
    audit_group_generalization,
    build_model_pipeline,
    create_data_splits,
    cross_validate_pipeline,
    default_model_params,
    evaluate_binary_predictions,
    fit_calibrated_model,
    save_evaluation_plots,
)

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"
BASELINE_JSON = MODELS_DIR / "baseline_comparison.json"


def _select_default_family() -> str:
    if BASELINE_JSON.exists():
        try:
            data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
            best_gbdt = str(data.get("best_gbdt_family", "lgbm"))
            if best_gbdt in ("lgbm", "xgb"):
                return best_gbdt
        except Exception:
            pass
    return "lgbm"


def _build_sweep_config(family: str, sweep_name: str) -> dict[str, Any]:
    if family == "lgbm":
        parameters = {
            "n_estimators": {"values": [200, 300, 400, 500]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.09},
            "num_leaves": {"values": [15, 23, 31, 47]},
            "max_depth": {"values": [4, 5, 6, 8]},
            "min_child_samples": {"values": [15, 25, 40, 60]},
            "subsample": {"values": [0.7, 0.8, 0.9]},
            "colsample_bytree": {"values": [0.65, 0.8, 0.95]},
            "reg_alpha": {"distribution": "uniform", "min": 0.0, "max": 3.0},
            "reg_lambda": {"distribution": "uniform", "min": 0.5, "max": 6.0},
        }
    elif family == "xgb":
        parameters = {
            "n_estimators": {"values": [200, 300, 400, 500]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.09},
            "max_depth": {"values": [3, 4, 5, 6]},
            "min_child_weight": {"values": [2, 5, 10, 15]},
            "subsample": {"values": [0.7, 0.8, 0.9]},
            "colsample_bytree": {"values": [0.65, 0.8, 0.95]},
            "reg_alpha": {"distribution": "uniform", "min": 0.0, "max": 3.0},
            "reg_lambda": {"distribution": "uniform", "min": 0.5, "max": 6.0},
        }
    else:
        raise ValueError(f"Sweep supports 'lgbm' or 'xgb', got '{family}'.")

    return {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/pr_auc", "goal": "maximize"},
        "parameters": parameters,
    }


def _normalize_trial_params(family: str, raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in ("n_estimators", "num_leaves", "max_depth", "min_child_samples", "min_child_weight"):
        if k in out:
            out[k] = int(out[k])
    for k in ("learning_rate", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"):
        if k in out:
            out[k] = round(float(out[k]), 5)
    if family == "lgbm" and out.get("subsample", 1.0) < 1.0:
        out["subsample_freq"] = 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-family",
        choices=["lgbm", "xgb"],
        default=None,
        help="GBDT family to tune (defaults to best GBDT in baseline_comparison.json).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of named Bayesian sweep trials to execute.",
    )
    parser.add_argument(
        "--sweep-name",
        default=None,
        help="Explicit descriptive W&B sweep name.",
    )
    parser.add_argument(
        "--dataset-artifact",
        default="paris-2024-clean-dataset:v3-step1-final",
        help="W&B dataset artifact ref for lineage.",
    )
    parser.add_argument(
        "--from-run-id",
        default=None,
        help="Reuse params from an already-completed W&B sweep trial run ID (skip re-running sweep).",
    )
    parser.add_argument(
        "--sweep-id",
        default=None,
        help="W&B sweep ID associated with --from-run-id.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Run locally without W&B sweep or artifact logging (offline smoke test).",
    )
    args = parser.parse_args()

    family = args.model_family or _select_default_family()
    sweep_name = args.sweep_name or f"sweep-{family}-athlete-medal-v1"
    print(f"Selected GBDT family: {family} | Sweep name: {sweep_name} | Trials: {args.count}")

    tables = load_ml_source_tables()
    athletes_df = tables["athletes"]
    X, y, groups, refs = build_modeling_dataset(tables)
    splits = create_data_splits(X, y, groups, test_size=0.16, cal_size=0.16, random_state=42)
    X_train, y_train, groups_train = splits["X_train"], splits["y_train"], splits["groups_train"]
    X_cal, y_cal = splits["X_cal"], splits["y_cal"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    split_sizes = {
        "total": int(len(y)),
        "train": int(len(y_train)),
        "cal": int(len(y_cal)),
        "test_sealed": int(len(y_test)),
    }

    best_trial: dict[str, Any] = {
        "trial_name": f"default-{family}",
        "params": default_model_params(family),
        "cv_pr_auc": -1.0,
        "cv_summary": {},
    }
    sweep_id: str | None = args.sweep_id

    if not args.no_wandb and args.from_run_id:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        api = wandb.Api()
        full_run_path = (
            f"{WANDB_ENTITY.strip()}/{WANDB_PROJECT}/{args.from_run_id}"
            if WANDB_ENTITY.strip()
            else f"{WANDB_PROJECT}/{args.from_run_id}"
        )
        src_run = api.run(full_run_path)
        params_raw = src_run.config.get("normalized_params") or src_run.config
        best_trial["trial_name"] = str(src_run.name)
        best_trial["params"] = _normalize_trial_params(family, dict(params_raw))
        best_trial["cv_pr_auc"] = float(src_run.summary.get("cv/pr_auc", -1.0))
        best_trial["cv_summary"] = {
            k.replace("cv/", ""): float(v)
            for k, v in src_run.summary.items()
            if k.startswith("cv/") and isinstance(v, (int, float))
        }
        print(
            f"Loaded completed sweep trial '{best_trial['trial_name']}' ({args.from_run_id}) "
            f"from sweep '{sweep_id}' | CV PR-AUC={best_trial['cv_pr_auc']:.4f}"
        )
    elif not args.no_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            create_named_sweep,
            init_named_run,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        sweep_cfg = _build_sweep_config(family, sweep_name)
        sweep_id = create_named_sweep(sweep_cfg)
        print(f"Created W&B sweep '{sweep_name}' (id={sweep_id})")

        trial_state = {"idx": 0}

        def _sweep_trial() -> None:
            trial_state["idx"] += 1
            trial_name = f"sweep-{family}-trial-{trial_state['idx']:02d}"
            run = wandb.init(
                name=trial_name,
                job_type="hpo-sweep",
                group=sweep_name,
                tags=["step3", "sweep", family, "paris-2024"],
                notes=f"Bayesian HPO trial {trial_state['idx']:02d} optimizing 5-fold CV PR-AUC on 68% Train.",
            )
            try:
                use_named_dataset_artifact(run, args.dataset_artifact)
                params = _normalize_trial_params(family, dict(run.config))
                run.config.update({"model_family": family, "normalized_params": params}, allow_val_change=True)
                pipe = build_model_pipeline(family, params=params, random_state=42)
                t0 = time.perf_counter()
                cv_res = cross_validate_pipeline(pipe, X_train, y_train, n_splits=5, random_state=42)
                elapsed = time.perf_counter() - t0
                s = cv_res["summary"]
                run.log(
                    {
                        "cv/pr_auc": s["pr_auc_mean"],
                        "cv/pr_auc_std": s["pr_auc_std"],
                        "cv/roc_auc": s["roc_auc_mean"],
                        "cv/brier_score": s["brier_score_mean"],
                        "cv/log_loss": s["log_loss_mean"],
                        "cv/ece": s["ece_mean"],
                        "cv/f1_opt": s["f1_opt_mean"],
                        "cv/lift_at_10pct": s["lift_at_10pct_mean"],
                        "runtime/cv_seconds": round(elapsed, 2),
                    }
                )
                print(
                    f"  {trial_name}: PR-AUC={s['pr_auc_mean']:.4f} | ROC-AUC={s['roc_auc_mean']:.4f} "
                    f"| Brier={s['brier_score_mean']:.4f} | ECE={s['ece_mean']:.4f} ({elapsed:.1f}s)"
                )
                if s["pr_auc_mean"] > best_trial["cv_pr_auc"]:
                    best_trial["trial_name"] = trial_name
                    best_trial["params"] = params
                    best_trial["cv_pr_auc"] = float(s["pr_auc_mean"])
                    best_trial["cv_summary"] = s
            finally:
                run.finish()

        wandb.agent(
            sweep_id,
            function=_sweep_trial,
            entity=WANDB_ENTITY.strip() or None,
            project=WANDB_PROJECT,
            count=args.count,
        )
    else:
        print("Running offline default-params promotion (--no-wandb)...")
        pipe = build_model_pipeline(family, params=best_trial["params"], random_state=42)
        cv_res = cross_validate_pipeline(pipe, X_train, y_train, n_splits=5, random_state=42)
        best_trial["cv_pr_auc"] = float(cv_res["summary"]["pr_auc_mean"])
        best_trial["cv_summary"] = cv_res["summary"]

    # Also compare default baseline CV PR-AUC vs best sweep trial to avoid keeping a worse trial
    baseline_row = None
    if BASELINE_JSON.exists():
        bdata = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        baseline_row = next((r for r in bdata.get("results", []) if r["model_family"] == family), None)
        if baseline_row and float(baseline_row["cv_pr_auc_mean"]) > best_trial["cv_pr_auc"]:
            print(
                f"Default baseline ({baseline_row['cv_pr_auc_mean']:.4f}) outperformed sweep "
                f"({best_trial['cv_pr_auc']:.4f}); promoting baseline params."
            )
            best_trial["trial_name"] = f"baseline-{family}-cv5"
            best_trial["params"] = baseline_row["params"]
            best_trial["cv_pr_auc"] = float(baseline_row["cv_pr_auc_mean"])

    print(
        f"\nPromoting winning config from '{best_trial['trial_name']}' "
        f"(CV PR-AUC={best_trial['cv_pr_auc']:.4f})..."
    )

    # 1. StratifiedGroupKFold team-cohort generalization audit on Train
    audit_pipe = build_model_pipeline(family, params=best_trial["params"], random_state=42)
    group_audit = audit_group_generalization(audit_pipe, X_train, y_train, groups_train, n_splits=5)
    print(
        f"Group-Stratified audit (unseen NOC×Sport×Gender): "
        f"PR-AUC={group_audit['pr_auc_mean']:.4f}±{group_audit['pr_auc_std']:.4f} | "
        f"ROC-AUC={group_audit['roc_auc_mean']:.4f}±{group_audit['roc_auc_std']:.4f} | "
        f"ECE={group_audit['ece']:.4f}"
    )

    # 2. Fit base pipeline on Train + Calibrate & select threshold on Cal
    base_pipe = build_model_pipeline(family, params=best_trial["params"], random_state=42)
    base_pipe, calibrated_model, cal_summary = fit_calibrated_model(
        base_pipe, X_train, y_train, X_cal, y_cal, random_state=42
    )
    thr = cal_summary["decision_threshold"]
    print(
        f"Calibration selected: {cal_summary['calibration_method']} | "
        f"Brier comparison: {cal_summary['cal_brier_comparison']} | "
        f"Operating threshold={thr:.4f}"
    )

    # 3. Single-pass SEALED Test evaluation
    p_test_raw = base_pipe.predict_proba(X_test)[:, 1]
    p_test_cal = calibrated_model.predict_proba(X_test)[:, 1]
    test_raw_metrics = evaluate_binary_predictions(y_test, p_test_raw, threshold=thr)
    test_cal_metrics = evaluate_binary_predictions(y_test, p_test_cal, threshold=thr)
    print(
        f"SEALED TEST (Calibrated): PR-AUC={test_cal_metrics['pr_auc']:.4f} | "
        f"ROC-AUC={test_cal_metrics['roc_auc']:.4f} | "
        f"Brier={test_cal_metrics['brier_score']:.4f} (raw {test_raw_metrics['brier_score']:.4f}) | "
        f"ECE={test_cal_metrics['ece']:.4f} (raw {test_raw_metrics['ece']:.4f}) | "
        f"F1={test_cal_metrics['f1']:.4f} | Lift@10%={test_cal_metrics['lift_at_10pct']:.2f}x"
    )

    # 4. SHAP 0.52 global audit on held-out Sealed Test (with additivity assertion!)
    shap_bundle = compute_global_shap(
        base_pipe,
        X_train,
        X_test,
        background_size=200,
        max_eval=300,
        random_state=42,
    )
    shap_audit = shap_bundle["audit_metadata"]
    imp_df = shap_bundle["importance_df"]
    print(
        f"SHAP 0.52 audit ({shap_audit['output_space']}): "
        f"eval_rows={shap_audit['eval_rows']} | bg={shap_audit['background_size']} | "
        f"max_additivity_error={shap_audit['max_additivity_error']:.3e}"
    )
    print("Top 5 SHAP drivers:", [(r.label, round(float(r.mean_abs_shap), 5)) for r in imp_df.head(5).itertuples(index=False)])

    # 5. Export diagnostic plots + model bundle + JSON summaries
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_plots = save_evaluation_plots(
        y_test,
        p_test_raw,
        p_test_cal,
        threshold=thr,
        output_dir=REPORTS_DIR,
        model_label=f"Calibrated {family.upper()}",
    )
    shap_plots = save_global_shap_plots(
        shap_bundle["explanation"],
        output_dir=REPORTS_DIR,
        output_space=shap_audit["output_space"],
        max_display=15,
    )

    train_feature_stats = compute_training_feature_stats(X_train)
    artifact_name = f"athlete-medal-{family}"
    promotion_run_name = f"promote-{family}-calibrated-v1"

    metadata: dict[str, Any] = {
        "model_family": family,
        "artifact_name": artifact_name,
        "registry_collection": "athlete-medal-predictor",
        "promotion_run_name": promotion_run_name,
        "sweep_name": sweep_name if not args.no_wandb else "offline",
        "sweep_id": sweep_id,
        "winning_trial": best_trial["trial_name"],
        "hyperparameters": best_trial["params"],
        "dataset_artifact": args.dataset_artifact,
        "split_sizes": split_sizes,
        "calibration_method": cal_summary["calibration_method"],
        "decision_threshold": thr,
        "cv_best_pr_auc": round(best_trial["cv_pr_auc"], 5),
        "cv_summary": {k: round(float(v), 5) for k, v in best_trial["cv_summary"].items()},
        "group_stratified_audit": {k: round(float(v), 5) for k, v in group_audit.items()},
        "cal_brier_comparison": cal_summary["cal_brier_comparison"],
        "test_metrics_raw": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in test_raw_metrics.items()},
        "test_metrics_calibrated": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in test_cal_metrics.items()},
        "shap_audit": shap_audit,
        "raw_features": RAW_FEATURE_COLUMNS,
        "excluded_leakage_columns": list(EXCLUDED_LEAKAGE_COLUMNS),
    }

    bundle_path = MODELS_DIR / "athlete_medal_model.joblib"
    joblib.dump(
        {
            "base_pipeline": base_pipe,
            "calibrated_model": calibrated_model,
            "decision_threshold": thr,
            "calibration_method": cal_summary["calibration_method"],
            "reference_tables": refs,
            "train_feature_stats": train_feature_stats,
            "shap_background_df": shap_bundle["background_df"],
            "shap_output_space": shap_audit["output_space"],
            "metadata": metadata,
        },
        bundle_path,
        compress=3,
    )
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved production model bundle: {bundle_path} ({bundle_mb:.2f} MB)")

    shap_summary_path = MODELS_DIR / "shap_global_summary.json"
    shap_summary_payload = {
        "audit_metadata": shap_audit,
        "top_features": [
            {
                "feature": str(r.feature),
                "label": str(r.label),
                "mean_abs_shap": round(float(r.mean_abs_shap), 6),
                "mean_signed_shap": round(float(r.mean_signed_shap), 6),
            }
            for r in imp_df.head(25).itertuples(index=False)
        ],
    }
    shap_summary_path.write_text(json.dumps(shap_summary_payload, indent=2), encoding="utf-8")

    # 6. Log promotion run, structured tables, plots, and register model in W&B Model Registry
    if not args.no_wandb:
        run = init_named_run(
            name=promotion_run_name,
            job_type="model-promotion",
            group="step3-model-promotion",
            tags=["step3", "promotion", "calibrated", "shap", family, "paris-2024"],
            config=metadata,
            notes=(
                f"Final calibrated {family} model evaluated ONCE on sealed 16% Test split, "
                f"audited with StratifiedGroupKFold and SHAP 0.52, and registered for Step 4."
            ),
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            log_payload: dict[str, Any] = {
                "cv/best_pr_auc": best_trial["cv_pr_auc"],
                "group_audit/pr_auc": group_audit["pr_auc_mean"],
                "group_audit/roc_auc": group_audit["roc_auc_mean"],
                "group_audit/ece": group_audit["ece"],
                "cal/brier_uncalibrated": cal_summary["cal_brier_comparison"]["uncalibrated"],
                "cal/brier_sigmoid": cal_summary["cal_brier_comparison"]["sigmoid_cv"],
                "cal/brier_isotonic": cal_summary["cal_brier_comparison"]["isotonic_cv"],
                "test_raw/pr_auc": test_raw_metrics["pr_auc"],
                "test_raw/roc_auc": test_raw_metrics["roc_auc"],
                "test_raw/brier_score": test_raw_metrics["brier_score"],
                "test_raw/ece": test_raw_metrics["ece"],
                "test/pr_auc": test_cal_metrics["pr_auc"],
                "test/roc_auc": test_cal_metrics["roc_auc"],
                "test/brier_score": test_cal_metrics["brier_score"],
                "test/log_loss": test_cal_metrics["log_loss"],
                "test/ece": test_cal_metrics["ece"],
                "test/f1": test_cal_metrics["f1"],
                "test/precision": test_cal_metrics["precision"],
                "test/recall": test_cal_metrics["recall"],
                "test/accuracy": test_cal_metrics["accuracy"],
                "test/lift_at_10pct": test_cal_metrics["lift_at_10pct"],
                "test/precision_at_10pct": test_cal_metrics["precision_at_10pct"],
                "test/decision_threshold": thr,
                "shap/max_additivity_error": shap_audit["max_additivity_error"],
                "model/bundle_size_mb": round(bundle_mb, 3),
            }

            # Structured tables
            cm_table = wandb.Table(columns=["actual", "predicted_non_medal", "predicted_medallist"])
            cm_table.add_data("Non-Medallist", test_cal_metrics["tn"], test_cal_metrics["fp"])
            cm_table.add_data("Medallist", test_cal_metrics["fn"], test_cal_metrics["tp"])
            log_payload["eval/confusion_matrix"] = cm_table

            shap_table = wandb.Table(columns=["rank", "feature", "label", "mean_abs_shap", "mean_signed_shap"])
            for idx, r in enumerate(imp_df.head(25).itertuples(index=False), start=1):
                shap_table.add_data(
                    idx,
                    str(r.feature),
                    str(r.label),
                    round(float(r.mean_abs_shap), 6),
                    round(float(r.mean_signed_shap), 6),
                )
            log_payload["eval/shap_feature_importance"] = shap_table

            sample_df = X_test.head(50).copy()
            sample_indices = splits["test_idx"][:50]
            pred_table = wandb.Table(
                columns=[
                    "athlete_name",
                    "country_code",
                    "primary_discipline",
                    "actual_medallist",
                    "pred_prob_calibrated",
                    "pred_label",
                ]
            )
            for i in range(len(sample_df)):
                arow = athletes_df.iloc[int(sample_indices[i])]
                p_val = float(p_test_cal[i])
                pred_table.add_data(
                    str(arow.get("name", "")),
                    str(sample_df.iloc[i]["country_code"]),
                    str(sample_df.iloc[i]["primary_discipline"]),
                    int(y_test.iloc[i]),
                    round(p_val, 4),
                    int(p_val >= thr),
                )
            log_payload["eval/test_predictions_sample"] = pred_table

            bvp_table = wandb.Table(
                columns=["stage", "pr_auc", "roc_auc", "brier_score", "ece", "note"]
            )
            if baseline_row:
                bvp_table.add_data(
                    f"baseline-{family}-cv5",
                    baseline_row["cv_pr_auc_mean"],
                    baseline_row["cv_roc_auc_mean"],
                    baseline_row["cv_brier_mean"],
                    baseline_row["cv_ece_mean"],
                    "5-fold Stratified CV (Train)",
                )
            bvp_table.add_data(
                f"group-audit-{family}",
                round(group_audit["pr_auc_mean"], 5),
                round(group_audit["roc_auc_mean"], 5),
                round(group_audit["brier_score"], 5),
                round(group_audit["ece"], 5),
                "Unseen NOC×Sport×Gender cohorts (Train)",
            )
            bvp_table.add_data(
                f"sealed-test-raw-{family}",
                round(test_raw_metrics["pr_auc"], 5),
                round(test_raw_metrics["roc_auc"], 5),
                round(test_raw_metrics["brier_score"], 5),
                round(test_raw_metrics["ece"], 5),
                "Sealed 16% Test (uncalibrated)",
            )
            bvp_table.add_data(
                f"sealed-test-cal-{family}",
                round(test_cal_metrics["pr_auc"], 5),
                round(test_cal_metrics["roc_auc"], 5),
                round(test_cal_metrics["brier_score"], 5),
                round(test_cal_metrics["ece"], 5),
                f"Sealed 16% Test ({cal_summary['calibration_method']} calibrated)",
            )
            log_payload["eval/baseline_vs_promoted"] = bvp_table

            # Diagnostic & SHAP plots
            log_payload["eval/pr_roc_curves"] = wandb.Image(str(eval_plots["pr_roc_curves"]))
            log_payload["eval/calibration_curve"] = wandb.Image(str(eval_plots["calibration_curve"]))
            log_payload["eval/confusion_matrix_plot"] = wandb.Image(str(eval_plots["confusion_matrix"]))
            log_payload["eval/shap_bar"] = wandb.Image(str(shap_plots["shap_bar"]))
            log_payload["eval/shap_beeswarm"] = wandb.Image(str(shap_plots["shap_beeswarm"]))
            log_payload["eval/shap_waterfall_top"] = wandb.Image(str(shap_plots["shap_waterfall_top"]))
            run.log(log_payload)

            aliases = ["production", "latest", "v1-step3"]
            artifact, registry_path = register_model_artifact(
                run=run,
                artifact_name=artifact_name,
                model_path=bundle_path,
                metadata={
                    "model_family": family,
                    "calibration_method": cal_summary["calibration_method"],
                    "decision_threshold": thr,
                    "test_pr_auc": round(test_cal_metrics["pr_auc"], 5),
                    "test_roc_auc": round(test_cal_metrics["roc_auc"], 5),
                    "test_brier_score": round(test_cal_metrics["brier_score"], 5),
                    "test_ece": round(test_cal_metrics["ece"], 5),
                    "group_audit_pr_auc": round(group_audit["pr_auc_mean"], 5),
                    "shap_output_space": shap_audit["output_space"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description=(
                    f"Calibrated {family.upper()} athlete medal predictor (Paris 2024 pre-Games features, "
                    f"leak-free pipeline, SHAP background included)."
                ),
                aliases=aliases,
                registry_collection="athlete-medal-predictor",
            )
            metadata["wandb_promotion_run_url"] = str(run.url)
            metadata["wandb_model_artifact"] = f"{artifact.name} (aliases: {', '.join(aliases)})"
            metadata["wandb_registry_path"] = registry_path
            print(f"\nW&B promotion run URL: {run.url}")
            print(f"W&B model artifact: {artifact.name} | Registry: {registry_path or 'skipped'}")
        finally:
            run.finish()

    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved SHAP summary: {shap_summary_path}")


if __name__ == "__main__":
    main()
