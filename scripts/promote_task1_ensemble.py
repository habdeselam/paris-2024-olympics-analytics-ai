"""Task 1c: Calibrated 3-GBDT ensemble promotion, Mondrian conformal, SHAP & W&B Registry."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.explain import compute_global_shap, save_global_shap_plots
from src.ml.features import (
    EXCLUDED_LEAKAGE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_modeling_dataset,
    compute_training_feature_stats,
    load_ml_source_tables,
)
from src.ml.models import (
    WeightedEnsembleClassifier,
    audit_group_generalization,
    build_model_pipeline,
    create_data_splits,
    cross_validate_pipeline,
    default_model_params,
    evaluate_binary_predictions,
    fit_calibrated_model,
    optimize_ensemble_weights,
    predict_conformal_set,
    save_evaluation_plots,
)
from src.ml.predict import LEGEND_PRESETS, MedalPredictor
from src.ui.chart_theme import apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"
BASELINE_JSON = MODELS_DIR / "baseline_comparison.json"


def _load_best_params(family: str) -> tuple[dict[str, Any], dict[str, Any]]:
    path = MODELS_DIR / f"best_params_{family}_v2.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data.get("params", default_model_params(family))), {
            "source": str(data.get("trial_name", path.name)),
            "sweep_id": data.get("sweep_id"),
            "sweep_name": data.get("sweep_name"),
            "cv_pr_auc": data.get("cv_pr_auc"),
        }
    return default_model_params(family), {"source": f"default-{family}", "sweep_id": None}


def _build_interactive_pr_plotly(y_test: np.ndarray, p_cal: np.ndarray, label: str) -> go.Figure:
    prec, rec, _ = precision_recall_curve(y_test, p_cal)
    ap = average_precision_score(y_test, p_cal)
    base_rate = float(np.mean(y_test))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rec,
            y=prec,
            mode="lines",
            name=f"{label} (AP={ap:.3f})",
            line=dict(color="#0F5C6E", width=2.5),
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=base_rate, line_dash="dash", line_color="#94A3B8", annotation_text=f"Base rate ({base_rate:.3f})")
    apply_editorial_layout(
        fig,
        height=380,
        title=dict(text=f"Precision-Recall Curve — {label} (Sealed Test)", font=dict(size=13)),
        xaxis=dict(title="Recall", range=[0, 1]),
        yaxis=dict(title="Precision", range=[0, 1.02]),
        show_top_legend=True,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    print("Loading v2 dataset and 3-way stratified split (68% Train / 16% Cal / 16% Sealed Test)...")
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

    member_families = ["lgbm", "catboost", "xgb"]
    oof_probs: dict[str, np.ndarray] = {}
    member_cv_summaries: dict[str, dict[str, float]] = {}
    member_params: dict[str, dict[str, Any]] = {}
    member_sources: dict[str, dict[str, Any]] = {}

    print("\nRunning 5-fold CV for ensemble candidates (Train only):")
    for fam in member_families:
        params, src_info = _load_best_params(fam)
        member_params[fam] = params
        member_sources[fam] = src_info
        pipe = build_model_pipeline(fam, params=params, random_state=42)
        cv_res = cross_validate_pipeline(pipe, X_train, y_train, n_splits=5, random_state=42)
        oof_probs[fam] = cv_res["oof_prob"]
        member_cv_summaries[fam] = {k: round(float(v), 5) for k, v in cv_res["summary"].items()}
        print(
            f"  {fam:9s} ({src_info['source']}): CV PR-AUC={cv_res['summary']['pr_auc_mean']:.4f} | "
            f"ROC-AUC={cv_res['summary']['roc_auc_mean']:.4f} | Brier={cv_res['summary']['brier_score_mean']:.4f} | "
            f"ECE={cv_res['summary']['ece_mean']:.4f}"
        )

    weights_map = optimize_ensemble_weights(oof_probs, y_train, min_weight=0.05)
    oof_ens = sum(weights_map[f] * oof_probs[f] for f in member_families)
    ens_oof_metrics = evaluate_binary_predictions(y_train, oof_ens, threshold=0.35)
    print(f"\nOptimized OOF simplex weights: {weights_map}")
    print(
        f"Ensemble OOF: PR-AUC={ens_oof_metrics['pr_auc']:.4f} | ROC-AUC={ens_oof_metrics['roc_auc']:.4f} | "
        f"Brier={ens_oof_metrics['brier_score']:.4f} | LogLoss={ens_oof_metrics['log_loss']:.4f}"
    )

    # StratifiedGroupKFold audit for ensemble generalization across unseen NOC×Sport×Gender
    audit_members = [(f, build_model_pipeline(f, params=member_params[f], random_state=42)) for f in member_families]
    audit_weights = [weights_map[f] for f in member_families]
    audit_ens = WeightedEnsembleClassifier(audit_members, audit_weights)
    group_audit = audit_group_generalization(audit_ens, X_train, y_train, groups_train, n_splits=5)
    print(
        f"Group-Stratified Audit (unseen NOC×Sport×Gender): "
        f"PR-AUC={group_audit['pr_auc_mean']:.4f}±{group_audit['pr_auc_std']:.4f} | "
        f"ROC-AUC={group_audit['roc_auc_mean']:.4f}±{group_audit['roc_auc_std']:.4f}"
    )

    # Fit final ensemble members on full 68% Train
    fitted_members: list[tuple[str, Any]] = []
    for fam in member_families:
        pipe = build_model_pipeline(fam, params=member_params[fam], random_state=42)
        pipe.fit(X_train, y_train)
        fitted_members.append((fam, pipe))
    ensemble_model = WeightedEnsembleClassifier(fitted_members, [weights_map[f] for f in member_families])

    # Calibrate + Threshold + Mondrian Conformal on 16% Cal
    ensemble_model, calibrated_model, cal_summary = fit_calibrated_model(
        ensemble_model, X_train, y_train, X_cal, y_cal, random_state=42, already_fitted=True
    )
    thr = cal_summary["decision_threshold"]
    conformal_cfg = cal_summary["conformal"]
    print(
        f"Calibration: {cal_summary['calibration_method']} | thr={thr:.4f} | "
        f"Brier={cal_summary['cal_brier_comparison']} | "
        f"Mondrian Conformal(α=0.10): cal_cov={conformal_cfg['empirical_cal_coverage']:.3f}"
    )

    # Single-pass SEALED TEST evaluation
    p_test_raw = ensemble_model.predict_proba(X_test)[:, 1]
    p_test_cal = calibrated_model.predict_proba(X_test)[:, 1]
    corr_test = float(np.corrcoef(p_test_raw, p_test_cal)[0, 1])
    if not np.isfinite(corr_test) or corr_test < 0.85:
        raise AssertionError(f"Sealed test calibration monotonicity broken: corr={corr_test:.4f}")
    test_raw_metrics = evaluate_binary_predictions(y_test, p_test_raw, threshold=thr)
    test_cal_metrics = evaluate_binary_predictions(y_test, p_test_cal, threshold=thr)
    if test_cal_metrics["roc_auc"] < 0.85:
        raise AssertionError(f"Unexpectedly low calibrated ROC-AUC={test_cal_metrics['roc_auc']:.4f}")

    # Conformal coverage & set distribution on Sealed Test
    test_sets = [predict_conformal_set(float(p), conformal_cfg) for p in p_test_cal]
    test_covered = sum(1 for yi, cs in zip(y_test.to_numpy(dtype=int), test_sets) if int(yi) in cs["set"])
    conformal_counts = {
        "medallist": sum(1 for cs in test_sets if cs["tier"] == "medallist"),
        "uncertain": sum(1 for cs in test_sets if cs["tier"] == "uncertain"),
        "non_medallist": sum(1 for cs in test_sets if cs["tier"] == "non_medallist"),
    }
    conformal_cfg["empirical_test_coverage"] = round(test_covered / max(len(y_test), 1), 5)
    conformal_cfg["test_tier_counts"] = conformal_counts

    # Slice coverage by tier
    print(
        f"\nSEALED TEST (Calibrated Ensemble): PR-AUC={test_cal_metrics['pr_auc']:.4f} | "
        f"ROC-AUC={test_cal_metrics['roc_auc']:.4f} | Brier={test_cal_metrics['brier_score']:.4f} | "
        f"ECE={test_cal_metrics['ece']:.4f} | F1={test_cal_metrics['f1']:.4f} | "
        f"Lift@10%={test_cal_metrics['lift_at_10pct']:.2f}x | "
        f"Conformal Test Cov={conformal_cfg['empirical_test_coverage']:.3f} {conformal_counts}"
    )

    # Exact Weighted TreeSHAP Audit on Sealed Test
    shap_bundle = compute_global_shap(
        ensemble_model,
        X_train,
        X_test,
        background_size=200,
        max_eval=300,
        random_state=42,
    )
    shap_audit = shap_bundle["audit_metadata"]
    imp_df = shap_bundle["importance_df"]
    print(
        f"Exact Ensemble TreeSHAP ({shap_audit['output_space']}): "
        f"max_additivity_error={shap_audit['max_additivity_error']:.3e}"
    )
    print("Top 5 SHAP drivers:", [(r.label, round(float(r.mean_abs_shap), 4)) for r in imp_df.head(5).itertuples(index=False)])

    # Export plots & bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_plots = save_evaluation_plots(
        y_test,
        p_test_raw,
        p_test_cal,
        threshold=thr,
        output_dir=REPORTS_DIR,
        model_label="Calibrated Ensemble v2",
    )
    shap_plots = save_global_shap_plots(
        shap_bundle["explanation"],
        output_dir=REPORTS_DIR,
        output_space=shap_audit["output_space"],
        max_display=15,
    )

    train_feature_stats = compute_training_feature_stats(X_train)
    shap_bg_raw_df = X_train.sample(n=min(200, len(X_train)), random_state=42).reset_index(drop=True)
    test_prob_sample = [round(float(p), 5) for p in p_test_cal[:500]]

    # Build Legend preset check scores
    artifact_name = "athlete-medal-ensemble"
    promotion_run_name = "t1-promote-ensemble-calibrated-v2-fixed"

    metadata: dict[str, Any] = {
        "feature_version": "v2",
        "model_family": "ensemble_v2",
        "members": weights_map,
        "member_cv_summaries": member_cv_summaries,
        "member_hyperparameters": member_params,
        "member_sources": member_sources,
        "artifact_name": artifact_name,
        "registry_collection": "athlete-medal-predictor",
        "promotion_run_name": promotion_run_name,
        "dataset_artifact": args.dataset_artifact,
        "split_sizes": split_sizes,
        "calibration_method": cal_summary["calibration_method"],
        "decision_threshold": thr,
        "conformal": conformal_cfg,
        "oof_ensemble_metrics": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in ens_oof_metrics.items()},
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
            "base_pipeline": ensemble_model,
            "calibrated_model": calibrated_model,
            "decision_threshold": thr,
            "calibration_method": cal_summary["calibration_method"],
            "conformal": conformal_cfg,
            "reference_tables": refs,
            "train_feature_stats": train_feature_stats,
            "shap_background_df": shap_bundle["background_df"],
            "shap_background_raw_df": shap_bg_raw_df,
            "shap_output_space": shap_audit["output_space"],
            "test_probabilities_sample": test_prob_sample,
            "metadata": metadata,
        },
        bundle_path,
        compress=3,
    )
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved Task 1 champion bundle: {bundle_path} ({bundle_mb:.2f} MB)")

    # Score all 6 Legend Presets using production MedalPredictor
    predictor = MedalPredictor.from_local(bundle_path)
    legend_rows: list[dict[str, Any]] = []
    for preset in LEGEND_PRESETS:
        res = predictor.predict_existing_athlete(preset["code"], athletes_df, include_shap=True, top_k=10)
        legend_rows.append(
            {
                "code": preset["code"],
                "name": res["athlete_name"],
                "noc": res["actual_meta"]["country_code"],
                "sport": res["actual_meta"]["primary_discipline"],
                "prob": res["calibrated_probability"],
                "band_lo": res["epistemic_band"][0],
                "band_hi": res["epistemic_band"][1],
                "conformal_label": res["conformal"]["label"],
                "actual_medals": res["actual_meta"]["medal_summary"],
                "latency_ms": res["latency_ms"],
                "additivity_err": res["shap"]["additivity_error"],
            }
        )
    metadata["legend_predictions"] = legend_rows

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

    # Log to W&B
    if not args.no_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            log_plotly_html,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        run = init_named_run(
            name=promotion_run_name,
            job_type="model-promotion",
            group="step3-t1-promotion-v2",
            tags=["step3", "task1", "promotion", "ensemble", "conformal", "shap", "v2", "paris-2024"],
            config=metadata,
            notes=(
                "Task 1 Champion v2: Calibrated LGBM+CatBoost+XGB ensemble with v2 pre-Games features, "
                "Mondrian split conformal sets (alpha=0.10), exact weighted TreeSHAP, and sealed test evaluation."
            ),
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            log_payload: dict[str, Any] = {
                "oof/ensemble_pr_auc": ens_oof_metrics["pr_auc"],
                "oof/ensemble_roc_auc": ens_oof_metrics["roc_auc"],
                "oof/ensemble_brier": ens_oof_metrics["brier_score"],
                "group_audit/pr_auc": group_audit["pr_auc_mean"],
                "group_audit/roc_auc": group_audit["roc_auc_mean"],
                "group_audit/ece": group_audit["ece"],
                "test_raw/pr_auc": test_raw_metrics["pr_auc"],
                "test_raw/brier_score": test_raw_metrics["brier_score"],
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
                "test/decision_threshold": thr,
                "conformal/test_coverage": conformal_cfg["empirical_test_coverage"],
                "conformal/cal_coverage": conformal_cfg["empirical_cal_coverage"],
                "shap/max_additivity_error": shap_audit["max_additivity_error"],
                "model/bundle_size_mb": round(bundle_mb, 3),
            }

            # Leaderboard table
            lb_cols = ["model_family", "stage", "pr_auc", "roc_auc", "brier_score", "ece", "note"]
            lb_table = wandb.Table(columns=lb_cols)
            if BASELINE_JSON.exists():
                bdata = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
                for row in bdata.get("results", []):
                    lb_table.add_data(
                        row["model_family"],
                        "cv5-baseline-v2",
                        row["cv_pr_auc_mean"],
                        row["cv_roc_auc_mean"],
                        row["cv_brier_mean"],
                        row["cv_ece_mean"],
                        "5-fold Stratified CV (Train)",
                    )
            lb_table.add_data(
                "ensemble_v2",
                "oof-train",
                round(ens_oof_metrics["pr_auc"], 5),
                round(ens_oof_metrics["roc_auc"], 5),
                round(ens_oof_metrics["brier_score"], 5),
                round(ens_oof_metrics["ece"], 5),
                f"Weights: {weights_map}",
            )
            lb_table.add_data(
                "ensemble_v2",
                "sealed-test-cal",
                round(test_cal_metrics["pr_auc"], 5),
                round(test_cal_metrics["roc_auc"], 5),
                round(test_cal_metrics["brier_score"], 5),
                round(test_cal_metrics["ece"], 5),
                f"Calibration: {cal_summary['calibration_method']}",
            )
            log_payload["eval/t1_model_leaderboard"] = lb_table

            # Group vs Stratified audit
            ga_table = wandb.Table(columns=["split_scheme", "pr_auc", "roc_auc", "brier_score", "ece"])
            ga_table.add_data("Stratified 5-Fold OOF (Train)", round(ens_oof_metrics["pr_auc"], 5), round(ens_oof_metrics["roc_auc"], 5), round(ens_oof_metrics["brier_score"], 5), round(ens_oof_metrics["ece"], 5))
            ga_table.add_data("StratifiedGroupKFold (Unseen Cohorts)", round(group_audit["pr_auc_mean"], 5), round(group_audit["roc_auc_mean"], 5), round(group_audit["brier_score"], 5), round(group_audit["ece"], 5))
            ga_table.add_data("Sealed 16% Test (Calibrated)", round(test_cal_metrics["pr_auc"], 5), round(test_cal_metrics["roc_auc"], 5), round(test_cal_metrics["brier_score"], 5), round(test_cal_metrics["ece"], 5))
            log_payload["eval/t1_group_vs_stratified_audit"] = ga_table

            # Conformal table
            cf_table = wandb.Table(columns=["tier", "count", "share_pct", "alpha", "target_cov", "empirical_test_cov"])
            tot_t = max(len(y_test), 1)
            for tier_name, cnt in conformal_counts.items():
                cf_table.add_data(tier_name, cnt, round(cnt / tot_t * 100.0, 2), conformal_cfg["alpha"], conformal_cfg["target_coverage"], conformal_cfg["empirical_test_coverage"])
            log_payload["eval/t1_conformal_coverage_by_tier"] = cf_table

            # Confusion matrix
            cm_table = wandb.Table(columns=["actual", "predicted_non_medal", "predicted_medallist"])
            cm_table.add_data("Non-Medallist", test_cal_metrics["tn"], test_cal_metrics["fp"])
            cm_table.add_data("Medallist", test_cal_metrics["fn"], test_cal_metrics["tp"])
            log_payload["eval/t1_confusion_matrix"] = cm_table

            # SHAP importance
            shap_table = wandb.Table(columns=["rank", "feature", "label", "mean_abs_shap", "mean_signed_shap"])
            for idx, r in enumerate(imp_df.head(25).itertuples(index=False), start=1):
                shap_table.add_data(idx, str(r.feature), str(r.label), round(float(r.mean_abs_shap), 6), round(float(r.mean_signed_shap), 6))
            log_payload["eval/t1_shap_feature_importance"] = shap_table

            # Legends table
            leg_table = wandb.Table(columns=["name", "noc", "sport", "pred_prob", "band_lo", "band_hi", "conformal", "actual_medals", "latency_ms"])
            for lr in legend_rows:
                leg_table.add_data(lr["name"], lr["noc"], lr["sport"], lr["prob"], lr["band_lo"], lr["band_hi"], lr["conformal_label"], lr["actual_medals"], lr["latency_ms"])
            log_payload["eval/t1_legend_predictions"] = leg_table

            # Images
            log_payload["eval/t1_pr_roc_curves"] = wandb.Image(str(eval_plots["pr_roc_curves"]))
            log_payload["eval/t1_calibration_reliability"] = wandb.Image(str(eval_plots["calibration_curve"]))
            log_payload["eval/t1_confusion_matrix_plot"] = wandb.Image(str(eval_plots["confusion_matrix"]))
            log_payload["eval/t1_shap_bar"] = wandb.Image(str(shap_plots["shap_bar"]))
            log_payload["eval/t1_shap_beeswarm"] = wandb.Image(str(shap_plots["shap_beeswarm"]))
            log_payload["eval/t1_shap_waterfall_top"] = wandb.Image(str(shap_plots["shap_waterfall_top"]))
            run.log(log_payload)

            pr_fig = _build_interactive_pr_plotly(y_test.to_numpy(dtype=int), p_test_cal, "Calibrated Ensemble v2")
            log_plotly_html(run, "eval/t1_interactive_pr_curve", pr_fig)

            aliases = ["production", "latest", "v2-final"]
            artifact, registry_path = register_model_artifact(
                run=run,
                artifact_name=artifact_name,
                model_path=bundle_path,
                metadata={
                    "feature_version": "v2",
                    "model_family": "ensemble_v2",
                    "members": weights_map,
                    "calibration_method": cal_summary["calibration_method"],
                    "decision_threshold": thr,
                    "test_pr_auc": round(test_cal_metrics["pr_auc"], 5),
                    "test_roc_auc": round(test_cal_metrics["roc_auc"], 5),
                    "test_brier_score": round(test_cal_metrics["brier_score"], 5),
                    "test_ece": round(test_cal_metrics["ece"], 5),
                    "conformal_test_cov": conformal_cfg["empirical_test_coverage"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description=(
                    "Task 1 Champion v2: Calibrated LGBM+CatBoost+XGB ensemble with v2 pre-Games features, "
                    "Mondrian split conformal prediction sets, and exact weighted TreeSHAP."
                ),
                aliases=aliases,
                registry_collection="athlete-medal-predictor",
            )
            metadata["wandb_promotion_run_url"] = str(run.url)
            metadata["wandb_model_artifact"] = f"{artifact.name} (aliases: {', '.join(aliases)})"
            metadata["wandb_registry_path"] = registry_path
            print(f"\nW&B promotion URL: {run.url}")
            print(f"W&B artifact: {artifact.name} | Registry: {registry_path or 'skipped'}")
        finally:
            run.finish()

    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {metadata_path}")


if __name__ == "__main__":
    main()
