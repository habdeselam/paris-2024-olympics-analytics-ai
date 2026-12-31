"""Task 1b: Named W&B Bayesian HPO sweep for lgbm, xgb, or catboost (saves best params)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.model_selection import StratifiedKFold

from src.config import WANDB_ENTITY, WANDB_PROJECT
from src.ml.features import build_modeling_dataset, load_ml_source_tables
from src.ml.models import (
    build_model_pipeline,
    create_data_splits,
    cross_validate_pipeline,
    default_model_params,
    fit_with_learning_curves,
)

MODELS_DIR = ROOT_DIR / "models"


def build_sweep_config(family: str, sweep_name: str, early_terminate: bool = True) -> dict[str, Any]:
    if family == "lgbm":
        parameters: dict[str, Any] = {
            "n_estimators": {"values": [250, 350, 450, 600]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.08},
            "num_leaves": {"values": [15, 23, 31, 47]},
            "max_depth": {"values": [4, 5, 6, 8]},
            "min_child_samples": {"values": [15, 25, 40, 55]},
            "subsample": {"values": [0.75, 0.85, 0.95]},
            "colsample_bytree": {"values": [0.65, 0.8, 0.95]},
            "reg_alpha": {"distribution": "uniform", "min": 0.0, "max": 3.0},
            "reg_lambda": {"distribution": "uniform", "min": 0.5, "max": 6.0},
        }
    elif family == "xgb":
        parameters = {
            "n_estimators": {"values": [250, 350, 450, 600]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.08},
            "max_depth": {"values": [3, 4, 5, 6]},
            "min_child_weight": {"values": [2, 5, 10, 15]},
            "subsample": {"values": [0.75, 0.85, 0.95]},
            "colsample_bytree": {"values": [0.65, 0.8, 0.95]},
            "reg_alpha": {"distribution": "uniform", "min": 0.0, "max": 3.0},
            "reg_lambda": {"distribution": "uniform", "min": 0.5, "max": 6.0},
        }
    elif family == "catboost":
        parameters = {
            "iterations": {"values": [350, 500, 650]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.02, "max": 0.08},
            "depth": {"values": [4, 5, 6, 7]},
            "l2_leaf_reg": {"distribution": "uniform", "min": 1.0, "max": 9.0},
            "random_strength": {"distribution": "uniform", "min": 0.5, "max": 2.5},
        }
    else:
        raise ValueError(f"Sweep supports 'lgbm', 'xgb', or 'catboost', got '{family}'.")

    cfg: dict[str, Any] = {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/pr_auc", "goal": "maximize"},
        "parameters": parameters,
    }
    if early_terminate:
        cfg["early_terminate"] = {"type": "hyperband", "min_iter": 2, "eta": 2}
    return cfg


def normalize_trial_params(family: str, raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in ("n_estimators", "iterations", "num_leaves", "max_depth", "depth", "min_child_samples", "min_child_weight"):
        if k in out:
            out[k] = int(out[k])
    for k in ("learning_rate", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "l2_leaf_reg", "random_strength"):
        if k in out:
            out[k] = round(float(out[k]), 5)
    if family == "lgbm" and out.get("subsample", 1.0) < 1.0:
        out["subsample_freq"] = 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-family", choices=["lgbm", "xgb", "catboost"], required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--sweep-name", default=None)
    parser.add_argument("--sweep-id", default=None, help="Join an existing sweep ID (for multi-agent parallel HPO).")
    parser.add_argument("--early-terminate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-path", default=None, help="Optional JSON output path override.")
    parser.add_argument("--force-overwrite", action="store_true", help="Overwrite default best_params JSON even if lower CV PR-AUC.")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    family = args.model_family
    sweep_name = args.sweep_name or f"sweep-t1-{family}-athlete-medal-v2"
    print(
        f"Task 1 Sweep | family={family} | name={sweep_name} | trials={args.count} "
        f"| hyperband={args.early_terminate}"
    )

    tables = load_ml_source_tables()
    X, y, groups, _ = build_modeling_dataset(tables)
    splits = create_data_splits(X, y, groups, test_size=0.16, cal_size=0.16, random_state=42)
    X_train, y_train = splits["X_train"], splits["y_train"]
    skf_lc = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lc_tr_idx, lc_va_idx = next(skf_lc.split(X_train, y_train))

    best_trial: dict[str, Any] = {
        "model_family": family,
        "sweep_name": sweep_name,
        "sweep_id": args.sweep_id,
        "early_terminate": bool(args.early_terminate),
        "trial_name": f"default-{family}",
        "params": default_model_params(family),
        "cv_pr_auc": -1.0,
        "cv_summary": {},
        "trial_url": None,
    }

    if not args.no_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            configure_wandb_metrics,
            create_named_sweep,
            use_named_dataset_artifact,
        )

        if args.sweep_id:
            sweep_id = args.sweep_id.strip()
            print(f"Joining existing W&B sweep id={sweep_id} (parallel agent mode)")
        else:
            sweep_id = create_named_sweep(
                build_sweep_config(family, sweep_name, early_terminate=args.early_terminate)
            )
            print(f"Created W&B sweep '{sweep_name}' (id={sweep_id}, hyperband={args.early_terminate})")
        best_trial["sweep_id"] = sweep_id

        state = {"idx": 0}

        def _sweep_trial() -> None:
            state["idx"] += 1
            trial_name = f"{sweep_name}-trial-{state['idx']:02d}"
            run = wandb.init(
                name=trial_name,
                job_type="hpo-sweep",
                group=sweep_name,
                tags=["step3", "task1", "sweep", "hyperband" if args.early_terminate else "no-hb", family, "paris-2024"],
                notes=f"Bayesian HPO trial {state['idx']:02d} (fold-streaming for Hyperband + Fold-1 learning curves).",
            )
            try:
                configure_wandb_metrics(run)
                use_named_dataset_artifact(run, args.dataset_artifact)
                params = normalize_trial_params(family, dict(run.config))
                run.config.update(
                    {"model_family": family, "normalized_params": params, "early_terminate": bool(args.early_terminate)},
                    allow_val_change=True,
                )
                pipe = build_model_pipeline(family, params=params, random_state=42)

                def _on_fold(fold_idx: int, fm: dict[str, float], running_pr: float) -> None:
                    run.log(
                        {
                            "fold/step": fold_idx,
                            "fold/pr_auc": round(float(fm["pr_auc"]), 5),
                            "fold/log_loss": round(float(fm["log_loss"]), 5),
                            "fold/running_pr_auc": round(float(running_pr), 5),
                            "cv/pr_auc": round(float(running_pr), 5),
                        }
                    )

                t0 = time.perf_counter()
                cv_res = cross_validate_pipeline(
                    pipe, X_train, y_train, n_splits=5, random_state=42, fold_callback=_on_fold
                )
                # Log real Fold-1 boosting train/val convergence curve
                lc_res = fit_with_learning_curves(
                    family,
                    params,
                    X_train.iloc[lc_tr_idx],
                    y_train.iloc[lc_tr_idx],
                    X_train.iloc[lc_va_idx],
                    y_train.iloc[lc_va_idx],
                    random_state=42,
                    run=run,
                    log_every=25,
                )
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
                        "fold1/best_iteration": lc_res["best_iteration"],
                        "fold1/best_val_logloss": lc_res["best_val_logloss"],
                        "runtime/cv_seconds": round(elapsed, 2),
                    }
                )
                print(
                    f"  {trial_name}: PR-AUC={s['pr_auc_mean']:.4f} | ROC-AUC={s['roc_auc_mean']:.4f} "
                    f"| Brier={s['brier_score_mean']:.4f} | ECE={s['ece_mean']:.4f} "
                    f"| BestIter={lc_res['best_iteration']} ({elapsed:.1f}s)"
                )
                if s["pr_auc_mean"] > best_trial["cv_pr_auc"]:
                    best_trial["trial_name"] = trial_name
                    best_trial["params"] = params
                    best_trial["cv_pr_auc"] = round(float(s["pr_auc_mean"]), 5)
                    best_trial["cv_summary"] = {k: round(float(v), 5) for k, v in s.items()}
                    best_trial["fold1_best_iteration"] = lc_res["best_iteration"]
                    best_trial["trial_url"] = str(run.url)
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
        pipe = build_model_pipeline(family, params=best_trial["params"], random_state=42)
        cv_res = cross_validate_pipeline(pipe, X_train, y_train, n_splits=5, random_state=42)
        best_trial["cv_pr_auc"] = round(float(cv_res["summary"]["pr_auc_mean"]), 5)
        best_trial["cv_summary"] = {k: round(float(v), 5) for k, v in cv_res["summary"].items()}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_path) if args.output_path else (MODELS_DIR / f"best_params_{family}_v2.json")
    should_write = True
    if not args.output_path and out_path.exists() and not args.force_overwrite:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if float(existing.get("cv_pr_auc", -1.0)) > float(best_trial["cv_pr_auc"]):
                should_write = False
                print(
                    f"\nKept existing {out_path} (existing CV PR-AUC={existing.get('cv_pr_auc'):.4f} "
                    f"> new {best_trial['cv_pr_auc']:.4f}; pass --force-overwrite to replace)."
                )
        except Exception:
            pass
    if should_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(best_trial, indent=2), encoding="utf-8")
        print(
            f"\nSaved best {family} params -> {out_path} "
            f"(trial={best_trial['trial_name']}, CV PR-AUC={best_trial['cv_pr_auc']:.4f})"
        )


if __name__ == "__main__":
    main()
