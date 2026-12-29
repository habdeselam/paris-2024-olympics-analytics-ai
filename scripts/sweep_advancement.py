"""Task 4 W&B Bayesian HPO sweep for Road-to-Final Predictor (catboost or lgbm)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import WANDB_ENTITY, WANDB_PROJECT
from src.ml.advancement import (
    build_advancement_dataset,
    default_adv_params,
    evaluate_adv_cv,
)

MODELS_DIR = ROOT_DIR / "models"


def build_sweep_config(family: str, sweep_name: str) -> dict[str, Any]:
    if family == "catboost":
        parameters: dict[str, Any] = {
            "iterations": {"values": [240, 320, 440, 560]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.02, "max": 0.08},
            "depth": {"values": [4, 5, 6, 7]},
            "l2_leaf_reg": {"distribution": "uniform", "min": 1.5, "max": 10.0},
            "random_strength": {"distribution": "uniform", "min": 0.5, "max": 2.5},
        }
    elif family == "lgbm":
        parameters = {
            "n_estimators": {"values": [160, 220, 320, 420]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.02, "max": 0.08},
            "num_leaves": {"values": [15, 23, 31, 47]},
            "max_depth": {"values": [3, 4, 5, 7]},
            "min_child_samples": {"values": [12, 20, 35, 50]},
            "subsample": {"values": [0.75, 0.85, 0.95]},
            "colsample_bytree": {"values": [0.65, 0.8, 0.95]},
            "reg_lambda": {"distribution": "uniform", "min": 0.5, "max": 6.0},
        }
    else:
        raise ValueError(f"Task 4 sweep supports 'catboost' or 'lgbm', got '{family}'.")

    return {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/pr_auc", "goal": "maximize"},
        "parameters": parameters,
    }


def normalize_params(family: str, raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in ("iterations", "depth", "n_estimators", "num_leaves", "max_depth", "min_child_samples"):
        if k in out:
            out[k] = int(out[k])
    for k in ("learning_rate", "l2_leaf_reg", "random_strength", "subsample", "colsample_bytree", "reg_lambda"):
        if k in out:
            out[k] = round(float(out[k]), 5)
    if family == "lgbm" and out.get("subsample", 1.0) < 1.0:
        out["subsample_freq"] = 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-family", choices=["catboost", "lgbm"], required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--sweep-name", default=None)
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    family = args.model_family
    sweep_name = args.sweep_name or f"sweep-t4-{family}-road-to-final-v1"
    print(f"Task 4 Sweep | family={family} | name={sweep_name} | trials={args.count}")

    X, y, event_groups, _, _ = build_advancement_dataset()
    y_arr = y.to_numpy(dtype=int)
    outer = StratifiedGroupKFold(n_splits=5)
    tv_idx, _ = next(outer.split(X, y_arr, event_groups))
    X_tv = X.iloc[tv_idx].reset_index(drop=True)
    y_tv = y_arr[tv_idx]
    g_tv = event_groups.iloc[tv_idx].reset_index(drop=True)

    # Evaluate baseline defaults for fair improvement check
    _, base_metrics = evaluate_adv_cv(family, default_adv_params(family), X_tv, y_tv, g_tv)
    print(f"  Baseline {family}: PR-AUC={base_metrics['pr_auc']:.4f} | ROC-AUC={base_metrics['roc_auc']:.4f}")

    import wandb

    from src.mlops.wandb_registry import create_named_sweep, use_named_dataset_artifact

    sweep_id = create_named_sweep(build_sweep_config(family, sweep_name))
    print(f"Created W&B sweep '{sweep_name}' (id={sweep_id})")

    best_trial: dict[str, Any] = {
        "model_family": family,
        "sweep_name": sweep_name,
        "sweep_id": sweep_id,
        "trial_name": f"default-{family}",
        "baseline_cv_pr_auc": float(base_metrics["pr_auc"]),
        "params": default_adv_params(family),
        "cv_pr_auc": float(base_metrics["pr_auc"]),
        "cv_metrics": base_metrics,
        "trial_url": None,
    }
    state = {"idx": 0}

    def _run_trial() -> None:
        state["idx"] += 1
        tname = f"sweep-t4-{family}-trial-{state['idx']:02d}"
        run = wandb.init(
            name=tname,
            job_type="hpo-sweep",
            group=sweep_name,
            tags=["step4", "task4", "sweep", family, "paris-2024"],
            notes=f"Bayesian HPO trial {state['idx']:02d} optimizing event-grouped 5-fold CV PR-AUC for Road-to-Final.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            params = normalize_params(family, dict(run.config))
            run.config.update({"model_family": family, "normalized_params": params}, allow_val_change=True)
            t0 = time.perf_counter()
            _, m = evaluate_adv_cv(family, params, X_tv, y_tv, g_tv)
            elapsed = time.perf_counter() - t0
            run.log(
                {
                    "cv/pr_auc": float(m["pr_auc"]),
                    "cv/roc_auc": float(m["roc_auc"]),
                    "cv/brier_score": float(m["brier_score"]),
                    "cv/log_loss": float(m["log_loss"]),
                    "cv/ece": float(m["ece"]),
                    "cv/f1": float(m["f1"]),
                    "runtime/cv_seconds": round(elapsed, 2),
                }
            )
            print(f"  {tname}: PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | Brier={m['brier_score']:.4f} ({elapsed:.1f}s)")
            if float(m["pr_auc"]) > best_trial["cv_pr_auc"]:
                best_trial["trial_name"] = tname
                best_trial["params"] = params
                best_trial["cv_pr_auc"] = float(m["pr_auc"])
                best_trial["cv_metrics"] = m
                best_trial["trial_url"] = str(run.url)
        finally:
            run.finish()

    wandb.agent(
        sweep_id,
        function=_run_trial,
        entity=WANDB_ENTITY.strip() or None,
        project=WANDB_PROJECT,
        count=args.count,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / f"best_params_t4_{family}.json"
    out_path.write_text(json.dumps(best_trial, indent=2), encoding="utf-8")
    print(f"Saved best T4 {family} params -> {out_path} (best={best_trial['trial_name']}, PR-AUC={best_trial['cv_pr_auc']:.4f})")


if __name__ == "__main__":
    main()
