"""Task 8 (#9) W&B Bayesian HPO sweep for Peak Age Career Trajectory Classifier (catboost)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedShuffleSplit

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import WANDB_ENTITY, WANDB_PROJECT
from src.ml.career_age import (
    build_career_datasets,
    default_career_params,
    evaluate_career_cv,
)

MODELS_DIR = ROOT_DIR / "models"


def build_sweep_config(sweep_name: str) -> dict[str, Any]:
    return {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/pr_auc", "goal": "maximize"},
        "parameters": {
            "iterations": {"values": [220, 300, 420, 520]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.07},
            "depth": {"values": [4, 5, 6, 7]},
            "l2_leaf_reg": {"distribution": "uniform", "min": 2.0, "max": 10.0},
            "random_strength": {"distribution": "uniform", "min": 0.5, "max": 2.5},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--sweep-name", default="sweep-t8-peak-age-career-v1")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    family = "catboost"
    print(f"Task 8 Sweep | family={family} | name={args.sweep_name} | trials={args.count}")
    _, _, X_b, y_b, _, _ = build_career_datasets()
    yb_arr = y_b.to_numpy(dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_i, _ = next(sss.split(X_b, yb_arr))
    Xb_tv, yb_tv = X_b.iloc[tv_i].reset_index(drop=True), yb_arr[tv_i]

    _, base_m = evaluate_career_cv(family, default_career_params(family), Xb_tv, yb_tv)
    print(f"  Baseline {family}: PR-AUC={base_m['pr_auc']:.4f} | ROC-AUC={base_m['roc_auc']:.4f}")

    import wandb

    from src.mlops.wandb_registry import create_named_sweep, use_named_dataset_artifact

    sweep_id = create_named_sweep(build_sweep_config(args.sweep_name))
    print(f"Created W&B sweep '{args.sweep_name}' (id={sweep_id})")

    best_trial: dict[str, Any] = {
        "model_family": family,
        "sweep_name": args.sweep_name,
        "sweep_id": sweep_id,
        "trial_name": f"default-{family}",
        "baseline_cv_pr_auc": float(base_m["pr_auc"]),
        "params": default_career_params(family),
        "cv_pr_auc": float(base_m["pr_auc"]),
        "cv_metrics": base_m,
        "trial_url": None,
    }
    state = {"idx": 0}

    def _run_trial() -> None:
        state["idx"] += 1
        tname = f"sweep-t8-age-trial-{state['idx']:02d}"
        run = wandb.init(
            name=tname,
            job_type="hpo-sweep",
            group=args.sweep_name,
            tags=["step8", "task8", "career-age", "sweep", family, "paris-2024"],
            notes=f"Bayesian HPO trial {state['idx']:02d} optimizing 5-fold CV PR-AUC for Peak Age Career Trajectory.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            cfg = dict(run.config)
            params = {
                "iterations": int(cfg.get("iterations", 300)),
                "learning_rate": round(float(cfg.get("learning_rate", 0.04)), 5),
                "depth": int(cfg.get("depth", 5)),
                "l2_leaf_reg": round(float(cfg.get("l2_leaf_reg", 5.0)), 5),
                "random_strength": round(float(cfg.get("random_strength", 1.0)), 5),
            }
            run.config.update({"normalized_params": params}, allow_val_change=True)
            t0 = time.perf_counter()
            _, m = evaluate_career_cv(family, params, Xb_tv, yb_tv)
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
    out_path = MODELS_DIR / "best_params_t8_catboost.json"
    out_path.write_text(json.dumps(best_trial, indent=2), encoding="utf-8")
    print(f"Saved best T8 params -> {out_path} (best={best_trial['trial_name']}, PR-AUC={best_trial['cv_pr_auc']:.4f})")


if __name__ == "__main__":
    main()
