"""Task 5 W&B Bayesian HPO sweep for Match Win Predictor A vs B (rf or catboost)."""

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
from src.ml.matchup import (
    build_matchup_dataset,
    default_match_params,
    evaluate_match_cv,
)

MODELS_DIR = ROOT_DIR / "models"


def build_sweep_config(family: str, sweep_name: str) -> dict[str, Any]:
    if family == "rf":
        parameters: dict[str, Any] = {
            "n_estimators": {"values": [180, 260, 360, 460]},
            "max_depth": {"values": [6, 8, 10, 12]},
            "min_samples_leaf": {"values": [4, 8, 12, 18]},
            "min_samples_split": {"values": [4, 10, 20]},
            "max_features": {"values": ["sqrt", "log2", 0.5]},
        }
    elif family == "catboost":
        parameters = {
            "iterations": {"values": [200, 280, 380, 480]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.015, "max": 0.07},
            "depth": {"values": [3, 4, 5, 6]},
            "l2_leaf_reg": {"distribution": "uniform", "min": 2.0, "max": 12.0},
            "random_strength": {"distribution": "uniform", "min": 0.5, "max": 2.5},
        }
    else:
        raise ValueError(f"Task 5 sweep supports 'rf' or 'catboost', got '{family}'.")

    return {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/roc_auc", "goal": "maximize"},
        "parameters": parameters,
    }


def normalize_params(family: str, raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in ("n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "iterations", "depth"):
        if k in out:
            out[k] = int(out[k])
    for k in ("learning_rate", "l2_leaf_reg", "random_strength"):
        if k in out:
            out[k] = round(float(out[k]), 5)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-family", choices=["rf", "catboost"], required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--sweep-name", default=None)
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    family = args.model_family
    sweep_name = args.sweep_name or f"sweep-t5-{family}-match-win-v1"
    print(f"Task 5 Sweep | family={family} | name={sweep_name} | trials={args.count}")

    X, y, _, _, _ = build_matchup_dataset()
    y_arr = y.to_numpy(dtype=int)
    strat_key = X["discipline_name"].astype(str)
    vc = strat_key.value_counts()
    rare = set(vc[vc < 5].index)
    strat_clean = strat_key.where(~strat_key.isin(rare), "OTHER")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, _ = next(sss.split(X, strat_clean))
    X_tv = X.iloc[tv_idx].reset_index(drop=True)
    y_tv = y_arr[tv_idx]
    strat_tv = strat_clean.iloc[tv_idx].reset_index(drop=True)

    _, base_metrics = evaluate_match_cv(family, default_match_params(family), X_tv, y_tv, strat_tv)
    print(f"  Baseline {family}: ROC-AUC={base_metrics['roc_auc']:.4f} | Acc={base_metrics['accuracy']:.4f}")

    import wandb

    from src.mlops.wandb_registry import create_named_sweep, use_named_dataset_artifact

    sweep_id = create_named_sweep(build_sweep_config(family, sweep_name))
    print(f"Created W&B sweep '{sweep_name}' (id={sweep_id})")

    best_trial: dict[str, Any] = {
        "model_family": family,
        "sweep_name": sweep_name,
        "sweep_id": sweep_id,
        "trial_name": f"default-{family}",
        "baseline_cv_roc_auc": float(base_metrics["roc_auc"]),
        "params": default_match_params(family),
        "cv_roc_auc": float(base_metrics["roc_auc"]),
        "cv_metrics": base_metrics,
        "trial_url": None,
    }
    state = {"idx": 0}

    def _run_trial() -> None:
        state["idx"] += 1
        tname = f"sweep-t5-{family}-trial-{state['idx']:02d}"
        run = wandb.init(
            name=tname,
            job_type="hpo-sweep",
            group=sweep_name,
            tags=["step5", "task5", "sweep", family, "paris-2024"],
            notes=f"Bayesian HPO trial {state['idx']:02d} optimizing symmetric 5-fold CV ROC-AUC for Match Win Predictor.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            params = normalize_params(family, dict(run.config))
            run.config.update({"model_family": family, "normalized_params": params}, allow_val_change=True)
            t0 = time.perf_counter()
            _, m = evaluate_match_cv(family, params, X_tv, y_tv, strat_tv)
            elapsed = time.perf_counter() - t0
            run.log(
                {
                    "cv/roc_auc": float(m["roc_auc"]),
                    "cv/pr_auc": float(m["pr_auc"]),
                    "cv/accuracy": float(m["accuracy"]),
                    "cv/brier_score": float(m["brier_score"]),
                    "cv/log_loss": float(m["log_loss"]),
                    "cv/ece": float(m["ece"]),
                    "runtime/cv_seconds": round(elapsed, 2),
                }
            )
            print(f"  {tname}: ROC-AUC={m['roc_auc']:.4f} | Acc={m['accuracy']:.4f} | Brier={m['brier_score']:.4f} ({elapsed:.1f}s)")
            if float(m["roc_auc"]) > best_trial["cv_roc_auc"]:
                best_trial["trial_name"] = tname
                best_trial["params"] = params
                best_trial["cv_roc_auc"] = float(m["roc_auc"])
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
    out_path = MODELS_DIR / f"best_params_t5_{family}.json"
    out_path.write_text(json.dumps(best_trial, indent=2), encoding="utf-8")
    print(f"Saved best T5 {family} params -> {out_path} (best={best_trial['trial_name']}, ROC-AUC={best_trial['cv_roc_auc']:.4f})")


if __name__ == "__main__":
    main()
