"""Task 6 W&B Bayesian HPO sweep for NLP Bio -> Sport Classifier (logreg_tfidf)."""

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
from src.ml.sport_nlp import (
    build_sport_nlp_dataset,
    default_nlp_params,
    evaluate_nlp_cv,
)

MODELS_DIR = ROOT_DIR / "models"


def build_sweep_config(sweep_name: str) -> dict[str, Any]:
    return {
        "name": sweep_name,
        "method": "bayes",
        "metric": {"name": "cv/top3_accuracy", "goal": "maximize"},
        "parameters": {
            "C": {"distribution": "log_uniform_values", "min": 0.5, "max": 10.0},
            "max_features": {"values": [2000, 3500, 5000, 7000]},
            "ngram_max": {"values": [1, 2]},
            "min_df": {"values": [1, 2, 3]},
            "sublinear_tf": {"values": [True, False]},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--sweep-name", default="sweep-t6-nlp-sport-classifier-v1")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    print(f"Task 6 Sweep | family=logreg_tfidf | name={args.sweep_name} | trials={args.count}")
    X, y, classes = build_sport_nlp_dataset()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, _ = next(sss.split(X, y))
    X_tv, y_tv = X.iloc[tv_idx].reset_index(drop=True), y.iloc[tv_idx].reset_index(drop=True)

    _, base_m = evaluate_nlp_cv("logreg_tfidf", default_nlp_params("logreg_tfidf"), X_tv, y_tv, classes)
    print(f"  Baseline logreg_tfidf: Top-1={base_m['top1_accuracy']:.4f} | Top-3={base_m['top3_accuracy']:.4f} | Top-5={base_m['top5_accuracy']:.4f}")

    import wandb

    from src.mlops.wandb_registry import create_named_sweep, use_named_dataset_artifact

    sweep_id = create_named_sweep(build_sweep_config(args.sweep_name))
    print(f"Created W&B sweep '{args.sweep_name}' (id={sweep_id})")

    best_trial: dict[str, Any] = {
        "model_family": "logreg_tfidf",
        "sweep_name": args.sweep_name,
        "sweep_id": sweep_id,
        "trial_name": "default-logreg_tfidf",
        "baseline_cv_top3": float(base_m["top3_accuracy"]),
        "params": default_nlp_params("logreg_tfidf"),
        "cv_top3_accuracy": float(base_m["top3_accuracy"]),
        "cv_metrics": base_m,
        "trial_url": None,
    }
    state = {"idx": 0}

    def _run_trial() -> None:
        state["idx"] += 1
        tname = f"sweep-t6-nlp-trial-{state['idx']:02d}"
        run = wandb.init(
            name=tname,
            job_type="hpo-sweep",
            group=args.sweep_name,
            tags=["step6", "task6", "nlp", "sweep", "logreg_tfidf", "paris-2024"],
            notes=f"Bayesian HPO trial {state['idx']:02d} optimizing 5-fold CV Top-3 accuracy for Bio->Sport classifier.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            cfg = dict(run.config)
            params = {
                "C": round(float(cfg.get("C", 3.0)), 5),
                "max_features": int(cfg.get("max_features", 3500)),
                "ngram_max": int(cfg.get("ngram_max", 2)),
                "min_df": int(cfg.get("min_df", 2)),
                "sublinear_tf": bool(cfg.get("sublinear_tf", True)),
                "max_iter": 600,
            }
            run.config.update({"normalized_params": params}, allow_val_change=True)
            t0 = time.perf_counter()
            _, m = evaluate_nlp_cv("logreg_tfidf", params, X_tv, y_tv, classes)
            elapsed = time.perf_counter() - t0
            run.log(
                {
                    "cv/top1_accuracy": float(m["top1_accuracy"]),
                    "cv/top3_accuracy": float(m["top3_accuracy"]),
                    "cv/top5_accuracy": float(m["top5_accuracy"]),
                    "cv/macro_f1": float(m["macro_f1"]),
                    "cv/log_loss": float(m["log_loss"]),
                    "runtime/cv_seconds": round(elapsed, 2),
                }
            )
            print(f"  {tname}: Top-1={m['top1_accuracy']:.4f} | Top-3={m['top3_accuracy']:.4f} | Top-5={m['top5_accuracy']:.4f} ({elapsed:.1f}s)")
            if float(m["top3_accuracy"]) > best_trial["cv_top3_accuracy"]:
                best_trial["trial_name"] = tname
                best_trial["params"] = params
                best_trial["cv_top3_accuracy"] = float(m["top3_accuracy"])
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
    out_path = MODELS_DIR / "best_params_t6_logreg.json"
    out_path.write_text(json.dumps(best_trial, indent=2), encoding="utf-8")
    print(f"Saved best T6 params -> {out_path} (best={best_trial['trial_name']}, Top-3={best_trial['cv_top3_accuracy']:.4f})")


if __name__ == "__main__":
    main()
