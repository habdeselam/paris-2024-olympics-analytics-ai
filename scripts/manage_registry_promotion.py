"""CLI for W&B Model Registry inventory, :rollback seeding, promotion gate, rollback, and pulling :production."""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mlops.wandb_registry import (
    PRODUCTION_MODEL_SPECS,
    evaluate_and_promote_model,
    list_registry_inventory,
    pull_production_models_from_registry,
    rollback_registry_model,
    seed_rollback_aliases,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory", help="List all 8 W&B Model Registry entries and aliases.")

    p_seed = sub.add_parser("seed-rollback", help="Tag newest non-production version as :rollback on multi-version models.")
    p_seed.add_argument("--dry-run", action="store_true")

    p_gate = sub.add_parser("gate", help="Run Champion-Challenger promotion gate for one task.")
    p_gate.add_argument("--task", choices=sorted(PRODUCTION_MODEL_SPECS.keys()), required=True)
    p_gate.add_argument("--challenger-alias", default="challenger")
    p_gate.add_argument("--min-improvement", type=float, default=0.0)
    p_gate.add_argument("--max-ece", type=float, default=None)
    p_gate.add_argument("--dry-run", action="store_true")

    p_rb = sub.add_parser("rollback", help="Swap :production back to :rollback for one task.")
    p_rb.add_argument("--task", choices=sorted(PRODUCTION_MODEL_SPECS.keys()), required=True)
    p_rb.add_argument("--target-alias", default="rollback")
    p_rb.add_argument("--dry-run", action="store_true")

    p_pull = sub.add_parser("pull", help="Pull and verify :production bundle(s) from W&B Model Registry.")
    p_pull.add_argument("--task", choices=sorted(PRODUCTION_MODEL_SPECS.keys()), default=None)
    p_pull.add_argument("--alias", default="production")
    p_pull.add_argument("--verify-only", action="store_true")

    args = parser.parse_args()

    if args.cmd == "inventory":
        rows = list_registry_inventory()
        print(f"{'Task':6s} | {'Collection':30s} | {'Prod':6s} | {'Rollback':8s} | {'Staging':8s} | {'Metric':26s} | Source")
        print("-" * 112)
        for r in rows:
            mv = r.get("metric_value")
            mv_s = f"{float(mv):.4f}" if isinstance(mv, (int, float)) else "—"
            print(
                f"{r['task_key']:6s} | {r['registry_collection']:30s} | "
                f"{str(r['production_version']):6s} | {str(r['rollback_versions']):8s} | "
                f"{str(r['staging_versions']):8s} | {r['metric_key']}={mv_s:<8s} | {r['source']}"
            )
    elif args.cmd == "seed-rollback":
        actions = seed_rollback_aliases(dry_run=args.dry_run)
        print(json.dumps(actions, indent=2))
    elif args.cmd == "gate":
        res = evaluate_and_promote_model(
            task_key=args.task,
            challenger_alias=args.challenger_alias,
            min_improvement=args.min_improvement,
            max_ece=args.max_ece,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "rollback":
        res = rollback_registry_model(
            task_key=args.task,
            target_alias=args.target_alias,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "pull":
        keys = [args.task] if args.task else None
        res = pull_production_models_from_registry(
            task_keys=keys,
            alias=args.alias,
            verify_only=args.verify_only,
        )
        print(json.dumps(res, indent=2))
        if not all(r.get("verified") for r in res):
            sys.exit(1)


if __name__ == "__main__":
    main()
