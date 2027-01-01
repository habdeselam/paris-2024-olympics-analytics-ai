"""Deploy the Paris 2024 Gradio app to Hugging Face Spaces using an allowlisted bundle."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402

ROOT_ALLOWLIST = ("app.py", "README.md", "requirements.txt", "packages.txt")
SEED_LOG_FILES = ("inference_events.jsonl", "feedback_events.jsonl")
FORBIDDEN_NAMES = {".env", "kaggle.json"}
FORBIDDEN_DIRS = ("presentation", "wandb", "data/raw", "data/processed/csv", "models/.wandb_pull_cache")
ERROR_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def _ignore_python_cache(_dir: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo")):
            ignored.add(name)
    return ignored


def _copy_file(src: Path, dst_root: Path) -> None:
    rel = src.relative_to(ROOT_DIR)
    target = dst_root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)


def stage_bundle(staging_dir: Path, include_seed_logs: bool = True) -> dict[str, object]:
    """Copy strictly allowlisted files into staging_dir and validate safety invariants."""
    for name in ROOT_ALLOWLIST:
        src = ROOT_DIR / name
        if not src.is_file():
            raise FileNotFoundError(f"Required root file missing: {src}")
        _copy_file(src, staging_dir)

    src_dir = ROOT_DIR / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Required directory missing: {src_dir}")
    shutil.copytree(src_dir, staging_dir / "src", ignore=_ignore_python_cache)

    parquet_dir = ROOT_DIR / "data" / "processed" / "parquet"
    for p in sorted(parquet_dir.rglob("*.parquet")):
        if p.is_file():
            _copy_file(p, staging_dir)

    external_dir = ROOT_DIR / "data" / "external"
    if external_dir.is_dir():
        for p in sorted(external_dir.glob("*.csv")):
            if p.is_file():
                _copy_file(p, staging_dir)

    models_dir = ROOT_DIR / "models"
    if models_dir.is_dir():
        for pattern in ("*.joblib", "*.json"):
            for p in sorted(models_dir.glob(pattern)):
                if p.is_file():
                    _copy_file(p, staging_dir)
        reports_dir = models_dir / "reports"
        if reports_dir.is_dir():
            for p in sorted(reports_dir.glob("*.png")):
                if p.is_file():
                    _copy_file(p, staging_dir)

    if include_seed_logs:
        logs_dir = ROOT_DIR / "logs"
        for name in SEED_LOG_FILES:
            p = logs_dir / name
            if p.is_file():
                _copy_file(p, staging_dir)

    files = sorted(p for p in staging_dir.rglob("*") if p.is_file())
    total_bytes = 0
    largest_rel = ""
    largest_bytes = -1

    for f in files:
        rel_posix = f.relative_to(staging_dir).as_posix()
        if f.name in FORBIDDEN_NAMES or f.name.startswith(".env."):
            raise RuntimeError(f"Safety check failed: forbidden secret/config file staged: {rel_posix}")
        for bad_prefix in FORBIDDEN_DIRS:
            if rel_posix == bad_prefix or rel_posix.startswith(f"{bad_prefix}/"):
                raise RuntimeError(f"Safety check failed: forbidden directory staged: {rel_posix}")
        size = f.stat().st_size
        total_bytes += size
        if size > largest_bytes:
            largest_bytes = size
            largest_rel = rel_posix

    return {
        "file_count": len(files),
        "total_mb": total_bytes / (1024 * 1024),
        "largest_file": largest_rel,
        "largest_mb": max(largest_bytes, 0) / (1024 * 1024),
    }


def _poll_runtime(api, repo_id: str, timeout_s: int = 600, interval_s: int = 10) -> int:
    start = time.monotonic()
    last_stage: str | None = None
    while time.monotonic() - start < timeout_s:
        rt = api.get_space_runtime(repo_id=repo_id)
        stage = str(getattr(rt, "stage", "UNKNOWN"))
        if stage != last_stage:
            elapsed = int(time.monotonic() - start)
            print(f"[HF Space] {elapsed:>3d}s stage={stage}")
            last_stage = stage
        if stage == "RUNNING":
            print(f"[HF Space] Live at https://huggingface.co/spaces/{repo_id}")
            return 0
        if stage in ERROR_STAGES:
            print(f"[HF Space] Failed with stage={stage}. Check logs at https://huggingface.co/spaces/{repo_id}")
            return 1
        time.sleep(interval_s)
    print(f"[HF Space] Timed out after {timeout_s}s waiting for RUNNING (last stage={last_stage}).")
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy Paris 2024 Gradio app to Hugging Face Spaces.")
    parser.add_argument(
        "--space-name",
        default="paris-2024-olympics-analytics-ai",
        help="Target Space repository name (default: paris-2024-olympics-analytics-ai).",
    )
    parser.add_argument(
        "--owner",
        default=None,
        help="Hugging Face username or organization (defaults to authenticated account).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create a private Space instead of a public Space.",
    )
    parser.add_argument(
        "--skip-wandb-secrets",
        action="store_true",
        help="Do not sync WANDB_API_KEY, WANDB_ENTITY, or WANDB_PROJECT to the Space.",
    )
    parser.add_argument(
        "--skip-seed-logs",
        action="store_true",
        help="Exclude local seeded JSONL monitoring logs from the Space upload.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after uploading instead of polling Space runtime.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage files into a temporary directory, verify safety/sizes, and exit without uploading.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    with tempfile.TemporaryDirectory(prefix="hf_space_stage_") as tmp:
        staging_dir = Path(tmp)
        summary = stage_bundle(staging_dir, include_seed_logs=not args.skip_seed_logs)
        print(
            f"[Staging] {summary['file_count']} files | "
            f"{summary['total_mb']:.2f} MB total | "
            f"largest: {summary['largest_file']} ({summary['largest_mb']:.2f} MB)"
        )
        if args.dry_run:
            print("[Dry Run] Validation passed. No Hugging Face API calls were made.")
            return 0

        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

        api = HfApi()
        try:
            me = api.whoami()
        except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
            print(
                "[Auth Error] Not logged in to Hugging Face (or token invalid).\n"
                "  1. Create a Write token at https://huggingface.co/settings/tokens\n"
                '  2. Run: python -c "from huggingface_hub import login; login()"\n'
                f"  Details: {exc}"
            )
            return 2

        owner = args.owner or me["name"]
        repo_id = f"{owner}/{args.space_name}"
        visibility = "private" if args.private else "public"
        print(f"[HF Space] Creating/updating {visibility} Gradio Space: {repo_id}")

        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )

        api.add_space_variable(repo_id=repo_id, key="GRADIO_SERVER_NAME", value="0.0.0.0")
        api.add_space_variable(repo_id=repo_id, key="GRADIO_SERVER_PORT", value="7860")

        if not args.skip_wandb_secrets:
            wandb_key = os.getenv("WANDB_API_KEY", "").strip()
            if wandb_key:
                api.add_space_secret(repo_id=repo_id, key="WANDB_API_KEY", value=wandb_key)
                print("[HF Space] Synced secret: WANDB_API_KEY (value redacted)")
            else:
                print("[HF Space] Warning: WANDB_API_KEY not set in environment/.env; skipping secret.")
            if WANDB_ENTITY:
                api.add_space_variable(repo_id=repo_id, key="WANDB_ENTITY", value=WANDB_ENTITY)
                print(f"[HF Space] Synced variable: WANDB_ENTITY={WANDB_ENTITY}")
            if WANDB_PROJECT:
                api.add_space_variable(repo_id=repo_id, key="WANDB_PROJECT", value=WANDB_PROJECT)
                print(f"[HF Space] Synced variable: WANDB_PROJECT={WANDB_PROJECT}")

        print("[HF Space] Uploading staged allowlisted bundle...")
        api.upload_folder(
            folder_path=str(staging_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy Paris 2024 Olympics Analytics & AI Studio",
        )
        print(f"[HF Space] Upload complete: https://huggingface.co/spaces/{repo_id}")

        if args.no_wait:
            return 0
        return _poll_runtime(api, repo_id)


if __name__ == "__main__":
    raise SystemExit(main())
