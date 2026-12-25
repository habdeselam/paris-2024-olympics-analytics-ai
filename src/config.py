"""Project paths and environment configuration."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_PARQUET_DIR = PROCESSED_DATA_DIR / "parquet"
PROCESSED_CSV_DIR = PROCESSED_DATA_DIR / "csv"

OLYMPICS_START_DATE = "2024-07-26"


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv(ROOT_DIR / ".env")

WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris-2024-olympics-analytics-ai")
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "")
