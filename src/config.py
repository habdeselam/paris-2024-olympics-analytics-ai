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

WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris-2024-olympics-analytics-ai")
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "")
