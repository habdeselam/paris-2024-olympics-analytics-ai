"""W&B dataset and model registry helpers with strict non-empty naming enforcement."""

import os
from pathlib import Path
from typing import Any

import wandb

from src.config import WANDB_ENTITY, WANDB_PROJECT


def require_non_empty(value: str, label: str) -> str:
    """Validate that a W&B identifier/name is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"W&B '{label}' must be a non-empty descriptive string.")
    return value.strip()


def require_non_empty_list(values: list[str], label: str) -> list[str]:
    """Validate that a list of W&B labels (e.g., tags or aliases) is non-empty."""
    cleaned = [require_non_empty(v, label) for v in (values or [])]
    if not cleaned:
        raise ValueError(f"W&B '{label}' must contain at least one non-empty value.")
    return cleaned


def init_named_run(
    name: str,
    job_type: str,
    group: str,
    tags: list[str],
    config: dict[str, Any] | None = None,
    notes: str = "",
) -> wandb.Run:
    """Initialize a W&B run enforcing explicit descriptive name, job_type, group, and tags."""
    run_name = require_non_empty(name, "name")
    run_job_type = require_non_empty(job_type, "job_type")
    run_group = require_non_empty(group, "group")
    run_tags = require_non_empty_list(tags, "tags")

    project = require_non_empty(WANDB_PROJECT, "project")
    entity = WANDB_ENTITY.strip() or None

    if not os.getenv("WANDB_API_KEY"):
        raise RuntimeError(
            "WANDB_API_KEY is missing. Set it in your local .env file before running W&B logging."
        )

    return wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        job_type=run_job_type,
        group=run_group,
        tags=run_tags,
        config=config or {},
        notes=notes,
    )


def log_dataset_artifact(
    run: wandb.Run,
    artifact_name: str,
    parquet_dir: Path,
    external_dir: Path,
    data_dictionary_path: Path,
    metadata: dict[str, Any],
    description: str,
    aliases: list[str],
) -> wandb.Artifact:
    """Log the cleaned Parquet tables, external lookups, and data dictionary as a W&B dataset artifact."""
    name = require_non_empty(artifact_name, "artifact_name")
    desc = require_non_empty(description, "description")
    clean_aliases = require_non_empty_list(aliases, "aliases")

    artifact = wandb.Artifact(
        name=name,
        type="dataset",
        description=desc,
        metadata=metadata,
    )
    artifact.add_dir(str(parquet_dir), name="parquet")
    artifact.add_dir(str(external_dir), name="external")
    artifact.add_file(str(data_dictionary_path), name="data_dictionary.md")
    run.log_artifact(artifact, aliases=clean_aliases)
    return artifact


def log_model_artifact(
    run: wandb.Run,
    artifact_name: str,
    model_path: Path,
    metadata: dict[str, Any],
    description: str,
    aliases: list[str],
) -> wandb.Artifact:
    """Log a trained model file or directory as a named W&B model artifact."""
    name = require_non_empty(artifact_name, "artifact_name")
    desc = require_non_empty(description, "description")
    clean_aliases = require_non_empty_list(aliases, "aliases")

    artifact = wandb.Artifact(
        name=name,
        type="model",
        description=desc,
        metadata=metadata,
    )
    if model_path.is_dir():
        artifact.add_dir(str(model_path))
    else:
        artifact.add_file(str(model_path))
    run.log_artifact(artifact, aliases=clean_aliases)
    return artifact


def download_artifact(
    artifact_ref: str,
    artifact_type: str,
    target_dir: Path | None = None,
) -> Path:
    """Download a named W&B artifact by reference (e.g., 'paris-2024-clean-dataset:latest')."""
    ref = require_non_empty(artifact_ref, "artifact_ref")
    art_type = require_non_empty(artifact_type, "artifact_type")
    api = wandb.Api()
    full_ref = (
        ref
        if "/" in ref
        else f"{WANDB_ENTITY}/{WANDB_PROJECT}/{ref}"
        if WANDB_ENTITY
        else f"{WANDB_PROJECT}/{ref}"
    )
    artifact = api.artifact(full_ref, type=art_type)
    downloaded = artifact.download(root=str(target_dir) if target_dir else None)
    return Path(downloaded)
