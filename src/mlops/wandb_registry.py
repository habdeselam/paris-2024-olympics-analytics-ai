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


def resolve_artifact_ref(artifact_ref: str) -> str:
    """Expand a short artifact ref (e.g. 'name:alias') with entity/project when present."""
    ref = require_non_empty(artifact_ref, "artifact_ref")
    if "/" in ref:
        return ref
    entity = WANDB_ENTITY.strip()
    project = require_non_empty(WANDB_PROJECT, "project")
    return f"{entity}/{project}/{ref}" if entity else f"{project}/{ref}"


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


def use_named_dataset_artifact(
    run: wandb.Run,
    artifact_ref: str = "paris-2024-clean-dataset:v3-step1-final",
) -> Any | None:
    """Attach a versioned dataset artifact to a W&B run for Dataset -> Run lineage."""
    ref = require_non_empty(artifact_ref, "artifact_ref")
    candidates = [resolve_artifact_ref(ref)]
    base_name = ref.split(":", 1)[0]
    latest_ref = resolve_artifact_ref(f"{base_name}:latest")
    if latest_ref not in candidates:
        candidates.append(latest_ref)

    for full_ref in candidates:
        try:
            return run.use_artifact(full_ref, type="dataset")
        except Exception as exc:
            print(f"  [W&B warning] Could not attach dataset artifact '{full_ref}': {exc}")
    return None


def create_named_sweep(sweep_config: dict[str, Any]) -> str:
    """Create a W&B sweep enforcing an explicit non-empty sweep name."""
    if not isinstance(sweep_config, dict):
        raise ValueError("W&B sweep_config must be a dictionary.")
    require_non_empty(sweep_config.get("name", ""), "sweep name")
    project = require_non_empty(WANDB_PROJECT, "project")
    entity = WANDB_ENTITY.strip() or None

    if not os.getenv("WANDB_API_KEY"):
        raise RuntimeError(
            "WANDB_API_KEY is missing. Set it in your local .env file before creating a W&B sweep."
        )
    return wandb.sweep(sweep=sweep_config, entity=entity, project=project)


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


def log_plotly_html(run: wandb.Run, key: str, fig: Any) -> None:
    """Log an interactive Plotly figure as wandb.Html under a validated key."""
    clean_key = require_non_empty(key, "plotly_html_key")
    html_str = fig.to_html(include_plotlyjs="cdn", full_html=False)
    run.log({clean_key: wandb.Html(html_str)})


def register_model_artifact(
    run: wandb.Run,
    artifact_name: str,
    model_path: Path,
    metadata: dict[str, Any],
    description: str,
    aliases: list[str],
    registry_collection: str = "athlete-medal-predictor",
) -> tuple[wandb.Artifact, str | None]:
    """Log a named model artifact and attempt to link it into W&B Model Registry (v0.32+ compatible)."""
    clean_collection = require_non_empty(registry_collection, "registry_collection")
    clean_aliases = require_non_empty_list(aliases, "aliases")
    artifact = log_model_artifact(
        run=run,
        artifact_name=artifact_name,
        model_path=model_path,
        metadata=metadata,
        description=description,
        aliases=clean_aliases,
    )

    # W&B 0.32 native registry path: wandb-registry-model/<collection>
    try:
        api = wandb.Api()
        existing = []
        try:
            existing = [r.name for r in api.registries()]
        except Exception:
            existing = []
        if "model" not in existing:
            try:
                api.create_registry(
                    name="model",
                    visibility="organization",
                    description="Paris 2024 Olympic ML Models",
                    artifact_types=["model"],
                )
            except Exception:
                pass
    except Exception:
        pass

    entity = WANDB_ENTITY.strip()
    candidate_paths = [f"wandb-registry-model/{clean_collection}"]
    if entity:
        candidate_paths.append(f"{entity}/model-registry/{clean_collection}")
    else:
        candidate_paths.append(f"model-registry/{clean_collection}")

    last_exc: Exception | None = None
    for target_path in candidate_paths:
        try:
            run.link_artifact(artifact, target_path=target_path, aliases=clean_aliases)
            return artifact, target_path
        except Exception as exc:
            last_exc = exc

    print(f"  [W&B warning] Model logged as artifact but registry link skipped: {last_exc}")
    return artifact, None


def download_artifact(
    artifact_ref: str,
    artifact_type: str,
    target_dir: Path | None = None,
) -> Path:
    """Download a named W&B artifact by reference (e.g., 'paris-2024-clean-dataset:latest')."""
    art_type = require_non_empty(artifact_type, "artifact_type")
    full_ref = resolve_artifact_ref(artifact_ref)
    api = wandb.Api()
    artifact = api.artifact(full_ref, type=art_type)
    downloaded = artifact.download(root=str(target_dir) if target_dir else None)
    return Path(downloaded)
