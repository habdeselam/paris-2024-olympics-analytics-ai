"""W&B dataset and model registry helpers with strict non-empty naming enforcement."""

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import wandb

from src.config import ROOT_DIR, WANDB_ENTITY, WANDB_PROJECT

_SAFE_ALIAS_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

PRODUCTION_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "task1": {
        "artifact_name": "athlete-medal-ensemble",
        "registry_collection": "athlete-medal-predictor",
        "filename": "athlete_medal_model.joblib",
        "metadata_file": "metadata.json",
        "metric_key": "test_pr_auc",
        "higher_is_better": True,
        "label": "Task 1: Athlete Medal Ensemble",
    },
    "task2": {
        "artifact_name": "sport-archetype-clusterer",
        "registry_collection": "sport-archetype-atlas",
        "filename": "sport_archetypes.joblib",
        "metadata_file": "clustering_metadata.json",
        "metric_key": "silhouette",
        "higher_is_better": True,
        "label": "Task 2: 45-Sport Archetype Atlas",
    },
    "task3": {
        "artifact_name": "delegation-medal-forecaster",
        "registry_collection": "delegation-medal-forecaster",
        "filename": "delegation_forecaster.joblib",
        "metadata_file": "delegation_metadata.json",
        "metric_key": "oof_spearman_rho",
        "higher_is_better": True,
        "label": "Task 3: Delegation Medal Forecaster",
    },
    "task4": {
        "artifact_name": "road-to-final-predictor",
        "registry_collection": "road-to-final-predictor",
        "filename": "road_to_final_model.joblib",
        "metadata_file": "advancement_metadata.json",
        "metric_key": "test_roc_auc",
        "higher_is_better": True,
        "label": "Task 4: Road-to-Final Predictor",
    },
    "task5": {
        "artifact_name": "match-win-predictor",
        "registry_collection": "match-win-predictor",
        "filename": "match_win_model.joblib",
        "metadata_file": "matchup_metadata.json",
        "metric_key": "test_roc_auc",
        "higher_is_better": True,
        "label": "Task 5: Head-to-Head Match Winner",
    },
    "task6": {
        "artifact_name": "nlp-sport-classifier",
        "registry_collection": "nlp-sport-classifier",
        "filename": "nlp_sport_classifier.joblib",
        "metadata_file": "sport_nlp_metadata.json",
        "metric_key": "test_top5_accuracy",
        "higher_is_better": True,
        "label": "Task 6: NLP Bio-to-Sport Classifier",
    },
    "task7": {
        "artifact_name": "sport-investment-advisor",
        "registry_collection": "sport-investment-advisor",
        "filename": "sport_investment_advisor.joblib",
        "metadata_file": "investment_metadata.json",
        "metric_key": "test_roc_auc",
        "higher_is_better": True,
        "label": "Task 7: Sport Investment Advisor",
    },
    "task8": {
        "artifact_name": "peak-age-career-forecaster",
        "registry_collection": "peak-age-career-forecaster",
        "filename": "peak_age_career_forecaster.joblib",
        "metadata_file": "career_age_metadata.json",
        "metric_key": "test_roc_auc",
        "higher_is_better": True,
        "label": "Task 8: Peak Age & Career Forecaster",
    },
}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_task_spec(task_key: str) -> dict[str, Any]:
    key = require_non_empty(task_key, "task_key")
    if key not in PRODUCTION_MODEL_SPECS:
        raise ValueError(f"Unknown task_key '{key}'. Expected one of {sorted(PRODUCTION_MODEL_SPECS)}.")
    return PRODUCTION_MODEL_SPECS[key]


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


def configure_wandb_metrics(run: Any) -> None:
    """Register step axes and summary aggregations (max/min) for clean W&B curves."""
    if run is None or not hasattr(run, "define_metric"):
        return
    run.define_metric("iter/step", hidden=True)
    run.define_metric("iter/*", step_metric="iter/step")
    run.define_metric("fold/step", hidden=True)
    run.define_metric("fold/*", step_metric="fold/step")
    run.define_metric("monitor/step", hidden=True)
    run.define_metric("monitor/*", step_metric="monitor/step")
    run.define_metric("drift/*", step_metric="monitor/step")
    run.define_metric("latency/*", step_metric="monitor/step")

    for max_key in (
        "cv/pr_auc",
        "cv/roc_auc",
        "fold/pr_auc",
        "fold/running_pr_auc",
        "test/pr_auc",
        "test/roc_auc",
        "drift/max_psi",
    ):
        run.define_metric(max_key, summary="max")

    for min_key in (
        "cv/log_loss",
        "cv/brier_score",
        "cv/ece",
        "iter/val_logloss",
        "iter/train_logloss",
        "iter/catboost_val_logloss",
        "iter/lgbm_val_logloss",
        "iter/xgb_val_logloss",
    ):
        run.define_metric(min_key, summary="min")


def send_wandb_alert(
    run: Any,
    title: str,
    text: str,
    level: str = "WARN",
    wait_duration_minutes: int = 15,
) -> dict[str, Any]:
    """Emit a named W&B alert (INFO/WARN/ERROR) with deduplication cooldown."""
    clean_title = require_non_empty(title, "alert title")
    clean_text = require_non_empty(text, "alert text")
    norm_level = require_non_empty(level, "alert level").upper()
    if norm_level not in ("INFO", "WARN", "ERROR"):
        raise ValueError(f"Unsupported alert level '{level}'. Expected INFO, WARN, or ERROR.")

    ts = _utc_now_iso()
    if run is None:
        return {"sent": False, "reason": "no_active_run", "title": clean_title, "level": norm_level, "timestamp_utc": ts}
    try:
        alert_level = getattr(wandb.AlertLevel, norm_level)
        run.alert(
            title=clean_title,
            text=clean_text,
            level=alert_level,
            wait_duration=dt.timedelta(minutes=max(0, int(wait_duration_minutes))),
        )
        return {"sent": True, "title": clean_title, "level": norm_level, "timestamp_utc": ts}
    except Exception as exc:
        return {
            "sent": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "title": clean_title,
            "level": norm_level,
            "timestamp_utc": ts,
        }


def register_challenger_artifact(
    run: wandb.Run,
    task_key: str,
    model_path: Path,
    metadata: dict[str, Any],
    description: str,
    version_tag: str = "challenger-v1",
) -> tuple[wandb.Artifact, str | None]:
    """Log a candidate model as :staging/:challenger without touching :production."""
    spec = _get_task_spec(task_key)
    tag = require_non_empty(version_tag, "version_tag")
    clean_aliases = ["staging", "challenger", tag]
    artifact = log_model_artifact(
        run=run,
        artifact_name=spec["artifact_name"],
        model_path=model_path,
        metadata=metadata,
        description=description,
        aliases=clean_aliases,
    )
    target_path = f"wandb-registry-model/{spec['registry_collection']}"
    try:
        run.link_artifact(artifact, target_path=target_path, aliases=clean_aliases)
        return artifact, target_path
    except Exception as exc:
        print(f"  [W&B warning] Challenger logged as artifact but registry link skipped: {exc}")
        return artifact, None


def decide_promotion_gate(
    challenger_meta: dict[str, Any],
    production_meta: dict[str, Any] | None,
    metric_key: str,
    higher_is_better: bool = True,
    min_improvement: float = 0.0,
    max_ece: float | None = None,
) -> dict[str, Any]:
    """Pure champion-challenger promotion gate evaluating primary metric and optional ECE cap."""
    key = require_non_empty(metric_key, "metric_key")
    c_raw = (challenger_meta or {}).get(key)
    if c_raw is None:
        return {
            "approved": False,
            "reason": f"Challenger missing required metric '{key}'.",
            "metric_key": key,
            "challenger_value": None,
            "production_value": (production_meta or {}).get(key),
            "delta": None,
            "ece_checked": None,
        }
    c_val = float(c_raw)
    ece_checked: dict[str, Any] | None = None
    if max_ece is not None:
        c_ece = (challenger_meta or {}).get("test_ece")
        if c_ece is None:
            return {
                "approved": False,
                "reason": f"Challenger missing 'test_ece' for guardrail max_ece={max_ece:.4f}.",
                "metric_key": key,
                "challenger_value": c_val,
                "production_value": (production_meta or {}).get(key),
                "delta": None,
                "ece_checked": {"max_ece": float(max_ece), "challenger_ece": None, "passed": False},
            }
        c_ece_f = float(c_ece)
        ece_ok = c_ece_f <= float(max_ece)
        ece_checked = {"max_ece": float(max_ece), "challenger_ece": c_ece_f, "passed": ece_ok}
        if not ece_ok:
            return {
                "approved": False,
                "reason": f"ECE guardrail failed: challenger test_ece={c_ece_f:.4f} > max_ece={float(max_ece):.4f}.",
                "metric_key": key,
                "challenger_value": c_val,
                "production_value": (production_meta or {}).get(key),
                "delta": None,
                "ece_checked": ece_checked,
            }

    if not production_meta or production_meta.get(key) is None:
        return {
            "approved": True,
            "reason": f"No existing :production baseline for '{key}'; challenger approved ({c_val:.4f}).",
            "metric_key": key,
            "challenger_value": c_val,
            "production_value": None,
            "delta": None,
            "ece_checked": ece_checked,
        }

    p_val = float(production_meta[key])
    delta = c_val - p_val
    req = float(min_improvement)
    passed = (delta >= req) if higher_is_better else (delta <= -req)
    direction = ">=" if higher_is_better else "<="
    bound = req if higher_is_better else -req
    if passed:
        reason = f"Approved: {key} challenger={c_val:.4f} vs prod={p_val:.4f} (delta={delta:+.4f} {direction} {bound:+.4f})."
    else:
        reason = f"Rejected: {key} challenger={c_val:.4f} vs prod={p_val:.4f} (delta={delta:+.4f}, need {direction} {bound:+.4f})."
    return {
        "approved": bool(passed),
        "reason": reason,
        "metric_key": key,
        "challenger_value": c_val,
        "production_value": p_val,
        "delta": round(delta, 6),
        "ece_checked": ece_checked,
    }


def _add_aliases(artifact: Any, aliases_to_add: list[str], aliases_to_remove: list[str] | None = None) -> list[str]:
    current = list(artifact.aliases or [])
    remove_set = set(aliases_to_remove or [])
    updated = [a for a in current if a not in remove_set]
    for a in aliases_to_add:
        if a not in updated:
            updated.append(a)
    artifact.aliases = updated
    artifact.save()
    return updated


def _registry_collection_path(spec: dict[str, Any]) -> str:
    return f"wandb-registry-model/{spec['registry_collection']}"


def evaluate_and_promote_model(
    task_key: str,
    challenger_alias: str = "challenger",
    production_alias: str = "production",
    min_improvement: float = 0.0,
    max_ece: float | None = None,
    dry_run: bool = False,
    run: Any = None,
) -> dict[str, Any]:
    """Compare :challenger vs :production in W&B and atomically promote only if gate passes."""
    spec = _get_task_spec(task_key)
    api = wandb.Api()
    c_ref = resolve_artifact_ref(f"{spec['artifact_name']}:{challenger_alias}")
    p_ref = resolve_artifact_ref(f"{spec['artifact_name']}:{production_alias}")
    challenger_art = api.artifact(c_ref, type="model")
    prod_art = None
    try:
        prod_art = api.artifact(p_ref, type="model")
    except Exception:
        prod_art = None

    decision = decide_promotion_gate(
        challenger_meta=dict(challenger_art.metadata or {}),
        production_meta=dict(prod_art.metadata or {}) if prod_art is not None else None,
        metric_key=spec["metric_key"],
        higher_is_better=bool(spec["higher_is_better"]),
        min_improvement=min_improvement,
        max_ece=max_ece,
    )
    decision.update(
        {
            "task_key": task_key,
            "artifact_name": spec["artifact_name"],
            "challenger_version": challenger_art.version,
            "production_version": prod_art.version if prod_art is not None else None,
            "dry_run": bool(dry_run),
            "promoted": False,
        }
    )

    if decision["approved"] and not dry_run:
        if prod_art is not None:
            _add_aliases(prod_art, ["rollback", "previous-production"], aliases_to_remove=[production_alias])
        _add_aliases(challenger_art, [production_alias, "promoted"], aliases_to_remove=[challenger_alias, "staging"])
        if run is not None:
            try:
                run.link_artifact(challenger_art, target_path=_registry_collection_path(spec), aliases=[production_alias])
            except Exception:
                pass
            send_wandb_alert(
                run,
                title=f"Model Promoted — {spec['label']}",
                text=f"{decision['reason']} New :production = {challenger_art.version}. Previous tagged :rollback.",
                level="INFO",
                wait_duration_minutes=0,
            )
        decision["promoted"] = True
    elif not decision["approved"] and run is not None:
        send_wandb_alert(
            run,
            title=f"Promotion Gate Rejected — {spec['label']}",
            text=f"{decision['reason']} Keeping :production={decision['production_version']} unchanged.",
            level="WARN",
            wait_duration_minutes=0,
        )
    return decision


def rollback_registry_model(
    task_key: str,
    target_alias: str = "rollback",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Swap :production back to the :rollback artifact version and mark current as :reverted."""
    spec = _get_task_spec(task_key)
    api = wandb.Api()
    rb_ref = resolve_artifact_ref(f"{spec['artifact_name']}:{target_alias}")
    prod_ref = resolve_artifact_ref(f"{spec['artifact_name']}:production")
    rb_art = api.artifact(rb_ref, type="model")
    prod_art = api.artifact(prod_ref, type="model")

    result = {
        "task_key": task_key,
        "artifact_name": spec["artifact_name"],
        "from_version": prod_art.version,
        "to_version": rb_art.version,
        "dry_run": bool(dry_run),
        "swapped": False,
    }
    if not dry_run and prod_art.version != rb_art.version:
        _add_aliases(prod_art, ["reverted", "rollback"], aliases_to_remove=["production"])
        _add_aliases(rb_art, ["production"], aliases_to_remove=[])
        result["swapped"] = True
    return result


def seed_rollback_aliases(dry_run: bool = False) -> list[dict[str, Any]]:
    """Tag the newest non-production version as :rollback for every multi-version model."""
    api = wandb.Api()
    entity = WANDB_ENTITY.strip()
    project = require_non_empty(WANDB_PROJECT, "project")
    project_path = f"{entity}/{project}" if entity else project

    # Build lookup of registry collections for syncing rollback aliases where linked
    reg_colls: dict[str, Any] = {}
    try:
        for reg in api.registries():
            if reg.name == "model":
                for coll in reg.collections():
                    reg_colls[coll.name] = coll
    except Exception:
        pass

    actions: list[dict[str, Any]] = []
    for task_key, spec in PRODUCTION_MODEL_SPECS.items():
        art_name = spec["artifact_name"]
        try:
            coll = api.artifact_collection(type_name="model", name=f"{project_path}/{art_name}")
            versions = list(coll.artifacts())
        except Exception as exc:
            actions.append({"task_key": task_key, "artifact_name": art_name, "action": "error", "detail": str(exc)})
            continue

        if len(versions) < 2:
            actions.append({"task_key": task_key, "artifact_name": art_name, "action": "skipped_single_version", "versions": [v.version for v in versions]})
            continue

        already_rb = [v.version for v in versions if "rollback" in (v.aliases or [])]
        if already_rb:
            actions.append({"task_key": task_key, "artifact_name": art_name, "action": "already_has_rollback", "rollback_versions": already_rb})
            continue

        non_prod = [v for v in versions if "production" not in (v.aliases or [])]
        if not non_prod:
            actions.append({"task_key": task_key, "artifact_name": art_name, "action": "skipped_no_non_prod"})
            continue

        non_prod.sort(key=lambda v: int(v.version.lstrip("v")) if v.version.lstrip("v").isdigit() else 0, reverse=True)
        target = non_prod[0]
        reg_updated = False
        if not dry_run:
            _add_aliases(target, ["rollback"])
            reg_coll = reg_colls.get(spec["registry_collection"])
            if reg_coll is not None:
                try:
                    for rv in reg_coll.artifacts():
                        if rv.digest == target.digest and "rollback" not in (rv.aliases or []):
                            _add_aliases(rv, ["rollback"])
                            reg_updated = True
                            break
                except Exception:
                    pass
        actions.append(
            {
                "task_key": task_key,
                "artifact_name": art_name,
                "action": "would_tag_rollback" if dry_run else "tagged_rollback",
                "version": target.version,
                "registry_synced": reg_updated,
            }
        )
    return actions


def pull_production_models_from_registry(
    models_dir: Path | None = None,
    task_keys: list[str] | None = None,
    alias: str = "production",
    verify_only: bool = False,
) -> list[dict[str, Any]]:
    """Download and verify :production model bundles from W&B with safe atomic placement."""
    clean_alias = require_non_empty(alias, "alias")
    if not _SAFE_ALIAS_RE.fullmatch(clean_alias):
        raise ValueError(f"Invalid W&B artifact alias '{clean_alias}'.")
    target_models = Path(models_dir) if models_dir else (ROOT_DIR / "models")
    cache_root = target_models / ".wandb_pull_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    keys = task_keys if task_keys else list(PRODUCTION_MODEL_SPECS.keys())
    api = wandb.Api()

    results: list[dict[str, Any]] = []
    for task_key in keys:
        spec = _get_task_spec(task_key)
        ref = resolve_artifact_ref(f"{spec['artifact_name']}:{clean_alias}")
        stage_dir = cache_root / f"{task_key}_{clean_alias}"
        try:
            art = api.artifact(ref, type="model")
            downloaded_dir = Path(art.download(root=str(stage_dir))).resolve()
            expected_file = (downloaded_dir / spec["filename"]).resolve()
            if not expected_file.is_relative_to(downloaded_dir):
                raise ValueError(f"Refusing path outside artifact directory for '{spec['filename']}'.")
            if not expected_file.exists():
                candidates = [c.resolve() for c in downloaded_dir.glob("*.joblib") if c.resolve().is_relative_to(downloaded_dir)]
                if not candidates:
                    raise FileNotFoundError(f"Expected '{spec['filename']}' missing inside artifact {ref}.")
                expected_file = candidates[0]
            size_bytes = expected_file.stat().st_size
            if size_bytes <= 0:
                raise RuntimeError(f"Downloaded file '{expected_file.name}' is empty.")

            dest_path = target_models / spec["filename"]
            copied = False
            if not verify_only:
                tmp_dest = target_models / f".{spec['filename']}.tmp"
                shutil.copy2(expected_file, tmp_dest)
                os.replace(tmp_dest, dest_path)
                copied = True

            results.append(
                {
                    "task_key": task_key,
                    "label": spec["label"],
                    "artifact_name": spec["artifact_name"],
                    "version": art.version,
                    "aliases": list(art.aliases or []),
                    "digest": str(getattr(art, "digest", ""))[:12],
                    "filename": spec["filename"],
                    "size_kb": round(size_bytes / 1024.0, 1),
                    "verified": True,
                    "copied": copied,
                    "verify_only": bool(verify_only),
                    "metric_key": spec["metric_key"],
                    "metric_value": (art.metadata or {}).get(spec["metric_key"]),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "task_key": task_key,
                    "label": spec["label"],
                    "artifact_name": spec["artifact_name"],
                    "verified": False,
                    "copied": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def list_registry_inventory() -> list[dict[str, Any]]:
    """Return live W&B registry status for all 8 production models (with local fallback)."""
    entity = WANDB_ENTITY.strip()
    project = WANDB_PROJECT
    base_url = f"https://forge.coreweave.com/wandb/{entity}/{project}" if entity else "https://wandb.ai"
    models_dir = ROOT_DIR / "models"

    if os.getenv("WANDB_API_KEY"):
        try:
            api = wandb.Api()
            project_path = f"{entity}/{project}" if entity else project
            rows: list[dict[str, Any]] = []
            for task_key, spec in PRODUCTION_MODEL_SPECS.items():
                art_name = spec["artifact_name"]
                try:
                    coll = api.artifact_collection(type_name="model", name=f"{project_path}/{art_name}")
                    vers = list(coll.artifacts())
                    prod = next((v for v in vers if "production" in (v.aliases or [])), None)
                    rb = [v.version for v in vers if "rollback" in (v.aliases or [])]
                    stg = [v.version for v in vers if "staging" in (v.aliases or []) or "challenger" in (v.aliases or [])]
                    meta = dict(prod.metadata or {}) if prod is not None else {}
                    rows.append(
                        {
                            "task_key": task_key,
                            "label": spec["label"],
                            "artifact_name": art_name,
                            "registry_collection": spec["registry_collection"],
                            "production_version": prod.version if prod is not None else "—",
                            "rollback_versions": ", ".join(rb) if rb else "—",
                            "staging_versions": ", ".join(stg) if stg else "—",
                            "metric_key": spec["metric_key"],
                            "metric_value": meta.get(spec["metric_key"]),
                            "n_versions": len(vers),
                            "url": f"{base_url}/artifacts/model/{art_name}",
                            "source": "wandb_live",
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "task_key": task_key,
                            "label": spec["label"],
                            "artifact_name": art_name,
                            "registry_collection": spec["registry_collection"],
                            "production_version": "err",
                            "rollback_versions": "—",
                            "staging_versions": "—",
                            "metric_key": spec["metric_key"],
                            "metric_value": None,
                            "n_versions": 0,
                            "url": base_url,
                            "source": f"error: {type(exc).__name__}",
                        }
                    )
            return rows
        except Exception:
            pass

    # Local metadata fallback (offline / no API key)
    fallback_rows: list[dict[str, Any]] = []
    for task_key, spec in PRODUCTION_MODEL_SPECS.items():
        meta_path = models_dir / spec["metadata_file"]
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        fallback_rows.append(
            {
                "task_key": task_key,
                "label": spec["label"],
                "artifact_name": spec["artifact_name"],
                "registry_collection": spec["registry_collection"],
                "production_version": "local",
                "rollback_versions": "—",
                "staging_versions": "—",
                "metric_key": spec["metric_key"],
                "metric_value": meta.get(spec["metric_key"]),
                "n_versions": 1,
                "url": meta.get("wandb_promotion_run_url") or base_url,
                "source": "local_fallback",
            }
        )
    return fallback_rows
