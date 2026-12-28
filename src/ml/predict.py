"""Production inference wrapper for the calibrated athlete medal predictor & SHAP explainer."""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import ROOT_DIR
from src.ml.explain import (
    build_tree_explainer_from_transformed,
    explain_single_row,
    plot_local_shap_plotly,
)
from src.ml.features import build_inference_dataframe

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_LOCAL_BUNDLE = MODELS_DIR / "athlete_medal_model.joblib"


def _confidence_tier(prob: float) -> str:
    if prob >= 0.45:
        return "High"
    if prob >= 0.20:
        return "Moderate"
    return "Low"


class MedalPredictor:
    """Thread-safe inference wrapper holding calibrated pipeline, references, and SHAP explainer."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.base_pipeline = bundle["base_pipeline"]
        self.calibrated_model = bundle["calibrated_model"]
        self.decision_threshold = float(bundle["decision_threshold"])
        self.calibration_method = str(bundle["calibration_method"])
        self.reference_tables = bundle["reference_tables"]
        self.train_feature_stats = bundle.get("train_feature_stats", {})
        self.metadata = bundle.get("metadata", {})
        self.shap_background_df: pd.DataFrame = bundle["shap_background_df"]

        estimator = self.base_pipeline.named_steps["model"]
        self.explainer, self.output_space, self.pos_idx = build_tree_explainer_from_transformed(
            estimator, self.shap_background_df
        )

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_LOCAL_BUNDLE) -> "MedalPredictor":
        path = Path(bundle_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at '{path}'. Run scripts/sweep.py first."
            )
        bundle = joblib.load(path)
        return cls(bundle, source_ref=str(path))

    @classmethod
    def from_wandb(
        cls,
        artifact_ref: str = "athlete-medal-lgbm:production",
        target_dir: Path | None = None,
    ) -> "MedalPredictor":
        from src.mlops.wandb_registry import download_artifact

        art_dir = download_artifact(artifact_ref, artifact_type="model", target_dir=target_dir)
        candidates = list(art_dir.glob("*.joblib"))
        if not candidates:
            raise FileNotFoundError(f"No .joblib bundle found in downloaded artifact '{artifact_ref}'.")
        bundle = joblib.load(candidates[0])
        return cls(bundle, source_ref=artifact_ref)

    @classmethod
    def load_default(
        cls,
        bundle_path: Path = DEFAULT_LOCAL_BUNDLE,
        wandb_ref: str = "athlete-medal-lgbm:production",
    ) -> "MedalPredictor":
        if Path(bundle_path).exists():
            return cls.from_local(bundle_path)
        return cls.from_wandb(wandb_ref)

    def predict_athlete(
        self,
        user_inputs: dict[str, Any],
        include_shap: bool = True,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Score a custom athlete profile dict and return calibrated probability + local SHAP."""
        t0 = time.perf_counter()
        X_row = build_inference_dataframe(user_inputs, self.reference_tables)

        if include_shap:
            shap_res = explain_single_row(
                explainer=self.explainer,
                base_pipeline=self.base_pipeline,
                calibrated_model=self.calibrated_model,
                X_row_raw=X_row,
                output_space=self.output_space,
                top_k=top_k,
            )
            cal_prob = shap_res["calibrated_probability"]
            raw_prob = shap_res["raw_probability"]
            shap_payload: dict[str, Any] | None = shap_res
        else:
            raw_prob = float(self.base_pipeline.predict_proba(X_row)[0, self.pos_idx])
            cal_prob = float(self.calibrated_model.predict_proba(X_row)[0, self.pos_idx])
            shap_payload = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        predicted_medallist = bool(cal_prob >= self.decision_threshold)

        return {
            "calibrated_probability": round(cal_prob, 6),
            "raw_probability": round(raw_prob, 6),
            "predicted_medallist": predicted_medallist,
            "decision_threshold": self.decision_threshold,
            "calibration_method": self.calibration_method,
            "confidence_tier": _confidence_tier(cal_prob),
            "latency_ms": round(latency_ms, 2),
            "model_family": self.metadata.get("model_family", "unknown"),
            "model_source": self.source_ref,
            "input_row": X_row.iloc[0].to_dict(),
            "shap": shap_payload,
        }

    def predict_existing_athlete(
        self,
        athlete_code: str,
        athletes_df: pd.DataFrame,
        include_shap: bool = True,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Extract strictly pre-Games fields for an existing Paris 2024 athlete and predict."""
        match = athletes_df[athletes_df["code"].astype(str) == str(athlete_code)]
        if match.empty:
            raise KeyError(f"Athlete code '{athlete_code}' not found in athletes_df.")
        r = match.iloc[0]

        def _val(col: str, default: Any = None) -> Any:
            v = r.get(col, default)
            return default if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else v

        user_inputs: dict[str, Any] = {
            "age": float(_val("age", 26.0)),
            "height_cm": _val("height_cm", None),
            "has_height": bool(_val("has_height", False)),
            "gender": str(_val("gender", "Female")),
            "country_code": str(_val("country_code", "FRA")),
            "primary_discipline": str(_val("primary_discipline", "Swimming")),
            "num_disciplines": int(_val("num_disciplines", 1)),
            "num_events": int(_val("num_events", 1)),
            "is_team_athlete": bool(_val("is_team_athlete", False)),
            "team_count": int(_val("team_count", 0)),
            "num_languages": int(_val("num_languages", 1)),
            "has_coach": bool(pd.notna(r.get("coach", np.nan))),
            "has_bio": bool(_val("has_bio", False)),
            "is_migrant_birth": _val("is_migrant_birth", "Unknown"),
            "is_migrant_residence": _val("is_migrant_residence", "Unknown"),
        }
        res = self.predict_athlete(user_inputs, include_shap=include_shap, top_k=top_k)
        res["athlete_name"] = str(_val("name", athlete_code))
        res["athlete_code"] = str(athlete_code)
        res["actual_is_medallist"] = bool(_val("is_medallist", False))
        return res

    def build_local_shap_figure(self, prediction: dict[str, Any], top_k: int = 10) -> go.Figure:
        """Return an editorial Plotly figure explaining a prediction returned by predict_athlete."""
        return plot_local_shap_plotly(prediction.get("shap") or {}, top_k=top_k)
