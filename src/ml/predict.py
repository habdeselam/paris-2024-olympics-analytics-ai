"""Production inference wrapper for athlete medal ensemble, conformal sets, duel & SHAP."""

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
    explain_single_row_ensemble,
    plot_duel_shap_plotly,
    plot_local_shap_plotly,
)
from src.ml.features import (
    BIO_RICHNESS_FIELDS,
    build_inference_batch,
    build_inference_dataframe,
    categorize_occupation,
    parse_coach_nationality_match,
)
from src.ml.models import predict_conformal_set

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_LOCAL_BUNDLE = MODELS_DIR / "athlete_medal_model.joblib"

# Verified exact athletes.code values for one-click Legend presets
LEGEND_PRESETS: list[dict[str, str]] = [
    {"key": "nemour", "label": "Kaylia Nemour (ALG)", "code": "1545688", "note": "Artistic Gymnastics · 1G"},
    {"key": "khelif", "label": "Imane Khelif (ALG)", "code": "1540353", "note": "Boxing · 1G"},
    {"key": "marchand", "label": "Léon Marchand (FRA)", "code": "1909294", "note": "Swimming · 4G 1B"},
    {"key": "biles", "label": "Simone Biles (USA)", "code": "1959861", "note": "Artistic Gymnastics · 3G 1S"},
    {"key": "duplantis", "label": "Armand Duplantis (SWE)", "code": "1569203", "note": "Athletics · 1G"},
    {"key": "djokovic", "label": "Novak Djokovic (SRB)", "code": "1956398", "note": "Tennis · 1G"},
]


def _confidence_tier(prob: float) -> str:
    if prob >= 0.45:
        return "High"
    if prob >= 0.20:
        return "Moderate"
    return "Low"


class MedalPredictor:
    """Thread-safe inference wrapper holding calibrated pipeline/ensemble, conformal & SHAP."""

    _default_cache: dict[str, "MedalPredictor"] = {}

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.base_pipeline = bundle["base_pipeline"]
        self.calibrated_model = bundle["calibrated_model"]
        self.decision_threshold = float(bundle["decision_threshold"])
        self.calibration_method = str(bundle["calibration_method"])
        self.conformal_cfg: dict[str, float] | None = bundle.get("conformal")
        self.reference_tables = bundle["reference_tables"]
        self.train_feature_stats = bundle.get("train_feature_stats", {})
        self.metadata = bundle.get("metadata", {})
        self.shap_background_df: pd.DataFrame = bundle["shap_background_df"]
        self.test_probabilities_sample: list[float] = list(bundle.get("test_probabilities_sample", []))

        self.is_ensemble = hasattr(self.base_pipeline, "members")
        if self.is_ensemble:
            self.member_explainers: dict[str, Any] = {}
            spaces = []
            for name, pipe in self.base_pipeline.members:
                est = pipe.named_steps["model"]
                bg_df = pipe.named_steps["prep"].transform(
                    bundle.get("shap_background_raw_df")
                ) if bundle.get("shap_background_raw_df") is not None else self.shap_background_df
                exp, space, _ = build_tree_explainer_from_transformed(est, bg_df)
                self.member_explainers[name] = exp
                spaces.append(space)
            self.output_space = "raw_log_odds" if all(s == "raw_log_odds" for s in spaces) else spaces[0]
            self.pos_idx = 1
            self.explainer = None
        else:
            estimator = self.base_pipeline.named_steps["model"]
            self.explainer, self.output_space, self.pos_idx = build_tree_explainer_from_transformed(
                estimator, self.shap_background_df
            )
            self.member_explainers = {}

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_LOCAL_BUNDLE) -> "MedalPredictor":
        path = Path(bundle_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at '{path}'. Run scripts/promote_task1_ensemble.py first."
            )
        bundle = joblib.load(path)
        return cls(bundle, source_ref=str(path))

    @classmethod
    def from_wandb(
        cls,
        artifact_ref: str = "athlete-medal-ensemble:production",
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
        wandb_ref: str = "athlete-medal-ensemble:production",
    ) -> "MedalPredictor":
        path = Path(bundle_path)
        cache_key = str(path.resolve()) if path.exists() else f"wandb:{wandb_ref}"
        cached = cls._default_cache.get(cache_key)
        if cached is not None:
            return cached
        inst = cls.from_local(path) if path.exists() else cls.from_wandb(wandb_ref)
        cls._default_cache[cache_key] = inst
        return inst

    def _member_probas_and_band(self, X_df: pd.DataFrame, cal_prob: float) -> tuple[dict[str, float], list[float]]:
        if self.is_ensemble:
            raw_members = self.base_pipeline.predict_member_probas(X_df)
            m_dict = {k: round(float(v[0]), 5) for k, v in raw_members.items()}
            vals = list(m_dict.values())
            spread = float(np.std(vals)) if len(vals) > 1 else 0.04
            half = max(0.035, 1.35 * spread)
        else:
            m_dict = {str(self.metadata.get("model_family", "model")): round(cal_prob, 5)}
            half = 0.05
        lo = round(max(0.0, cal_prob - half), 4)
        hi = round(min(1.0, cal_prob + half), 4)
        return m_dict, [lo, hi]

    def predict_batch_proba(self, user_inputs_list: list[dict[str, Any]]) -> np.ndarray:
        """Fast vectorized batch calibrated probabilities for counterfactuals & sweeps."""
        if not user_inputs_list:
            return np.array([], dtype=float)
        X_batch = build_inference_batch(user_inputs_list, self.reference_tables)
        return np.asarray(self.calibrated_model.predict_proba(X_batch)[:, self.pos_idx], dtype=float)

    def predict_athlete(
        self,
        user_inputs: dict[str, Any],
        include_shap: bool = True,
        top_k: int = 15,
    ) -> dict[str, Any]:
        """Score a custom athlete profile dict and return calibrated prob, conformal set & SHAP."""
        t0 = time.perf_counter()
        X_row = build_inference_dataframe(user_inputs, self.reference_tables)

        if include_shap:
            if self.is_ensemble:
                shap_res = explain_single_row_ensemble(
                    ensemble_model=self.base_pipeline,
                    member_explainers=self.member_explainers,
                    calibrated_model=self.calibrated_model,
                    X_row_raw=X_row,
                    output_space=self.output_space,
                    top_k=top_k,
                )
            else:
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

        member_probs, epistemic_band = self._member_probas_and_band(X_row, cal_prob)
        conformal = predict_conformal_set(cal_prob, self.conformal_cfg)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        predicted_medallist = bool(cal_prob >= self.decision_threshold)

        return {
            "calibrated_probability": round(cal_prob, 6),
            "raw_probability": round(raw_prob, 6),
            "member_probabilities": member_probs,
            "epistemic_band": epistemic_band,
            "conformal": conformal,
            "predicted_medallist": predicted_medallist,
            "decision_threshold": self.decision_threshold,
            "calibration_method": self.calibration_method,
            "confidence_tier": _confidence_tier(cal_prob),
            "latency_ms": round(latency_ms, 2),
            "model_family": self.metadata.get("model_family", "ensemble"),
            "model_source": self.source_ref,
            "input_row": X_row.iloc[0].to_dict(),
            "shap": shap_payload,
        }

    def extract_athlete_inputs(
        self,
        athlete_code: str,
        athletes_df: pd.DataFrame,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Extract strictly pre-Games UI inputs + revealable actual outcome metadata."""
        match = athletes_df[athletes_df["code"].astype(str) == str(athlete_code)]
        if match.empty:
            raise KeyError(f"Athlete code '{athlete_code}' not found in athletes_df.")
        r = match.iloc[0]

        def _val(col: str, default: Any = None) -> Any:
            v = r.get(col, default)
            return default if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else v

        cc = str(_val("country_code", "FRA"))
        bio_score = sum(1.0 for bcol in BIO_RICHNESS_FIELDS if bcol in r.index and pd.notna(r.get(bcol)))

        user_inputs: dict[str, Any] = {
            "age": float(_val("age", 26.0)),
            "height_cm": _val("height_cm", None),
            "has_height": bool(_val("has_height", False)),
            "gender": str(_val("gender", "Female")),
            "country_code": cc,
            "primary_discipline": str(_val("primary_discipline", "Swimming")),
            "num_disciplines": int(_val("num_disciplines", 1)),
            "num_events": int(_val("num_events", 1)),
            "is_team_athlete": bool(_val("is_team_athlete", False)),
            "team_count": int(_val("team_count", 0)),
            "num_languages": int(_val("num_languages", 1)),
            "has_coach": bool(pd.notna(r.get("coach", np.nan))),
            "coach_nationality_match": parse_coach_nationality_match(r.get("coach", np.nan), cc),
            "has_bio": bool(_val("has_bio", False)),
            "bio_richness_score": float(bio_score),
            "has_sporting_relatives": bool(pd.notna(r.get("sporting_relatives", np.nan))),
            "has_other_sports": bool(pd.notna(r.get("other_sports", np.nan))),
            "occupation_category": categorize_occupation(r.get("occupation", np.nan)),
            "is_migrant_birth": _val("is_migrant_birth", "Unknown"),
            "is_migrant_residence": _val("is_migrant_residence", "Unknown"),
        }
        g = int(_val("gold_count", 0))
        s = int(_val("silver_count", 0))
        b = int(_val("bronze_count", 0))
        tot = int(_val("total_medals", 0))
        actual_meta = {
            "code": str(athlete_code),
            "name": str(_val("name", athlete_code)),
            "country_code": cc,
            "primary_discipline": str(_val("primary_discipline", "")),
            "actual_is_medallist": bool(_val("is_medallist", False)),
            "gold": g,
            "silver": s,
            "bronze": b,
            "total_medals": tot,
            "medal_summary": f"{g}G · {s}S · {b}B" if tot > 0 else "No medal",
        }
        return user_inputs, actual_meta

    def predict_existing_athlete(
        self,
        athlete_code: str,
        athletes_df: pd.DataFrame,
        include_shap: bool = True,
        top_k: int = 15,
    ) -> dict[str, Any]:
        """Extract strictly pre-Games fields for an existing Paris 2024 athlete and predict."""
        user_inputs, actual_meta = self.extract_athlete_inputs(athlete_code, athletes_df)
        res = self.predict_athlete(user_inputs, include_shap=include_shap, top_k=top_k)
        res["athlete_name"] = actual_meta["name"]
        res["athlete_code"] = actual_meta["code"]
        res["actual_is_medallist"] = actual_meta["actual_is_medallist"]
        res["actual_meta"] = actual_meta
        return res

    def predict_duel(
        self,
        inputs_a: dict[str, Any],
        inputs_b: dict[str, Any],
        name_a: str = "Athlete A",
        name_b: str = "Athlete B",
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Score two athletes head-to-head and build differential SHAP tug-of-war chart."""
        pred_a = self.predict_athlete(inputs_a, include_shap=True, top_k=50)
        pred_b = self.predict_athlete(inputs_b, include_shap=True, top_k=50)
        fig = plot_duel_shap_plotly(
            pred_a.get("shap") or {},
            pred_b.get("shap") or {},
            name_a=name_a,
            name_b=name_b,
            top_k=top_k,
        )
        edge_pp = (pred_a["calibrated_probability"] - pred_b["calibrated_probability"]) * 100.0
        return {
            "name_a": name_a,
            "name_b": name_b,
            "pred_a": pred_a,
            "pred_b": pred_b,
            "edge_pp_a_minus_b": round(edge_pp, 2),
            "winner_name": name_a if edge_pp >= 0 else name_b,
            "duel_shap_fig": fig,
        }

    def build_local_shap_figure(self, prediction: dict[str, Any], top_k: int = 10) -> go.Figure:
        """Return an editorial Plotly figure explaining a prediction returned by predict_athlete."""
        return plot_local_shap_plotly(prediction.get("shap") or {}, top_k=top_k)
