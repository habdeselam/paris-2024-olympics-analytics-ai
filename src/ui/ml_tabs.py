"""Compatibility shim re-exporting modular AI Predictor & W&B MLOps tabs."""

from src.ui.tabs.monitoring import build_ml_monitoring_tab
from src.ui.tabs.predictor import build_ml_predictor_tab

__all__ = ["build_ml_monitoring_tab", "build_ml_predictor_tab"]
