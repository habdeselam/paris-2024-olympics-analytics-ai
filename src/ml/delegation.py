"""Task 3: 206-NOC Delegation Medal Forecaster & Out-of-Fold Overperformance Index."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, Ridge, TweedieRegressor
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ROOT_DIR
from src.ml.features import HOST_COUNTRY_CODE, load_ml_source_tables
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_DELEGATION_BUNDLE = MODELS_DIR / "delegation_forecaster.joblib"

DELEGATION_NUMERIC_FEATURES: list[str] = [
    "total_athletes",
    "log1p_athletes",
    "num_sports",
    "total_teams",
    "athletes_per_sport",
    "team_athlete_pct",
    "total_coaches",
    "coaches_per_athlete",
    "noc_tech_officials_count",
    "has_coach_pct",
    "female_pct",
    "avg_age",
    "age_std",
    "multi_event_pct",
    "avg_events_per_athlete",
    "avg_languages",
    "migrant_birth_pct",
    "is_host_country",
]

DELEGATION_CAT_FEATURES: list[str] = ["continent"]
DELEGATION_FAMILIES: tuple[str, ...] = (
    "ridge_log1p",
    "poisson",
    "tweedie",
    "rf_log1p",
    "lgbm_log1p",
    "catboost_log1p",
)

NOC_PRESETS: list[str] = ["ALG", "FRA", "USA", "UZB", "KEN", "LCA", "GEO"]


def build_delegation_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build strictly pre-Games 206-NOC feature matrix (zero medal/rank leakage!)."""
    src = tables if tables is not None else load_ml_source_tables()
    cty = src["countries"].copy()
    ath = src["athletes"].copy()
    tech = src["technical_officials"].copy()

    tech_cnt = tech.groupby("organisation_code").size().rename("noc_tech_officials_count")
    ath_agg = ath.groupby("country_code", as_index=False).agg(
        team_athlete_pct=("is_team_athlete", lambda s: float(s.fillna(False).mean() * 100.0)),
        has_coach_pct=("coach", lambda s: float(s.notna().mean() * 100.0)),
        age_std=("age", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        multi_event_pct=("num_events", lambda s: float((s > 1).mean() * 100.0)),
        avg_events_per_athlete=("num_events", "mean"),
        avg_languages=("num_languages", "mean"),
    )

    df = cty.merge(ath_agg, on="country_code", how="left")
    df = df.merge(tech_cnt, left_on="country_code", right_index=True, how="left")
    df["noc_tech_officials_count"] = df["noc_tech_officials_count"].fillna(0.0).astype(float)
    df["total_athletes"] = df["total_athletes"].fillna(1.0).astype(float)
    df["log1p_athletes"] = np.log1p(np.maximum(df["total_athletes"], 0.0))
    df["num_sports"] = df["num_sports"].fillna(1.0).astype(float)
    df["total_teams"] = df["total_teams"].fillna(0.0).astype(float)
    df["athletes_per_sport"] = df["total_athletes"] / np.maximum(df["num_sports"], 1.0)
    df["total_coaches"] = df["total_coaches"].fillna(0.0).astype(float)
    df["coaches_per_athlete"] = df["total_coaches"] / np.maximum(df["total_athletes"], 1.0)
    df["female_pct"] = df["female_pct"].fillna(50.0).astype(float)
    df["avg_age"] = df["avg_age"].fillna(df["avg_age"].median()).astype(float)
    df["age_std"] = df["age_std"].fillna(0.0).astype(float)
    df["migrant_birth_pct"] = df["migrant_birth_pct"].fillna(0.0).astype(float)
    df["is_host_country"] = (df["country_code"].astype(str) == HOST_COUNTRY_CODE).astype(float)
    df["continent"] = df["continent"].fillna("Unknown").astype(str)

    X = df[DELEGATION_NUMERIC_FEATURES + DELEGATION_CAT_FEATURES].reset_index(drop=True)
    y = df["total_medals"].fillna(0.0).astype(float).reset_index(drop=True)
    meta_df = df[
        ["country_code", "country", "continent", "total_athletes", "num_sports", "total_teams", "total_coaches", "gold", "silver", "bronze", "total_medals", "medal_rank"]
    ].rename(columns={"total_medals": "actual_medals"}).reset_index(drop=True)
    return X, y, meta_df


def _expm1_clipped(v: Any) -> Any:
    return np.expm1(np.clip(v, 0.0, 6.0))


def _build_regressor_pipeline(family: str, random_state: int = 42) -> Pipeline:
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [("num", num_pipe, DELEGATION_NUMERIC_FEATURES), ("cat", cat_pipe, DELEGATION_CAT_FEATURES)],
        remainder="drop",
    )

    if family == "ridge_log1p":
        reg: Any = TransformedTargetRegressor(
            regressor=Ridge(alpha=10.0), func=np.log1p, inverse_func=_expm1_clipped
        )
    elif family == "poisson":
        reg = PoissonRegressor(alpha=1.5, max_iter=500)
    elif family == "tweedie":
        reg = TweedieRegressor(power=1.35, alpha=1.2, link="log", max_iter=500)
    elif family == "rf_log1p":
        reg = TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=260, max_depth=8, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
            func=np.log1p,
            inverse_func=_expm1_clipped,
        )
    elif family == "lgbm_log1p":
        reg = TransformedTargetRegressor(
            regressor=LGBMRegressor(
                n_estimators=180,
                learning_rate=0.04,
                num_leaves=9,
                max_depth=3,
                min_child_samples=6,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=random_state,
                verbosity=-1,
                n_jobs=1,
            ),
            func=np.log1p,
            inverse_func=_expm1_clipped,
        )
    elif family == "catboost_log1p":
        reg = TransformedTargetRegressor(
            regressor=CatBoostRegressor(
                iterations=280,
                learning_rate=0.04,
                depth=4,
                l2_leaf_reg=4.0,
                random_seed=random_state,
                verbose=0,
                allow_writing_files=False,
                thread_count=2,
            ),
            func=np.log1p,
            inverse_func=_expm1_clipped,
        )
    else:
        raise ValueError(f"Unknown delegation model family '{family}'.")
    return Pipeline([("prep", prep), ("reg", reg)])


def _strat_bins(y: np.ndarray) -> np.ndarray:
    bins = np.zeros(len(y), dtype=int)
    bins[(y >= 1) & (y <= 2)] = 1
    bins[(y >= 3) & (y <= 9)] = 2
    bins[y >= 10] = 3
    return bins


def _eval_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.maximum(np.asarray(y_true, dtype=float), 0.0)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    rho = float(spearmanr(yt, yp).statistic)
    rmsle = float(root_mean_squared_error(np.log1p(yt), np.log1p(yp)))
    f1_med = float(f1_score((yt >= 1.0).astype(int), (yp >= 0.5).astype(int), zero_division=0))
    return {
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "rmsle": round(rmsle, 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "spearman_rho": round(rho if np.isfinite(rho) else 0.0, 4),
        "medalling_f1": round(f1_med, 4),
    }


def fit_delegation_bundle(tables: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Benchmark 6 regressors via RepeatedStratifiedKFold (5x5), compute OOF index & conformal band."""
    X, y, meta_df = build_delegation_dataset(tables)
    y_arr = y.to_numpy(dtype=float)
    y_bins = _strat_bins(y_arr)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

    bench_rows: list[dict[str, Any]] = []
    oof_preds_map: dict[str, np.ndarray] = {}

    for fam in DELEGATION_FAMILIES:
        pipe = _build_regressor_pipeline(fam, random_state=42)
        pred_sum = np.zeros(len(y_arr), dtype=float)
        pred_cnt = np.zeros(len(y_arr), dtype=float)
        for tr_i, va_i in rskf.split(X, y_bins):
            est = clone(pipe)
            est.fit(X.iloc[tr_i], y.iloc[tr_i])
            preds = np.maximum(est.predict(X.iloc[va_i]), 0.0)
            pred_sum[va_i] += preds
            pred_cnt[va_i] += 1.0
        oof = pred_sum / np.maximum(pred_cnt, 1.0)
        oof_preds_map[fam] = oof
        metrics = _eval_preds(y_arr, oof)
        bench_rows.append({"model_family": fam, **metrics})

    # Rank balancing RMSLE, RMSE (large-NOC stability), and Spearman rank fidelity
    bench_rows.sort(key=lambda r: (r["rmsle"] + 0.015 * r["rmse"], -r["spearman_rho"]))
    top2 = [bench_rows[0]["model_family"], bench_rows[1]["model_family"]]

    # Blend top 2 OOF predictions (60/40) and check if blend beats single best
    oof_blend = 0.60 * oof_preds_map[top2[0]] + 0.40 * oof_preds_map[top2[1]]
    blend_metrics = _eval_preds(y_arr, oof_blend)

    if (blend_metrics["rmsle"] + 0.015 * blend_metrics["rmse"]) <= (bench_rows[0]["rmsle"] + 0.015 * bench_rows[0]["rmse"]):
        chosen_name = f"blend({top2[0]}+{top2[1]})"
        chosen_members = list(zip(top2, [0.60, 0.40]))
        chosen_oof = oof_blend
        chosen_metrics = blend_metrics
    else:
        chosen_name = bench_rows[0]["model_family"]
        chosen_members = [(chosen_name, 1.0)]
        chosen_oof = oof_preds_map[chosen_name]
        chosen_metrics = bench_rows[0]

    # Fit winning pipeline(s) on full 206 NOCs for simulation
    fitted_models: list[tuple[str, float, Pipeline]] = []
    for fam, w in chosen_members:
        est = _build_regressor_pipeline(fam, random_state=42)
        est.fit(X, y)
        fitted_models.append((fam, float(w), est))

    # Conformal 80% log-residual interval from strictly OOF predictions
    log_res = np.log1p(y_arr) - np.log1p(np.maximum(chosen_oof, 0.0))
    abs_log_res = np.abs(log_res)
    n = len(abs_log_res)
    q80_log = float(np.quantile(abs_log_res, min(1.0, np.ceil((n + 1) * 0.80) / n), method="higher"))
    res_std = float(np.std(log_res, ddof=1) + 1e-6)

    # Strictly OOF Overperformance Table for all 206 NOCs
    ov = meta_df.copy()
    ov["expected_medals_oof"] = np.round(np.maximum(chosen_oof, 0.0), 2)
    ov["overperformance_delta"] = np.round(ov["actual_medals"] - ov["expected_medals_oof"], 2)
    ov["overperformance_ratio"] = np.round((ov["actual_medals"] + 1.0) / (ov["expected_medals_oof"] + 1.0), 3)
    ov["overperformance_z"] = np.round(log_res / res_std, 2)

    # NOC default profiles for instant simulator presets
    noc_profiles: dict[str, dict[str, Any]] = {}
    for i in range(len(X)):
        cc = str(meta_df.iloc[i]["country_code"])
        noc_profiles[cc] = {
            **{col: float(X.iloc[i][col]) for col in DELEGATION_NUMERIC_FEATURES},
            "continent": str(X.iloc[i]["continent"]),
            "country": str(meta_df.iloc[i]["country"]),
            "actual_medals": int(meta_df.iloc[i]["actual_medals"]),
            "expected_oof": float(ov.iloc[i]["expected_medals_oof"]),
        }

    metadata = {
        "chosen_model": chosen_name,
        "members": {f: w for f, w in chosen_members},
        "cv_strategy": "RepeatedStratifiedKFold(5x5 on 4 medal-tier bins)",
        "n_nocs": int(len(X)),
        "n_features": len(DELEGATION_NUMERIC_FEATURES) + len(DELEGATION_CAT_FEATURES),
        "metrics_oof": {k: float(v) for k, v in chosen_metrics.items() if isinstance(v, (int, float))},
        "q80_log_conformal": round(q80_log, 4),
        "residual_log_std": round(res_std, 4),
        "benchmark_rows": bench_rows,
        "top_overperformers": ov.sort_values("overperformance_z", ascending=False).head(10)[
            ["country_code", "country", "actual_medals", "expected_medals_oof", "overperformance_delta", "overperformance_ratio", "overperformance_z"]
        ].to_dict(orient="records"),
    }

    return {
        "fitted_models": fitted_models,
        "q80_log": q80_log,
        "overperformance_df": ov,
        "noc_profiles": noc_profiles,
        "benchmark_df": pd.DataFrame(bench_rows),
        "actual_sorted": np.sort(y_arr)[::-1].tolist(),
        "valid_continents": sorted(X["continent"].unique().tolist()),
        "metadata": metadata,
    }


class DelegationForecaster:
    """Interactive NOC Medal Forecaster & Overperformance Index wrapper."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.fitted_models: list[tuple[str, float, Pipeline]] = bundle["fitted_models"]
        self.q80_log: float = float(bundle["q80_log"])
        self.overperformance_df: pd.DataFrame = bundle["overperformance_df"]
        self.noc_profiles: dict[str, dict[str, Any]] = bundle["noc_profiles"]
        self.benchmark_df: pd.DataFrame = bundle["benchmark_df"]
        self.actual_sorted: list[float] = list(bundle["actual_sorted"])
        self.valid_continents: list[str] = list(bundle["valid_continents"])
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_DELEGATION_BUNDLE) -> "DelegationForecaster":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def _build_row(self, inputs: dict[str, Any]) -> pd.DataFrame:
        n_ath = max(1.0, float(inputs.get("total_athletes", 46)))
        n_sp = max(1.0, float(inputs.get("num_sports", 15)))
        n_co = max(0.0, float(inputs.get("total_coaches", 5)))
        row = {
            "total_athletes": n_ath,
            "log1p_athletes": float(np.log1p(n_ath)),
            "num_sports": n_sp,
            "total_teams": max(0.0, float(inputs.get("total_teams", 2))),
            "athletes_per_sport": n_ath / n_sp,
            "team_athlete_pct": float(inputs.get("team_athlete_pct", 12.0)),
            "total_coaches": n_co,
            "coaches_per_athlete": n_co / n_ath,
            "noc_tech_officials_count": max(0.0, float(inputs.get("noc_tech_officials_count", 2))),
            "has_coach_pct": float(inputs.get("has_coach_pct", 70.0)),
            "female_pct": float(inputs.get("female_pct", 48.0)),
            "avg_age": float(inputs.get("avg_age", 26.0)),
            "age_std": float(inputs.get("age_std", 4.8)),
            "multi_event_pct": float(inputs.get("multi_event_pct", 18.0)),
            "avg_events_per_athlete": float(inputs.get("avg_events_per_athlete", 1.25)),
            "avg_languages": float(inputs.get("avg_languages", 2.0)),
            "migrant_birth_pct": float(inputs.get("migrant_birth_pct", 8.0)),
            "is_host_country": 1.0 if bool(inputs.get("is_host_country", False)) else 0.0,
            "continent": str(inputs.get("continent", "Africa")),
        }
        return pd.DataFrame([row], columns=DELEGATION_NUMERIC_FEATURES + DELEGATION_CAT_FEATURES)

    def _predict_df(self, df: pd.DataFrame) -> np.ndarray:
        pred = np.zeros(len(df), dtype=float)
        for _, w, est in self.fitted_models:
            pred += w * np.maximum(np.asarray(est.predict(df), dtype=float), 0.0)
        return np.maximum(pred, 0.0)

    def simulate_delegation(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Forecast expected medal tally, 80% conformal band, rank, peer & sensitivities."""
        base_df = self._build_row(inputs)
        exp_m = float(self._predict_df(base_df)[0])
        log_p = float(np.log1p(exp_m))
        lo = float(max(0.0, np.expm1(max(0.0, log_p - self.q80_log))))
        hi = float(np.expm1(log_p + self.q80_log))
        proj_rank = int(1 + sum(1 for a in self.actual_sorted if a > exp_m))

        # Closest real delegation by size + sports
        n_ath = float(base_df.iloc[0]["total_athletes"])
        n_sp = float(base_df.iloc[0]["num_sports"])
        best_cc, best_dist = "ALG", 1e9
        for cc, prof in self.noc_profiles.items():
            d = abs(np.log1p(prof["total_athletes"]) - np.log1p(n_ath)) + 0.5 * abs(prof["num_sports"] - n_sp) / 10.0
            if d < best_dist:
                best_dist = d
                best_cc = cc
        peer = self.noc_profiles[best_cc]

        # Marginal sensitivity experiments in one batch
        levers = [
            ("+15 Athletes", {"total_athletes": n_ath + 15}),
            ("+3 Teams", {"total_teams": float(base_df.iloc[0]["total_teams"]) + 3}),
            ("+5 Coaches", {"total_coaches": float(base_df.iloc[0]["total_coaches"]) + 5}),
            ("+4 Sports", {"num_sports": n_sp + 4}),
            ("+5 Officials", {"noc_tech_officials_count": float(base_df.iloc[0]["noc_tech_officials_count"]) + 5}),
            ("+10% Multi-Ev", {"multi_event_pct": min(100.0, float(base_df.iloc[0]["multi_event_pct"]) + 10.0)}),
        ]
        if not bool(inputs.get("is_host_country", False)):
            levers.append(("Host Boost", {"is_host_country": True}))

        batch_rows = [self._build_row({**inputs, **patch}) for _, patch in levers]
        batch_preds = self._predict_df(pd.concat(batch_rows, ignore_index=True))
        sensitivities = [
            {"lever": lbl, "delta_medals": round(float(p - exp_m), 2), "new_expected": round(float(p), 2)}
            for (lbl, _), p in zip(levers, batch_preds)
        ]

        return {
            "expected_medals": round(exp_m, 2),
            "conformal_low": round(lo, 1),
            "conformal_high": round(hi, 1),
            "projected_rank": proj_rank,
            "closest_peer_noc": best_cc,
            "closest_peer_country": peer["country"],
            "closest_peer_actual": int(peer["actual_medals"]),
            "sensitivities": sensitivities,
        }

    def get_overperformance_table(self, mode: str = "overperformers") -> pd.DataFrame:
        df = self.overperformance_df.copy()
        df["country"] = df.apply(
            lambda r: "Refugee Olympic Team"
            if str(r["country_code"]).upper() == "EOR"
            else (
                "Individual Neutral Athletes"
                if str(r["country_code"]).upper() == "AIN"
                else ("United Arab Emirates" if str(r["country"]) == "UA Emirates" else str(r["country"]))
            ),
            axis=1,
        )
        if mode == "underperformers":
            return df.sort_values("overperformance_z", ascending=True).head(15).reset_index(drop=True)
        if mode == "small":
            return df[df["total_athletes"] < 50].sort_values("overperformance_ratio", ascending=False).head(15).reset_index(drop=True)
        return df.sort_values("overperformance_z", ascending=False).head(15).reset_index(drop=True)

    def plot_overperformance_scatter(
        self,
        scope: str = "all",
        highlight_noc: str | None = None,
    ) -> go.Figure:
        """Actual vs OOF Expected medals scatter with 45° parity line & haloed labels."""
        df = self.overperformance_df.copy()
        if scope == "medalling":
            df = df[df["actual_medals"] > 0]
        elif scope == "small":
            df = df[df["total_athletes"] < 50]

        def _color(z: float) -> str:
            if z >= 0.9:
                return "#D97706"
            if z <= -0.9:
                return "#B91C1C"
            return "#0F766E"

        colors = [_color(float(z)) for z in df["overperformance_z"]]
        sizes = np.clip(np.sqrt(df["total_athletes"].to_numpy(dtype=float)) * 0.95, 7, 25)
        annotated = {"USA", "CHN", "FRA", "UZB", "KEN", "GEO", "LCA", "ALG", "JAM", "KOR", "JPN"}
        if highlight_noc:
            annotated.add(str(highlight_noc).upper())

        max_v = max(float(df["actual_medals"].max()), float(df["expected_medals_oof"].max()), 5.0)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[0, max_v],
                y=[0, max_v],
                mode="lines",
                name="Expected Parity",
                line=dict(color="#64748B", width=1.3, dash="dash"),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["expected_medals_oof"],
                y=df["actual_medals"],
                mode="markers",
                name="NOCs (OOF)",
                marker=dict(size=sizes, color=colors, opacity=0.86, line=dict(width=1.0, color="#FFFFFF")),
                customdata=np.stack(
                    [
                        df["country"],
                        df["country_code"],
                        df["total_athletes"],
                        df["overperformance_delta"],
                        df["overperformance_z"],
                    ],
                    axis=1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    "Athletes: %{customdata[2]:,}<br>"
                    "Expected (OOF): %{x:.2f} · Actual: %{y:.0f}<br>"
                    "Delta: %{customdata[3]:+.2f} · Z: %{customdata[4]:+.2f}<extra></extra>"
                ),
            )
        )
        # Non-overlapping haloed key annotations
        for code in sorted(annotated):
            sub = df[df["country_code"] == code]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if float(r["actual_medals"]) < 1 and code != (str(highlight_noc).upper() if highlight_noc else ""):
                continue
            if scope == "all" and code in ("UZB", "KOR", "JPN", "ALG", "LCA", "GEO", "JAM", "KEN") and code != (str(highlight_noc).upper() if highlight_noc else ""):
                continue
            fig.add_annotation(
                x=float(r["expected_medals_oof"]),
                y=float(r["actual_medals"]),
                text=f"<b>{code}</b>",
                showarrow=False,
                yshift=10,
                bgcolor="rgba(255,255,255,0.86)",
                borderpad=1.5,
                font=dict(size=9.5, color="#0F172A", family=PLOTLY_FONT_FAMILY),
            )

        pad_min = -max_v * 0.04
        apply_editorial_layout(
            fig,
            height=345,
            margin=dict(l=52, r=20, t=24, b=46),
            xaxis=dict(
                title=dict(text="Expected Medals (Pre-Games Model)", font=dict(size=10.5, color="#475569")),
                type="linear",
                range=[pad_min, max_v * 1.12],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(
                title=dict(text="Actual Paris 2024 Medals", font=dict(size=10.5, color="#475569")),
                type="linear",
                range=[pad_min, max_v * 1.16],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10, color="#64748B"),
            ),
            show_top_legend=False,
        )
        return fig

    def plot_sensitivity_bar(self, sim_result: dict[str, Any]) -> go.Figure:
        """Horizontal marginal impact bar chart with crisp human-readable labels."""
        human_map = {
            "+15 Athletes": "Sending 15 more athletes",
            "+3 Teams": "Adding 3 more team entries",
            "+5 Coaches": "Adding 5 more coaches",
            "+4 Sports": "Competing in 4 more sports",
            "+5 Officials": "Adding 5 technical officials",
            "+10% Multi-Ev": "More multi-event athletes (+10%)",
            "Host Boost": "Competing as host nation",
        }
        sens = sorted(sim_result["sensitivities"], key=lambda d: d["delta_medals"])
        labels = [human_map.get(s["lever"], s["lever"]) for s in sens]
        vals = [s["delta_medals"] for s in sens]
        colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in vals]
        span = max(max(abs(v) for v in vals), 0.35)

        fig = go.Figure(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{v:+.2f}" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0F172A", family=PLOTLY_FONT_FAMILY),
                hovertemplate="<b>%{y}</b><br>Expected medal shift: %{x:+.2f}<extra></extra>",
            )
        )
        fig.add_vline(x=0, line_width=1.1, line_color="#94A3B8")
        apply_editorial_layout(
            fig,
            height=265,
            margin=dict(l=12, r=44, t=14, b=36),
            xaxis=dict(
                title=dict(text="Change in Expected Medals", font=dict(size=10.5, color="#475569")),
                range=[min(min(vals), 0) - span * 0.34, max(max(vals), 0) + span * 0.40],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10.5, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=False,
                categoryorder="array",
                categoryarray=labels,
                tickfont=dict(size=11, color="#0F172A"),
                automargin=True,
            ),
        )
        return fig
