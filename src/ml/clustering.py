"""Task 2: Unsupervised 45-sport archetype clustering & missing-height-safe Olympic Twin matcher."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import ROOT_DIR
from src.ml.features import load_ml_source_tables
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_CLUSTER_BUNDLE = MODELS_DIR / "sport_archetypes.joblib"

# 12 strictly 100%-coverage pre-Games structural features (zero imputed height artifacts!)
SPORT_CLUSTER_FEATURES: list[str] = [
    "age_mean",
    "age_std",
    "female_share",
    "team_athlete_share",
    "mean_events_per_athlete",
    "global_noc_reach",
    "migrant_residence_share",
    "athletes_per_event",
    "comp_days_span",
    "mean_session_minutes",
    "n_venues",
    "is_judged_sport",
]

ARCHETYPE_PALETTE: list[str] = [
    "#0F5C6E",
    "#C59B27",
    "#3B7A9E",
    "#B85D4B",
    "#334155",
    "#7C4319",
    "#64748B",
]

FEATURE_SHORT_LABELS: dict[str, str] = {
    "age_mean": "Mean Age",
    "age_std": "Age Spread",
    "female_share": "Female %",
    "team_athlete_share": "Team Share",
    "mean_events_per_athlete": "Events / Athlete",
    "global_noc_reach": "Global NOC Reach",
    "migrant_residence_share": "Migrant Share",
    "athletes_per_event": "Athletes / Event",
    "comp_days_span": "Days Span",
    "mean_session_minutes": "Session Length",
    "n_venues": "Venues",
    "is_judged_sport": "Judged Sport",
}


def _split_pipe(val: Any) -> list[str]:
    if val is None or pd.isna(val):
        return []
    return [part.strip() for part in str(val).split("|") if part.strip()]


def build_sport_feature_matrix(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 45-discipline 100%-coverage matrix and 14-sport biometric sub-atlas."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].copy()
    sch = src["schedules"].copy()
    events = src["events"].copy()
    tech = src["technical_officials"].copy()

    # Judged disciplines from technical officials
    judged_sports: set[str] = set()
    for row in tech.itertuples(index=False):
        if "judge" in str(getattr(row, "function", "") or "").lower():
            for sp in _split_pipe(getattr(row, "disciplines", None)):
                judged_sports.add(sp)

    # Active competition schedule stats
    valid = ~sch["is_cancelled"].fillna(False).astype(bool) & ~sch["is_ceremony"].fillna(False).astype(bool)
    sch_ok = sch[valid].copy()
    sch_agg = sch_ok.groupby("discipline", as_index=False).agg(
        comp_days_span=("day", "nunique"),
        n_sessions=("start_date", "size"),
        mean_session_minutes=("duration_minutes", "mean"),
        n_venues=("venue_canonical", "nunique"),
    )

    ev_counts = events.groupby("sport").size().rename("n_events")
    n_total_nocs = max(int(ath["country_code"].nunique()), 1)

    sp_agg = ath.groupby("primary_discipline", as_index=False).agg(
        n_athletes=("code", "size"),
        age_mean=("age", "mean"),
        age_std=("age", "std"),
        height_mean=("height_cm", "mean"),
        height_std=("height_cm", "std"),
        height_cov=("has_height", "mean"),
        female_share=("gender", lambda s: float((s == "Female").mean())),
        team_athlete_share=("is_team_athlete", lambda s: float(s.fillna(False).mean())),
        mean_events_per_athlete=("num_events", "mean"),
        n_nocs=("country_code", "nunique"),
        migrant_residence_share=("is_migrant_residence", lambda s: float(s.fillna(False).mean())),
        avg_languages=("num_languages", "mean"),
    )

    df = sp_agg.merge(ev_counts, left_on="primary_discipline", right_index=True, how="left")
    df = df.merge(sch_agg, left_on="primary_discipline", right_on="discipline", how="left")
    df = df.drop(columns=["discipline"], errors="ignore")

    df["n_events"] = df["n_events"].fillna(1.0).clip(lower=1.0)
    df["global_noc_reach"] = df["n_nocs"] / float(n_total_nocs)
    df["athletes_per_event"] = df["n_athletes"] / df["n_events"]
    df["age_std"] = df["age_std"].fillna(df["age_std"].median())
    df["mean_session_minutes"] = df["mean_session_minutes"].fillna(df["mean_session_minutes"].median())
    df["comp_days_span"] = df["comp_days_span"].fillna(1.0)
    df["n_venues"] = df["n_venues"].fillna(1.0)
    df["is_judged_sport"] = df["primary_discipline"].isin(judged_sports).astype(float)
    df = df.sort_values("primary_discipline").reset_index(drop=True)

    # Top representative star per sport (strictly for atlas display label, never clustering)
    stars = (
        ath.sort_values(["primary_discipline", "gold_count", "total_medals", "num_events"], ascending=[True, False, False, False])
        .groupby("primary_discipline", as_index=False)
        .first()[["primary_discipline", "name", "country_code"]]
        .rename(columns={"name": "top_athlete", "country_code": "top_athlete_noc"})
    )
    df = df.merge(stars, on="primary_discipline", how="left")

    # Verify zero NaNs in the 12 clustering columns
    missing = int(df[SPORT_CLUSTER_FEATURES].isna().sum().sum())
    if missing > 0:
        raise ValueError(f"Expected 0 NaNs in SPORT_CLUSTER_FEATURES, found {missing}.")

    biometric_14 = df[df["height_cov"] >= 0.90].copy().reset_index(drop=True)
    return df, biometric_14


def _ari_stability(X_scaled: np.ndarray, k: int, n_seeds: int = 20) -> float:
    base = KMeans(n_clusters=k, n_init=25, random_state=0).fit_predict(X_scaled)
    aris = []
    for seed in range(1, n_seeds):
        cand = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X_scaled)
        aris.append(adjusted_rand_score(base, cand))
    return float(np.mean(aris))


def benchmark_sport_clustering(
    sport_df: pd.DataFrame,
    k_values: tuple[int, ...] = (4, 5, 6, 7),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Benchmark KMeans, GMM, and AgglomerativeClustering across k=4..7."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sport_df[SPORT_CLUSTER_FEATURES].to_numpy(dtype=float))

    rows: list[dict[str, Any]] = []
    best_record: dict[str, Any] = {"score": -1e9}

    for k in k_values:
        # 1. KMeans
        km = KMeans(n_clusters=k, n_init=50, random_state=42)
        labels_km = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels_km))
        ch = float(calinski_harabasz_score(X_scaled, labels_km))
        db = float(davies_bouldin_score(X_scaled, labels_km))
        ari = _ari_stability(X_scaled, k, n_seeds=20)
        rec = {
            "algorithm": "kmeans",
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 2),
            "davies_bouldin": round(db, 4),
            "ari_stability": round(ari, 4),
            "bic": None,
        }
        rows.append(rec)
        # Composite selection balancing silhouette, stability, and balanced cluster sizes (min >= 4 sports)
        min_sz_km = int(np.min(np.bincount(labels_km)))
        comp = sil + 0.10 * ari - 0.03 * db + (0.05 if min_sz_km >= 4 else -0.15)
        if comp > best_record["score"]:
            best_record = {**rec, "score": comp, "labels": labels_km.copy(), "model": km}

        # 2. GMM (diag & full)
        for cov in ("diag", "full"):
            gmm = GaussianMixture(n_components=k, covariance_type=cov, n_init=15, random_state=42, reg_covar=1e-4)
            labels_g = gmm.fit_predict(X_scaled)
            if len(set(labels_g)) < k or min(np.bincount(labels_g)) < 2:
                continue
            sil_g = float(silhouette_score(X_scaled, labels_g))
            ch_g = float(calinski_harabasz_score(X_scaled, labels_g))
            db_g = float(davies_bouldin_score(X_scaled, labels_g))
            rec_g = {
                "algorithm": f"gmm_{cov}",
                "k": k,
                "silhouette": round(sil_g, 4),
                "calinski_harabasz": round(ch_g, 2),
                "davies_bouldin": round(db_g, 4),
                "ari_stability": None,
                "bic": round(float(gmm.bic(X_scaled)), 2),
            }
            rows.append(rec_g)
            min_sz_g = int(np.min(np.bincount(labels_g)))
            comp_g = sil_g - 0.03 * db_g + (0.05 if min_sz_g >= 4 else -0.15)
            if comp_g > best_record["score"]:
                best_record = {**rec_g, "score": comp_g, "labels": labels_g.copy(), "model": gmm}

        # 3. Agglomerative Ward
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels_a = agg.fit_predict(X_scaled)
        sil_a = float(silhouette_score(X_scaled, labels_a))
        ch_a = float(calinski_harabasz_score(X_scaled, labels_a))
        db_a = float(davies_bouldin_score(X_scaled, labels_a))
        rec_a = {
            "algorithm": "agglo_ward",
            "k": k,
            "silhouette": round(sil_a, 4),
            "calinski_harabasz": round(ch_a, 2),
            "davies_bouldin": round(db_a, 4),
            "ari_stability": None,
            "bic": None,
        }
        rows.append(rec_a)
        min_sz_a = int(np.min(np.bincount(labels_a)))
        comp_a = sil_a - 0.03 * db_a + (0.05 if min_sz_a >= 4 else -0.15)
        if comp_a > best_record["score"]:
            best_record = {**rec_a, "score": comp_a, "labels": labels_a.copy(), "model": agg}

    bench_df = pd.DataFrame(rows).sort_values("silhouette", ascending=False).reset_index(drop=True)
    winner = {
        "algorithm": best_record["algorithm"],
        "k": int(best_record["k"]),
        "silhouette": float(best_record["silhouette"]),
        "calinski_harabasz": float(best_record["calinski_harabasz"]),
        "davies_bouldin": float(best_record["davies_bouldin"]),
        "ari_stability": best_record.get("ari_stability"),
        "labels": best_record["labels"],
        "scaler": scaler,
        "X_scaled": X_scaled,
    }
    return bench_df, winner


def assign_archetype_labels(
    sport_df: pd.DataFrame,
    labels: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Deterministically map numeric clusters to memorable Olympic domain archetype names."""
    tmp = sport_df.copy()
    tmp["cluster"] = labels
    centroids = tmp.groupby("cluster")[SPORT_CLUSTER_FEATURES].mean()
    z = (centroids - tmp[SPORT_CLUSTER_FEATURES].mean()) / (tmp[SPORT_CLUSTER_FEATURES].std(ddof=0) + 1e-6)

    palette_defs = [
        ("Arena Team Marathons", "Long-window multi-venue team ball & squad tournaments.", lambda r: r["team_athlete_share"] + 0.7 * r["comp_days_span"] + 0.6 * r["n_venues"]),
        ("Youth & Judged Precision", "Subjective-scoring, artistic, and urban youth disciplines.", lambda r: r["is_judged_sport"] * 1.8 - 0.6 * r["age_mean"]),
        ("Veteran Precision & Tactics", "Higher-age, longevity-driven accuracy, court, and equestrian sports.", lambda r: r["age_mean"] + 0.9 * r["age_std"] + 0.4 * r["migrant_residence_share"]),
        ("Endurance, Combat & Individual", "Individual, combat, water, and track events across broad global fields.", lambda r: r["global_noc_reach"] + 0.5 * r["athletes_per_event"] - 0.4 * r["team_athlete_share"]),
        ("Multi-Event Medal Factories", "High events-per-athlete sports with global delegation reach.", lambda r: r["mean_events_per_athlete"] + 0.4 * r["global_noc_reach"]),
        ("Sprint-Window Outdoor & Speed", "Compact competition schedules across outdoor or specialized venues.", lambda r: -0.7 * r["comp_days_span"] - 0.4 * r["n_venues"] - 0.3 * r["is_judged_sport"]),
        ("Hybrid Global Contests", "Balanced mix of individual depth and global participation.", lambda r: r["female_share"] + r["migrant_residence_share"]),
    ]

    unassigned_clusters = list(centroids.index)
    assigned: dict[int, dict[str, Any]] = {}
    for idx, (name, desc, score_fn) in enumerate(palette_defs):
        if not unassigned_clusters:
            break
        best_c = max(unassigned_clusters, key=lambda c: float(score_fn(z.loc[c])))
        unassigned_clusters.remove(best_c)
        members = sorted(tmp.loc[tmp["cluster"] == best_c, "primary_discipline"].tolist())
        assigned[int(best_c)] = {
            "name": name,
            "description": desc,
            "color": ARCHETYPE_PALETTE[idx % len(ARCHETYPE_PALETTE)],
            "n_sports": len(members),
            "sports": members,
            "avg_age": round(float(centroids.loc[best_c, "age_mean"]), 1),
            "avg_team_pct": round(float(centroids.loc[best_c, "team_athlete_share"] * 100.0), 1),
            "avg_days": round(float(centroids.loc[best_c, "comp_days_span"]), 1),
            "avg_events": round(float(centroids.loc[best_c, "mean_events_per_athlete"]), 2),
            "judged_pct": round(float(centroids.loc[best_c, "is_judged_sport"] * 100.0), 0),
        }
    return assigned


def fit_sport_atlas_bundle(tables: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Fit full Task 2 bundle: 45-sport archetypes, PCA/MDS embeddings, and 11,113-athlete twin matrix."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].copy().reset_index(drop=True)
    cty = src["countries"][["country_code", "total_athletes"]].copy()

    sport_df, biometric_14 = build_sport_feature_matrix(src)
    bench_df, winner = benchmark_sport_clustering(sport_df)
    archetypes = assign_archetype_labels(sport_df, winner["labels"])

    sport_df["cluster"] = winner["labels"].astype(int)
    sport_df["archetype"] = [archetypes[int(c)]["name"] for c in winner["labels"]]
    sport_df["archetype_color"] = [archetypes[int(c)]["color"] for c in winner["labels"]]

    X_scaled = winner["X_scaled"]
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(X_scaled)
    sport_df["pca_x"] = pca_xy[:, 0]
    sport_df["pca_y"] = pca_xy[:, 1]

    mds = MDS(n_components=2, random_state=42, normalized_stress="auto", n_init=4)
    mds_xy = mds.fit_transform(X_scaled)
    sport_df["mds_x"] = mds_xy[:, 0]
    sport_df["mds_y"] = mds_xy[:, 1]

    # Biometric 14-sport subset carries archetype color from full 45-sport solution
    bio_map = sport_df.set_index("primary_discipline")[["archetype", "archetype_color", "cluster"]]
    biometric_14 = biometric_14.merge(bio_map, on="primary_discipline", how="left")

    # Precompute 11,113-athlete Twin Matching arrays (compact float32, < 1.5 MB!)
    ath = ath.merge(cty, on="country_code", how="left")
    ath["total_athletes"] = ath["total_athletes"].fillna(1.0).astype(float)

    age_arr = pd.to_numeric(ath["age"], errors="coerce").fillna(26.0).to_numpy(dtype=np.float32)
    height_arr = pd.to_numeric(ath["height_cm"], errors="coerce").to_numpy(dtype=np.float32)
    gender_num = (ath["gender"].fillna("Male") == "Female").to_numpy(dtype=np.float32)
    num_events_arr = pd.to_numeric(ath["num_events"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
    is_team_arr = ath["is_team_athlete"].fillna(False).astype(bool).to_numpy(dtype=np.float32)
    num_lang_arr = pd.to_numeric(ath["num_languages"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
    is_migrant_arr = ath["is_migrant_residence"].fillna(False).astype(bool).to_numpy(dtype=np.float32)
    log_deleg_arr = np.log1p(np.maximum(ath["total_athletes"].to_numpy(dtype=np.float32), 0.0))

    # Sport PCA coords per athlete for subtle style proximity
    sp_xy = sport_df.set_index("primary_discipline")[["pca_x", "pca_y", "archetype", "archetype_color", "comp_days_span", "global_noc_reach", "age_mean", "team_athlete_share", "mean_events_per_athlete"]]

    athlete_records = pd.DataFrame(
        {
            "code": ath["code"].astype(str),
            "name": ath["name"].astype(str),
            "country_code": ath["country_code"].astype(str),
            "country": ath["country"].astype(str),
            "primary_discipline": ath["primary_discipline"].astype(str),
            "archetype": ath["primary_discipline"].map(sp_xy["archetype"]).fillna("Unknown"),
            "archetype_color": ath["primary_discipline"].map(sp_xy["archetype_color"]).fillna("#64748B"),
            "age": age_arr,
            "height_cm": height_arr,
            "gender": ath["gender"].astype(str),
            "num_events": num_events_arr.astype(int),
            "is_team_athlete": ath["is_team_athlete"].fillna(False).astype(bool),
            "num_languages": num_lang_arr.astype(int),
            "is_medallist": ath["is_medallist"].fillna(False).astype(bool),
            "gold_count": ath["gold_count"].fillna(0).astype(int),
            "silver_count": ath["silver_count"].fillna(0).astype(int),
            "bronze_count": ath["bronze_count"].fillna(0).astype(int),
            "bio_snippet": (
                ath["hobbies"].fillna(ath["philosophy"]).fillna(ath["hero"]).fillna("").astype(str).str.slice(0, 140)
            ),
        }
    )

    # Feature scaling stats for missing-aware distance
    valid_h = height_arr[np.isfinite(height_arr)]
    norm_stats = {
        "age": (float(np.mean(age_arr)), float(np.std(age_arr) + 1e-6)),
        "height_cm": (float(np.mean(valid_h)), float(np.std(valid_h) + 1e-6)),
        "gender": (0.5, 0.5),
        "num_events": (float(np.mean(num_events_arr)), float(np.std(num_events_arr) + 1e-6)),
        "is_team_athlete": (float(np.mean(is_team_arr)), float(np.std(is_team_arr) + 1e-6)),
        "num_languages": (float(np.mean(num_lang_arr)), float(np.std(num_lang_arr) + 1e-6)),
        "is_migrant_residence": (float(np.mean(is_migrant_arr)), float(np.std(is_migrant_arr) + 1e-6)),
        "log_deleg": (float(np.mean(log_deleg_arr)), float(np.std(log_deleg_arr) + 1e-6)),
    }

    twin_matrix = {
        "age": age_arr,
        "height_cm": height_arr,
        "gender": gender_num,
        "num_events": num_events_arr,
        "is_team_athlete": is_team_arr,
        "num_languages": num_lang_arr,
        "is_migrant_residence": is_migrant_arr,
        "log_deleg": log_deleg_arr,
    }

    metadata = {
        "algorithm": winner["algorithm"],
        "k": int(winner["k"]),
        "silhouette": winner["silhouette"],
        "calinski_harabasz": winner["calinski_harabasz"],
        "davies_bouldin": winner["davies_bouldin"],
        "ari_stability": winner["ari_stability"],
        "n_sports": int(len(sport_df)),
        "n_biometric_sports": int(len(biometric_14)),
        "n_athletes_indexed": int(len(athlete_records)),
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "mds_stress": round(float(mds.stress_), 4),
        "cluster_features": SPORT_CLUSTER_FEATURES,
        "archetypes": archetypes,
    }

    return {
        "sport_df": sport_df,
        "biometric_14_df": biometric_14,
        "benchmark_df": bench_df,
        "archetypes": archetypes,
        "pca": pca,
        "pca_loadings": pca.components_.copy(),
        "pca_explained_var": pca.explained_variance_ratio_.copy(),
        "scaler": winner["scaler"],
        "athlete_records": athlete_records,
        "twin_matrix": twin_matrix,
        "norm_stats": norm_stats,
        "metadata": metadata,
    }


class OlympicTwinMatcher:
    """Fast vectorized missing-height-aware Olympic Twin finder & 45-Sport Atlas."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.sport_df: pd.DataFrame = bundle["sport_df"]
        self.biometric_14_df: pd.DataFrame = bundle["biometric_14_df"]
        self.benchmark_df: pd.DataFrame = bundle["benchmark_df"]
        self.archetypes: dict[int, dict[str, Any]] = bundle["archetypes"]
        self.pca_loadings: np.ndarray = bundle["pca_loadings"]
        self.pca_explained_var: np.ndarray = bundle["pca_explained_var"]
        self.athlete_records: pd.DataFrame = bundle["athlete_records"]
        self.twin_matrix: dict[str, np.ndarray] = bundle["twin_matrix"]
        self.norm_stats: dict[str, tuple[float, float]] = bundle["norm_stats"]
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_CLUSTER_BUNDLE) -> "OlympicTwinMatcher":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def _radar_normalize(self, age: float, height: float | None, num_events: float, is_team: float, num_langs: float, n_nocs_reach: float = 0.5) -> list[float]:
        return [
            float(np.clip((age - 15.0) / 30.0, 0.05, 1.0)),
            float(np.clip(((height if height and np.isfinite(height) else 175.0) - 150.0) / 55.0, 0.05, 1.0)),
            float(np.clip(num_events / 6.0, 0.08, 1.0)),
            float(np.clip(is_team, 0.08, 1.0)),
            float(np.clip(num_langs / 5.0, 0.10, 1.0)),
            float(np.clip(n_nocs_reach, 0.08, 1.0)),
        ]

    def find_twins(self, user_profile: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        """Find top-K real Paris 2024 Olympians matching a user profile (handles missing height!)."""
        u_age = float(user_profile.get("age", 25.0))
        raw_h = user_profile.get("height_cm", None)
        has_u_h = raw_h is not None and not (isinstance(raw_h, float) and np.isnan(raw_h)) and float(raw_h or 0) > 0
        u_h = float(raw_h) if has_u_h else np.nan
        u_gender = 1.0 if str(user_profile.get("gender", "Female")).lower().startswith("f") else 0.0
        u_events = float(user_profile.get("num_events", 1) or 1)
        u_team = 1.0 if bool(user_profile.get("is_team_athlete", False)) else 0.0
        u_langs = float(user_profile.get("num_languages", 2) or 1)
        u_mig = 1.0 if str(user_profile.get("is_migrant_residence", "No")).lower() in ("true", "yes", "1") else 0.0

        tm = self.twin_matrix
        ns = self.norm_stats
        n = len(tm["age"])

        weights = {
            "age": 1.8,
            "height_cm": 1.5,
            "gender": 1.6,
            "num_events": 1.3,
            "is_team_athlete": 1.7,
            "num_languages": 0.7,
            "is_migrant_residence": 0.5,
        }

        sq_sum = np.zeros(n, dtype=np.float64)
        w_sum = np.zeros(n, dtype=np.float64)

        def _add(key: str, u_val: float, mask: np.ndarray | None = None) -> None:
            nonlocal sq_sum, w_sum
            mu, sd = ns[key]
            arr = tm[key]
            diff = (arr - u_val) / sd
            w = weights[key]
            if mask is not None:
                valid = mask & np.isfinite(diff)
                sq_sum[valid] += w * (diff[valid] ** 2)
                w_sum[valid] += w
            else:
                sq_sum += w * (diff ** 2)
                w_sum += w

        _add("age", u_age)
        if has_u_h:
            _add("height_cm", u_h, mask=np.isfinite(tm["height_cm"]))
        _add("gender", u_gender)
        _add("num_events", u_events)
        _add("is_team_athlete", u_team)
        _add("num_languages", u_langs)
        _add("is_migrant_residence", u_mig)

        dist = np.sqrt(sq_sum / np.maximum(w_sum, 1e-6))
        exclude_code = str(user_profile.get("exclude_code", "") or "")
        if exclude_code:
            dist[self.athlete_records["code"].to_numpy() == exclude_code] = 1e9

        order = np.argsort(dist)[: max(top_k, 10)]
        top_twins: list[dict[str, Any]] = []
        sport_scores: dict[str, list[float]] = {}

        for idx in order:
            r = self.athlete_records.iloc[int(idx)]
            sim = float(np.exp(-0.55 * float(dist[int(idx)])) * 100.0)
            sp = str(r["primary_discipline"])
            sport_scores.setdefault(sp, []).append(sim)
            if len(top_twins) < top_k:
                g, s, b = int(r["gold_count"]), int(r["silver_count"]), int(r["bronze_count"])
                med_str = f"{g}G {s}S {b}B" if (g + s + b) > 0 else "No medal"
                top_twins.append(
                    {
                        "code": str(r["code"]),
                        "name": str(r["name"]),
                        "country_code": str(r["country_code"]),
                        "country": str(r["country"]),
                        "primary_discipline": sp,
                        "archetype": str(r["archetype"]),
                        "archetype_color": str(r["archetype_color"]),
                        "similarity_pct": round(sim, 1),
                        "age": round(float(r["age"]), 1),
                        "height_cm": None if not np.isfinite(r["height_cm"]) else round(float(r["height_cm"]), 0),
                        "gender": str(r["gender"]),
                        "num_events": int(r["num_events"]),
                        "is_team_athlete": bool(r["is_team_athlete"]),
                        "num_languages": int(r["num_languages"]),
                        "is_medallist": bool(r["is_medallist"]),
                        "medals_str": med_str,
                        "bio_snippet": str(r["bio_snippet"]),
                    }
                )

        # Recommend top 3 sports from nearest 50 athletes
        order50 = np.argsort(dist)[:50]
        sp_counts: dict[str, float] = {}
        for idx in order50:
            sp = str(self.athlete_records.iloc[int(idx)]["primary_discipline"])
            sp_counts[sp] = sp_counts.get(sp, 0.0) + float(np.exp(-0.55 * float(dist[int(idx)])))
        rec_sports = sorted(sp_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        recommended_sports = []
        sp_lookup = self.sport_df.set_index("primary_discipline")
        for sp_name, score in rec_sports:
            srow = sp_lookup.loc[sp_name]
            recommended_sports.append(
                {
                    "sport": sp_name,
                    "archetype": str(srow["archetype"]),
                    "color": str(srow["archetype_color"]),
                    "affinity": round(score / max(sum(v for _, v in rec_sports), 1e-6) * 100.0, 1),
                }
            )

        best_twin = top_twins[0]
        best_sp = sp_lookup.loc[best_twin["primary_discipline"]]
        user_xy = (float(best_sp["pca_x"]), float(best_sp["pca_y"]))

        radar_axes = ["Age Profile", "Height", "Event Load", "Team Format", "Languages", "Global Reach"]
        radar_user = self._radar_normalize(
            u_age, u_h if has_u_h else best_twin["height_cm"], u_events, u_team, u_langs, float(best_sp["global_noc_reach"])
        )
        radar_twin = self._radar_normalize(
            best_twin["age"],
            best_twin["height_cm"],
            best_twin["num_events"],
            1.0 if best_twin["is_team_athlete"] else 0.0,
            best_twin["num_languages"],
            float(best_sp["global_noc_reach"]),
        )
        radar_med = self._radar_normalize(
            float(best_sp["age_mean"]),
            float(best_sp["height_mean"]) if pd.notna(best_sp["height_mean"]) else 175.0,
            float(best_sp["mean_events_per_athlete"]),
            float(best_sp["team_athlete_share"]),
            2.0,
            float(best_sp["global_noc_reach"]),
        )

        return {
            "top_twins": top_twins,
            "recommended_sports": recommended_sports,
            "user_pca_xy": user_xy,
            "highlight_sport": best_twin["primary_discipline"],
            "height_used": bool(has_u_h),
            "radar_axes": radar_axes,
            "radar_user": radar_user,
            "radar_twin": radar_twin,
            "radar_sport_median": radar_med,
        }

    def plot_sport_atlas_plotly(
        self,
        view_mode: str = "pca",
        user_xy: tuple[float, float] | None = None,
        highlight_sport: str | None = None,
    ) -> go.Figure:
        """Interactive editorial 45-sport archetype atlas (PCA biplot / MDS / 14 biometric)."""
        fig = go.Figure()

        if view_mode == "biometric":
            df = self.biometric_14_df.copy()
            x_col, y_col = "age_mean", "height_mean"
            x_title = "Mean Athlete Age (yrs)"
            y_title = "Mean Athlete Height (cm · ≥90% coverage)"
        elif view_mode == "mds":
            df = self.sport_df.copy()
            x_col, y_col = "mds_x", "mds_y"
            x_title = "MDS Dimension 1 (Distance-Preserving)"
            y_title = "MDS Dimension 2"
        else:
            df = self.sport_df.copy()
            x_col, y_col = "pca_x", "pca_y"
            v1 = self.pca_explained_var[0] * 100.0
            v2 = self.pca_explained_var[1] * 100.0
            x_title = f"PC1 ({v1:.1f}% variance)"
            y_title = f"PC2 ({v2:.1f}% variance)"

        # Soft convex-hull polygons per archetype in PCA / MDS view
        for arch_info in self.archetypes.values():
            arch_name = arch_info["name"]
            color = arch_info["color"]
            sub = df[df["archetype"] == arch_name]
            if sub.empty:
                continue
            pts = sub[[x_col, y_col]].to_numpy(dtype=float)
            if len(pts) >= 3 and view_mode != "biometric":
                try:
                    hull = ConvexHull(pts)
                    hx = np.append(pts[hull.vertices, 0], pts[hull.vertices[0], 0])
                    hy = np.append(pts[hull.vertices, 1], pts[hull.vertices[0], 1])
                    fig.add_trace(
                        go.Scatter(
                            x=hx,
                            y=hy,
                            fill="toself",
                            fillcolor=color,
                            opacity=0.09,
                            line=dict(color=color, width=1.0),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                except Exception:
                    pass

            sizes = np.clip(np.sqrt(sub["n_athletes"].to_numpy(dtype=float)) * 1.45, 11, 34)
            line_w = [2.6 if s == highlight_sport else 1.2 for s in sub["primary_discipline"]]
            line_c = ["#0F172A" if s == highlight_sport else "#FFFFFF" for s in sub["primary_discipline"]]

            label_whitelist = {
                "Basketball", "Football", "Handball", "Water Polo", "Rugby Sevens",
                "Artistic Gymnastics", "Rhythmic Gymnastics", "Artistic Swimming",
                "Breaking", "Skateboarding", "Boxing", "Diving", "Beach Volleyball",
                "Equestrian", "Golf", "Shooting", "Tennis", "Cycling Road",
                "Athletics", "Swimming", "Judo", "Rowing", "Sailing", "Weightlifting",
                "Surfing", "Sport Climbing", "Fencing", "Wrestling", "Taekwondo",
            }
            text_labels = [
                (s if len(s) <= 15 else s[:13] + "…") if (s in label_whitelist or s == highlight_sport) else ""
                for s in sub["primary_discipline"]
            ]
            fig.add_trace(
                go.Scatter(
                    x=sub[x_col],
                    y=sub[y_col],
                    mode="markers+text",
                    name=arch_name,
                    marker=dict(size=sizes, color=color, line=dict(width=line_w, color=line_c), opacity=0.90),
                    text=text_labels,
                    textposition="top center",
                    textfont=dict(size=8.6, color="#334155", family=PLOTLY_FONT_FAMILY),
                    customdata=np.stack(
                        [
                            sub["primary_discipline"],
                            sub["n_athletes"],
                            sub["age_mean"].round(1),
                            (sub["team_athlete_share"] * 100.0).round(0),
                            sub["comp_days_span"].astype(int),
                            sub["top_athlete"].fillna(""),
                        ],
                        axis=1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"Archetype: {arch_name}<br>"
                        "Athletes: %{customdata[1]:,} · Avg age: %{customdata[2]}y<br>"
                        "Team share: %{customdata[3]}% · Window: %{customdata[4]}d<br>"
                        "Star: %{customdata[5]}<extra></extra>"
                    ),
                )
            )

        # PCA loading arrows (top 5 strongest loadings)
        if view_mode == "pca":
            lx, ly = self.pca_loadings[0], self.pca_loadings[1]
            mags = np.sqrt(lx ** 2 + ly ** 2)
            top_idx = np.argsort(-mags)[:5]
            scale_f = 3.2
            for fi in top_idx:
                fname = FEATURE_SHORT_LABELS.get(SPORT_CLUSTER_FEATURES[int(fi)], SPORT_CLUSTER_FEATURES[int(fi)])
                fig.add_annotation(
                    x=float(lx[fi] * scale_f),
                    y=float(ly[fi] * scale_f),
                    ax=0,
                    ay=0,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=0.9,
                    arrowwidth=1.0,
                    arrowcolor="rgba(100,116,139,0.5)",
                )
                fig.add_annotation(
                    x=float(lx[fi] * scale_f * 1.13),
                    y=float(ly[fi] * scale_f * 1.13),
                    text=f"<i>{fname}</i>",
                    showarrow=False,
                    font=dict(size=8.5, color="#64748B", family=PLOTLY_FONT_FAMILY),
                )

        if user_xy is not None and view_mode == "pca":
            fig.add_trace(
                go.Scatter(
                    x=[user_xy[0]],
                    y=[user_xy[1]],
                    mode="markers+text",
                    name="Your Match",
                    marker=dict(symbol="star", size=18, color="#C59B27", line=dict(width=1.8, color="#0F172A")),
                    text=["YOU"],
                    textposition="bottom center",
                    textfont=dict(size=9.5, color="#85630D", family=PLOTLY_FONT_FAMILY),
                    hovertemplate="Your closest Olympic Twin's sport zone<extra></extra>",
                )
            )

        apply_editorial_layout(
            fig,
            height=390,
            margin=dict(l=46, r=20, t=34, b=42),
            xaxis=dict(title=x_title, gridcolor="#EDF2F7", zeroline=True, zerolinecolor="#CBD5E1"),
            yaxis=dict(title=y_title, gridcolor="#EDF2F7", zeroline=True, zerolinecolor="#CBD5E1"),
            show_top_legend=True,
            legend=dict(font=dict(size=9.5, color="#334155"), orientation="h", y=1.03, x=0.5, xanchor="center"),
        )
        return fig

    def plot_twin_radar_plotly(self, match_result: dict[str, Any]) -> go.Figure:
        """6-axis normalized radar comparing You (Teal), #1 Twin (Gold), and Sport Median."""
        axes = list(match_result["radar_axes"]) + [match_result["radar_axes"][0]]
        u_vals = list(match_result["radar_user"]) + [match_result["radar_user"][0]]
        t_vals = list(match_result["radar_twin"]) + [match_result["radar_twin"][0]]
        m_vals = list(match_result["radar_sport_median"]) + [match_result["radar_sport_median"][0]]
        twin = match_result["top_twins"][0]

        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=m_vals,
                theta=axes,
                name=f"{twin['primary_discipline']} Avg",
                line=dict(color="#64748B", width=1.6, dash="dash"),
                fill="none",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=t_vals,
                theta=axes,
                name=f"Twin: {twin['name'][:18]}",
                line=dict(color="#C59B27", width=2.2),
                fill="toself",
                fillcolor="rgba(197,155,39,0.14)",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=u_vals,
                theta=axes,
                name="Your Profile",
                line=dict(color="#0F5C6E", width=2.4),
                fill="toself",
                fillcolor="rgba(15,92,110,0.16)",
            )
        )
        apply_editorial_layout(
            fig,
            height=330,
            margin=dict(l=38, r=38, t=34, b=24),
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 1.05], showticklabels=False, gridcolor="#E2E8F0"),
                angularaxis=dict(gridcolor="#E2E8F0", tickfont=dict(size=10, color="#334155")),
            ),
            show_top_legend=True,
            legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center", font=dict(size=9.5)),
        )
        return fig
