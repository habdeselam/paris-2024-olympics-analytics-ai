"""Task 2 training script: 45-sport archetype clustering, benchmark, Twin index & W&B logging."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.clustering import OlympicTwinMatcher, fit_sport_atlas_bundle
from src.ui.chart_theme import configure_matplotlib_theme

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"


def _save_benchmark_png(bench_df: Any, out_path: Path) -> Path:
    configure_matplotlib_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=160)
    for algo, grp in bench_df.groupby("algorithm"):
        g = grp.sort_values("k")
        ax.plot(g["k"], g["silhouette"], marker="o", lw=2.0, label=algo)
    ax.set_title("Task 2: 45-Sport Clustering Silhouette Score across Algorithms & k", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score (higher is better)")
    ax.set_xticks(sorted(bench_df["k"].unique()))
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--dataset-artifact", default="paris-2024-clean-dataset:v3-step1-final")
    args = parser.parse_args()

    print("Building 45-sport 100%-coverage feature matrix & benchmarking clustering algorithms...")
    bundle = fit_sport_atlas_bundle()
    meta = bundle["metadata"]
    bench_df = bundle["benchmark_df"]
    sport_df = bundle["sport_df"]

    print(
        f"Winner: {meta['algorithm']} (k={meta['k']}) | "
        f"Silhouette={meta['silhouette']:.4f} | CH={meta['calinski_harabasz']:.1f} | "
        f"DB={meta['davies_bouldin']:.4f} | ARI={meta['ari_stability']}"
    )
    print(f"PCA explained variance: {meta['pca_explained_variance']} | Indexed athletes: {meta['n_athletes_indexed']:,}")
    for cid, info in meta["archetypes"].items():
        print(f"  Cluster {cid} — {info['name']} ({info['n_sports']} sports): {info['sports'][:5]}...")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "sport_archetypes.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved Task 2 bundle -> {bundle_path} ({bundle_mb:.2f} MB)")

    sil_png = _save_benchmark_png(bench_df, REPORTS_DIR / "t2_silhouette_profile.png")
    meta["benchmark_rows"] = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        for rec in bench_df.head(16).to_dict(orient="records")
    ]

    if args.log_wandb:
        import wandb

        from src.mlops.wandb_registry import (
            init_named_run,
            log_plotly_html,
            register_model_artifact,
            use_named_dataset_artifact,
        )

        # Log concise top candidate runs (best per algorithm) for clean W&B UI comparison
        for algo in sorted(bench_df["algorithm"].unique()):
            best_row = bench_df[bench_df["algorithm"] == algo].sort_values("silhouette", ascending=False).iloc[0]
            r = init_named_run(
                name=f"t2-cluster-{algo}-k{int(best_row['k'])}",
                job_type="clustering-eval",
                group="step3-t2-sport-clustering",
                tags=["step3", "task2", "clustering", algo, "paris-2024"],
                config={"algorithm": algo, "k": int(best_row["k"]), "n_sports": 45, "n_features": 12},
                notes=f"Best {algo} configuration on 45-sport 100%-coverage pre-Games matrix.",
            )
            try:
                use_named_dataset_artifact(r, args.dataset_artifact)
                r.log(
                    {
                        "cluster/silhouette": float(best_row["silhouette"]),
                        "cluster/calinski_harabasz": float(best_row["calinski_harabasz"]),
                        "cluster/davies_bouldin": float(best_row["davies_bouldin"]),
                        "cluster/k": int(best_row["k"]),
                    }
                )
            finally:
                r.finish()

        # Promotion run
        run = init_named_run(
            name="t2-promote-sport-atlas-v1",
            job_type="model-promotion",
            group="step3-t2-sport-clustering",
            tags=["step3", "task2", "promotion", "clustering", "twin-matcher", "paris-2024"],
            config=meta,
            notes="Task 2 promoted 45-sport archetype atlas + 11,113-athlete missing-height-safe Olympic Twin index.",
        )
        try:
            use_named_dataset_artifact(run, args.dataset_artifact)
            b_table = wandb.Table(columns=["algorithm", "k", "silhouette", "calinski_harabasz", "davies_bouldin", "ari_stability", "bic"])
            for row in bench_df.itertuples(index=False):
                b_table.add_data(row.algorithm, int(row.k), row.silhouette, row.calinski_harabasz, row.davies_bouldin, row.ari_stability, row.bic)

            a_table = wandb.Table(columns=["cluster_id", "archetype", "n_sports", "avg_age", "avg_team_pct", "avg_days", "sports"])
            for cid, info in meta["archetypes"].items():
                a_table.add_data(cid, info["name"], info["n_sports"], info["avg_age"], info["avg_team_pct"], info["avg_days"], ", ".join(info["sports"]))

            s_table = wandb.Table(columns=["sport", "archetype", "n_athletes", "age_mean", "team_share", "comp_days", "pca_x", "pca_y", "top_athlete"])
            for row in sport_df.itertuples(index=False):
                s_table.add_data(
                    row.primary_discipline,
                    row.archetype,
                    int(row.n_athletes),
                    round(float(row.age_mean), 2),
                    round(float(row.team_athlete_share), 3),
                    int(row.comp_days_span),
                    round(float(row.pca_x), 4),
                    round(float(row.pca_y), 4),
                    str(row.top_athlete),
                )

            run.log(
                {
                    "cluster/best_silhouette": meta["silhouette"],
                    "cluster/best_calinski_harabasz": meta["calinski_harabasz"],
                    "cluster/best_davies_bouldin": meta["davies_bouldin"],
                    "cluster/best_k": meta["k"],
                    "eval/t2_clustering_benchmark": b_table,
                    "eval/t2_archetype_centroids": a_table,
                    "eval/t2_45_sport_assignments": s_table,
                    "eval/t2_silhouette_profile": wandb.Image(str(sil_png)),
                    "model/bundle_size_mb": round(bundle_mb, 3),
                }
            )
            matcher = OlympicTwinMatcher(bundle)
            atlas_fig = matcher.plot_sport_atlas_plotly(view_mode="pca")
            log_plotly_html(run, "eval/t2_sport_atlas_pca", atlas_fig)

            aliases = ["production", "latest", "v1-final"]
            art, reg_path = register_model_artifact(
                run=run,
                artifact_name="sport-archetype-clusterer",
                model_path=bundle_path,
                metadata={
                    "algorithm": meta["algorithm"],
                    "k": meta["k"],
                    "silhouette": meta["silhouette"],
                    "n_sports": 45,
                    "n_athletes_indexed": meta["n_athletes_indexed"],
                    "dataset_artifact": args.dataset_artifact,
                },
                description="45-sport archetype clustering + 11,113-athlete missing-height-safe Olympic Twin matcher.",
                aliases=aliases,
                registry_collection="sport-archetype-atlas",
            )
            meta["wandb_promotion_run_url"] = str(run.url)
            meta["wandb_model_artifact"] = f"{art.name} (aliases: {', '.join(aliases)})"
            meta["wandb_registry_path"] = reg_path
            print(f"W&B Task 2 URL: {run.url} | Artifact: {art.name}")
        finally:
            run.finish()

    meta_path = MODELS_DIR / "clustering_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
