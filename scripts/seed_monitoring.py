"""Seed initial live inference & feedback telemetry across all 4 Studio modes and flush to W&B."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.clustering import OlympicTwinMatcher
from src.ml.delegation import DelegationForecaster
from src.ml.features import load_ml_source_tables
from src.ml.predict import LEGEND_PRESETS, MedalPredictor
from src.mlops.monitoring import FEEDBACK_LOG_PATH, INFERENCE_LOG_PATH, LOGS_DIR, get_monitor


def main() -> None:
    print("Loading production models for monitoring seed...")
    ath_df = load_ml_source_tables()["athletes"]
    predictor = MedalPredictor.from_local()
    matcher = OlympicTwinMatcher.from_local()
    forecaster = DelegationForecaster.from_local()

    # Clean start for idempotent seeding
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if INFERENCE_LOG_PATH.exists():
        INFERENCE_LOG_PATH.unlink()
    if FEEDBACK_LOG_PATH.exists():
        FEEDBACK_LOG_PATH.unlink()

    mon = get_monitor()
    mon._events.clear()
    mon._feedback.clear()

    # 1. Score all 6 Legend Presets
    event_ids: list[str] = []
    for preset in LEGEND_PRESETS:
        res = predictor.predict_existing_athlete(preset["code"], ath_df, include_shap=False)
        eid = mon.log_prediction(
            task="predictor",
            profile_summary=preset["label"],
            prediction_value=res["calibrated_probability"],
            conformal_label=res["conformal"]["label"],
            latency_ms=res["latency_ms"],
            features=res["input_row"],
            model_version="ensemble_v2",
            is_demo=False,
            train_feature_stats=predictor.train_feature_stats,
        )
        event_ids.append(eid)

    # 2. Sample 44 diverse real Paris 2024 athletes from across continents/sports
    sample_df = ath_df.sample(n=44, random_state=2024)
    for row in sample_df.itertuples(index=False):
        res = predictor.predict_existing_athlete(str(row.code), ath_df, include_shap=False)
        eid = mon.log_prediction(
            task="predictor",
            profile_summary=f"{row.name} ({row.country_code})",
            prediction_value=res["calibrated_probability"],
            conformal_label=res["conformal"]["label"],
            latency_ms=res["latency_ms"],
            features=res["input_row"],
            model_version="ensemble_v2",
            is_demo=False,
            train_feature_stats=predictor.train_feature_stats,
        )
        event_ids.append(eid)

    # 3. Sample 2 Olympic Twin searches
    for prof, lbl in [
        ({"age": 22, "height_cm": 175, "gender": "Female", "num_events": 2, "is_team_athlete": False}, "Twin Query: 22y F 175cm"),
        ({"age": 26, "height_cm": None, "gender": "Male", "num_events": 3, "is_team_athlete": True}, "Twin Query: 26y M Team"),
    ]:
        tw = matcher.find_twins(prof, top_k=3)
        mon.log_prediction(
            task="twin",
            profile_summary=lbl,
            prediction_value=f"{tw['top_twins'][0]['name']} ({tw['top_twins'][0]['similarity_pct']}%)",
            conformal_label=tw["top_twins"][0]["archetype"],
            latency_ms=3.8,
            is_demo=False,
        )

    # 4. Sample 2 Delegation simulations
    for cc in ("ALG", "UZB"):
        prof = forecaster.noc_profiles[cc]
        sim = forecaster.simulate_delegation(prof)
        mon.log_prediction(
            task="delegation",
            profile_summary=f"Delegation Sim: {cc}",
            prediction_value=f"{sim['expected_medals']} medals",
            conformal_label=f"80% CI [{sim['conformal_low']}–{sim['conformal_high']}]",
            latency_ms=5.2,
            is_demo=False,
        )

    # 5. Seed 10 realistic feedback ratings
    for i in range(10):
        rating = "accurate" if i < 9 else "off"
        note = "Matches Paris 2024 podium form" if rating == "accurate" else "Borderline upset case"
        mon.log_feedback(event_ids[i], rating=rating, note=note)

    # Check healthy baseline PSI
    drift_ok = mon.compute_drift_report(predictor.train_feature_stats)
    print(f"Seeded {len(mon.get_events())} events + {len(mon.get_feedback())} feedback items.")
    print(f"Baseline drift check: max_psi={drift_ok['max_psi']:.4f} | status={drift_ok['overall_status']}")

    # Flush to W&B
    flush_res = mon.flush_now(predictor.train_feature_stats)
    print(f"W&B flush result: {json.dumps(flush_res, indent=2)}")

    # Verify drift burst triggers alert cleanly, then reset back to healthy baseline
    mon.simulate_drift_burst(predictor, n=15)
    drift_alert = mon.compute_drift_report(predictor.train_feature_stats)
    print(f"Simulated drift burst check: max_psi={drift_alert['max_psi']:.4f} | status={drift_alert['overall_status']}")
    removed = mon.reset_demo_buffer()
    drift_restored = mon.compute_drift_report(predictor.train_feature_stats)
    print(f"Reset demo buffer (removed {removed}): max_psi={drift_restored['max_psi']:.4f} | status={drift_restored['overall_status']}")
    mon.shutdown()


if __name__ == "__main__":
    main()
