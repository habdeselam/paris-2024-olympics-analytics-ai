"""Comprehensive automated tests for Paris 2024 multi-task ML suite, monitoring & Gradio app."""

import unittest
from pathlib import Path

from src.config import ROOT_DIR
from src.ml.clustering import SPORT_CLUSTER_FEATURES, OlympicTwinMatcher, build_sport_feature_matrix
from src.ml.counterfactual import IMMUTABLE_FEATURES, generate_counterfactuals
from src.ml.delegation import DelegationForecaster, build_delegation_dataset
from src.ml.features import (
    EXCLUDED_LEAKAGE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    load_ml_source_tables,
)
from src.ml.models import predict_conformal_set
from src.ml.predict import LEGEND_PRESETS, MedalPredictor
from src.mlops.monitoring import LiveInferenceMonitor
from src.mlops.wandb_registry import require_non_empty, require_non_empty_list


class TestZeroLeakageContracts(unittest.TestCase):
    def test_task1_raw_features_exclude_leakage_columns(self):
        overlap = set(RAW_FEATURE_COLUMNS) & set(EXCLUDED_LEAKAGE_COLUMNS)
        self.assertEqual(overlap, set(), f"Leakage columns leaked into RAW_FEATURE_COLUMNS: {overlap}")

    def test_task3_delegation_features_exclude_medals(self):
        X, y, meta = build_delegation_dataset()
        self.assertEqual(len(X), 206)
        self.assertEqual(len(y), 206)
        forbidden = {"gold", "silver", "bronze", "total_medals", "medal_rank", "medals_per_athlete", "athletes_per_medal"}
        self.assertEqual(set(X.columns) & forbidden, set())
        self.assertEqual(int(meta["actual_medals"].sum()), 1044)


class TestTask1EnsembleAndCounterfactuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ath_df = load_ml_source_tables()["athletes"]
        cls.predictor = MedalPredictor.from_local()

    def test_bundle_size_compact(self):
        bundle_path = ROOT_DIR / "models" / "athlete_medal_model.joblib"
        self.assertTrue(bundle_path.exists())
        size_mb = bundle_path.stat().st_size / (1024 * 1024)
        self.assertLess(size_mb, 15.0)

    def test_all_legend_presets_score_and_shap_additive(self):
        for preset in LEGEND_PRESETS:
            res = self.predictor.predict_existing_athlete(preset["code"], self.ath_df, include_shap=True, top_k=10)
            self.assertGreaterEqual(res["calibrated_probability"], 0.0)
            self.assertLessEqual(res["calibrated_probability"], 1.0)
            self.assertIn(res["conformal"]["tier"], ("medallist", "uncertain", "non_medallist"))
            self.assertLess(res["shap"]["additivity_error"], 1e-3, f"SHAP failed for {preset['label']}")
            fig = self.predictor.build_local_shap_figure(res, top_k=10)
            self.assertGreater(len(fig.data), 0)

    def test_imane_khelif_exact_code(self):
        u_in, meta = self.predictor.extract_athlete_inputs("1540353", self.ath_df)
        self.assertIn("IMANE", meta["name"].upper())
        self.assertEqual(meta["country_code"], "ALG")
        self.assertTrue(meta["actual_is_medallist"])

    def test_counterfactuals_respect_immutable_features(self):
        u_in, _ = self.predictor.extract_athlete_inputs("1540353", self.ath_df)
        base = self.predictor.predict_athlete(u_in, include_shap=False)["calibrated_probability"]
        cf = generate_counterfactuals(self.predictor, u_in, base, top_k=3)
        self.assertGreater(len(cf["levers"]), 0)
        for lv in cf["levers"]:
            self.assertEqual(set(lv["patch"].keys()) & set(IMMUTABLE_FEATURES), set())
        self.assertEqual(len(cf["age_curve"]), 9)

    def test_head_to_head_duel_chart(self):
        ua, ma = self.predictor.extract_athlete_inputs("1545688", self.ath_df)
        ub, mb = self.predictor.extract_athlete_inputs("1959861", self.ath_df)
        duel = self.predictor.predict_duel(ua, ub, ma["name"], mb["name"], top_k=10)
        self.assertGreater(len(duel["duel_shap_fig"].data), 0)
        self.assertIn("edge_pp_a_minus_b", duel)

    def test_conformal_set_helper(self):
        cfg = {"q0_max_prob_non_medal": 0.40, "q1_max_nonconf_medal": 0.80}
        self.assertEqual(predict_conformal_set(0.10, cfg)["tier"], "non_medallist")
        self.assertEqual(predict_conformal_set(0.30, cfg)["tier"], "uncertain")
        self.assertEqual(predict_conformal_set(0.75, cfg)["tier"], "medallist")


class TestTask2SportAtlasAndTwins(unittest.TestCase):
    def test_45_sports_zero_nan_matrix(self):
        s45, bio14 = build_sport_feature_matrix()
        self.assertEqual(len(s45), 45)
        self.assertEqual(int(s45[SPORT_CLUSTER_FEATURES].isna().sum().sum()), 0)
        self.assertGreaterEqual(len(bio14), 12)

    def test_twin_matcher_handles_missing_height(self):
        matcher = OlympicTwinMatcher.from_local()
        res_h = matcher.find_twins({"age": 24, "height_cm": 178, "gender": "Female", "num_events": 2, "is_team_athlete": False})
        res_no_h = matcher.find_twins({"age": 24, "height_cm": None, "gender": "Female", "num_events": 2, "is_team_athlete": False})
        self.assertEqual(len(res_h["top_twins"]), 5)
        self.assertEqual(len(res_no_h["top_twins"]), 5)
        self.assertTrue(res_h["height_used"])
        self.assertFalse(res_no_h["height_used"])
        self.assertGreater(len(matcher.plot_sport_atlas_plotly("pca").data), 0)
        self.assertGreater(len(matcher.plot_twin_radar_plotly(res_h).data), 0)


class TestTask3DelegationForecaster(unittest.TestCase):
    def test_delegation_simulation_and_overperformance(self):
        fc = DelegationForecaster.from_local()
        self.assertEqual(len(fc.overperformance_df), 206)
        self.assertGreater(float(fc.metadata["metrics_oof"]["spearman_rho"]), 0.80)
        sim = fc.simulate_delegation(fc.noc_profiles["ALG"])
        self.assertGreaterEqual(sim["expected_medals"], 0.0)
        self.assertLessEqual(sim["conformal_low"], sim["conformal_high"])
        self.assertGreater(len(sim["sensitivities"]), 0)
        self.assertGreater(len(fc.plot_overperformance_scatter("all", "ALG").data), 0)
        self.assertGreater(len(fc.plot_sensitivity_bar(sim).data), 0)


class TestMLOpsAndRegistryGuards(unittest.TestCase):
    def test_wandb_naming_guards_reject_empty(self):
        with self.assertRaises(ValueError):
            require_non_empty("   ", "name")
        with self.assertRaises(ValueError):
            require_non_empty_list([], "tags")

    def test_drift_detection_normal_vs_burst(self):
        import src.mlops.monitoring as mon_mod

        pred = MedalPredictor.from_local()
        orig_log = mon_mod.INFERENCE_LOG_PATH
        orig_fb = mon_mod.FEEDBACK_LOG_PATH
        tmp_log = ROOT_DIR / "logs" / "_test_inf.jsonl"
        tmp_fb = ROOT_DIR / "logs" / "_test_fb.jsonl"
        try:
            mon_mod.INFERENCE_LOG_PATH = tmp_log
            mon_mod.FEEDBACK_LOG_PATH = tmp_fb
            mon = LiveInferenceMonitor(max_memory=100, flush_every=999)
            mon._events.clear()
            mon._feedback.clear()
            mon._ensure_wandb_run = lambda: False

            ath_all = load_ml_source_tables()["athletes"]
            ath_df = ath_all.sample(n=25, random_state=1)
            for row in ath_df.itertuples(index=False):
                r = pred.predict_existing_athlete(str(row.code), ath_all, include_shap=False)
                mon.log_prediction("predictor", row.name, r["calibrated_probability"], r["conformal"]["label"], r["latency_ms"], r["input_row"], is_demo=False)
            ok_drift = mon.compute_drift_report(pred.train_feature_stats)
            self.assertEqual(ok_drift["n_queries"], 25)

            mon.simulate_drift_burst(pred, n=25)
            hi_drift = mon.compute_drift_report(pred.train_feature_stats)
            self.assertGreaterEqual(hi_drift["max_psi"], 0.25)

            mon.reset_demo_buffer()
            self.assertEqual(len(mon.get_events()), 25)
            mon.shutdown()
        finally:
            mon_mod.INFERENCE_LOG_PATH = orig_log
            mon_mod.FEEDBACK_LOG_PATH = orig_fb
            if tmp_log.exists():
                tmp_log.unlink()
            if tmp_fb.exists():
                tmp_fb.unlink()


class TestUIRegressionsAndQuality(unittest.TestCase):
    def test_top_countries_resort_between_gold_and_total(self):
        from src.analytics.filters import DEFAULT_FILTER_KEY, get_filtered_datasets
        from src.analytics.overview import plot_top_countries_medals

        filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
        fig_gold = plot_top_countries_medals(filtered, top_n=10, sort_by="olympic")
        fig_tot = plot_top_countries_medals(filtered, top_n=10, sort_by="total")
        arr_gold = list(fig_gold.layout.yaxis.categoryarray)
        arr_tot = list(fig_tot.layout.yaxis.categoryarray)
        self.assertEqual(len(arr_gold), 10)
        self.assertNotEqual(arr_gold, arr_tot)

    def test_cumulative_medal_pace_monotonic(self):
        from src.analytics.filters import DEFAULT_FILTER_KEY, get_filtered_datasets
        from src.analytics.overview import plot_daily_medals_or_format

        filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
        fig = plot_daily_medals_or_format(filtered, mode="cumulative")
        total_trace = [t for t in fig.data if t.name == "Total"][0]
        ys = list(total_trace.y)
        self.assertGreater(len(ys), 5)
        self.assertTrue(all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1)))

    def test_final_b_never_tagged_gold(self):
        from src.analytics.filters import DEFAULT_FILTER_KEY, get_filtered_datasets
        from src.analytics.sports import _is_true_medal_final, render_results_table_html

        self.assertFalse(_is_true_medal_final("Final B"))
        self.assertFalse(_is_true_medal_final("Classification 5th-8th"))
        self.assertTrue(_is_true_medal_final("Final A"))
        self.assertTrue(_is_true_medal_final("Gold Medal Match"))
        filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
        html_out = render_results_table_html(filtered, stage_filter="finals", max_rows=30)
        self.assertNotIn("Final B</td>", html_out.split("r-g")[0] if "r-g" in html_out else "")

    def test_recent_events_df_returns_multiple_rows(self):
        import src.mlops.monitoring as mon_mod

        orig_log = mon_mod.INFERENCE_LOG_PATH
        tmp_log = ROOT_DIR / "logs" / "_test_feed.jsonl"
        try:
            mon_mod.INFERENCE_LOG_PATH = tmp_log
            mon = LiveInferenceMonitor(max_memory=50, flush_every=999)
            mon._events.clear()
            mon._ensure_wandb_run = lambda: False
            for i in range(5):
                mon.log_prediction("predictor", f"Athlete {i}", 0.25 + i * 0.05, "Uncertain", 12.0, {})
            df = mon.get_recent_events_df(50)
            self.assertEqual(len(df), 5)
            mon.shutdown()
        finally:
            mon_mod.INFERENCE_LOG_PATH = orig_log
            if tmp_log.exists():
                tmp_log.unlink()

    def test_simple_predict_cards_free_of_ml_jargon(self):
        from src.ui.tabs.predictor import (
            render_simple_result_cards_html,
            render_simple_takeaway_html,
        )

        fc = DelegationForecaster.from_local()
        prof = fc.noc_profiles["ALG"]
        sim = fc.simulate_delegation(prof)
        cards = render_simple_result_cards_html("Algeria (ALG)", sim, int(prof["actual_medals"]), "Actual 2024 Baseline")
        takeaway = render_simple_takeaway_html("Algeria (ALG)", prof, sim, "Actual 2024 Baseline", float(sim["expected_medals"]))
        combined = cards + takeaway
        for banned in ("OOF-Cal", "Conformal log residual", "RMSLE", "Spearman", "log-odds", "TreeSHAP"):
            self.assertNotIn(banned, combined)
        self.assertIn("of 206", cards)
        self.assertIn("Expected Medals", cards)


class TestGradioAppBuilds(unittest.TestCase):
    def test_build_app(self):
        import app as app_mod

        self.assertIsNotNone(app_mod.demo)


if __name__ == "__main__":
    unittest.main()
