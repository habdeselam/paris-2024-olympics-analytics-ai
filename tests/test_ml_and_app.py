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

    def test_new_tools_6_7_8_cards_free_of_ml_jargon(self):
        from src.ml.career_age import PeakAgeCareerForecaster
        from src.ml.investment import SportInvestmentAdvisor
        from src.ml.sport_nlp import BioSportClassifier
        from src.ui.tabs.predictor import (
            render_career_result_cards_html,
            render_career_takeaway_html,
            render_inv_result_cards_html,
            render_inv_takeaway_html,
            render_nlp_result_cards_html,
            render_nlp_takeaway_html,
        )

        nlp = BioSportClassifier.from_local()
        nr = nlp.predict_sport(nlp.presets[0]["bio_text"])
        inv = SportInvestmentAdvisor.from_local()
        ir = inv.recommend_sports("ALG", add_athletes=3, add_coaches=1)
        car = PeakAgeCareerForecaster.from_local()
        cr = car.forecast_career("Swimming", 22.0, "Male", "FRA", 6)
        combined = (
            render_nlp_result_cards_html(nr) + render_nlp_takeaway_html(nr)
            + render_inv_result_cards_html(ir) + render_inv_takeaway_html(ir)
            + render_career_result_cards_html("Léon Marchand", cr) + render_career_takeaway_html("Léon Marchand", cr)
        )
        for banned in ("TF-IDF", "Brier", "ECE", "PR-AUC", "ROC-AUC", "OOF", "Conformal", "log-odds", "Pinball"):
            self.assertNotIn(banned, combined)

    def test_predictor_about_descriptions_complete(self):
        from src.ui.tabs.predictor import PREDICTOR_DESCRIPTIONS, render_predictor_about_html

        expected_keys = (
            "country_medals",
            "road_to_final",
            "match_winner",
            "bio_sport",
            "sport_investment",
            "peak_age_career",
            "podium_scout",
            "head_to_head_duel",
            "olympic_twin",
            "overperformance_diag",
        )
        for key in expected_keys:
            self.assertIn(key, PREDICTOR_DESCRIPTIONS)
            html_out = render_predictor_about_html(key)
            for token in ("pred-about-bar", "Predicting", "Based on", "Model"):
                self.assertIn(token, html_out, f"Missing {token!r} in {key}")

    def test_slicers_css_preserves_padding_and_alignment(self):
        css = (ROOT_DIR / "src" / "ui" / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".main-workspace > div:not(.slicers-row-wrap)", css)
        self.assertIn("#slicers-wrapper.slicers-row-wrap", css)
        self.assertIn("padding: 12px 16px 10px 16px !important;", css)


class TestTask4RoadToFinal(unittest.TestCase):
    def test_zero_leakage_contract(self):
        from src.ml.advancement import EXCLUDED_ADV_LEAKAGE_COLS, build_advancement_dataset

        X, y, groups, meta, _ = build_advancement_dataset()
        self.assertGreater(len(X), 8000)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(groups))
        self.assertEqual(set(X.columns) & set(EXCLUDED_ADV_LEAKAGE_COLS), set())
        self.assertGreater(float(y.mean()), 0.15)
        self.assertLess(float(y.mean()), 0.60)

    def test_bundle_metrics_presets_and_jargon_free_ui(self):
        from src.ml.advancement import DEFAULT_ADVANCEMENT_BUNDLE, RoadToFinalPredictor
        from src.ui.tabs.predictor import render_adv_result_cards_html, render_adv_takeaway_html

        self.assertTrue(DEFAULT_ADVANCEMENT_BUNDLE.exists())
        self.assertLess(DEFAULT_ADVANCEMENT_BUNDLE.stat().st_size / (1024 * 1024), 10.0)
        pred = RoadToFinalPredictor.from_local()
        test_auc = float(pred.metadata["test_metrics"]["roc_auc"])
        self.assertGreater(test_auc, 0.65)
        self.assertLess(test_auc, 0.98)
        self.assertGreaterEqual(len(pred.presets), 4)
        for pr in pred.presets:
            res = pred.predict_advancement(pr)
            self.assertGreaterEqual(res["probability"], 0.0)
            self.assertLessEqual(res["probability"], 1.0)
            self.assertGreater(len(pred.plot_driver_factors(res).data), 0)
            cards = render_adv_result_cards_html(pr["participant_name"], pr["discipline_name"], pr["stage_bucket"], res, pr["actual_reached_final"])
            take = render_adv_takeaway_html(pr["participant_name"], pr["discipline_name"], pr["stage_bucket"], pr["stage_field_size"], res)
            for banned in ("Brier", "ECE", "PR-AUC", "ROC-AUC", "OOF", "Conformal", "log-odds"):
                self.assertNotIn(banned, cards + take)


class TestTask5MatchWinPredictor(unittest.TestCase):
    def test_zero_leakage_contract(self):
        from src.ml.matchup import EXCLUDED_MATCHUP_LEAKAGE_COLS, build_matchup_dataset

        X, y, meta, _, _ = build_matchup_dataset()
        self.assertEqual(len(X), 2935)
        self.assertEqual(len(X), len(y))
        self.assertEqual(set(X.columns) & set(EXCLUDED_MATCHUP_LEAKAGE_COLS), set())
        self.assertGreater(float(y.mean()), 0.45)
        self.assertLess(float(y.mean()), 0.55)

    def test_bundle_exact_symmetry_and_jargon_free_ui(self):
        from src.ml.matchup import DEFAULT_MATCHUP_BUNDLE, MatchWinPredictor
        from src.ui.tabs.predictor import (
            render_match_hero_html,
            render_match_result_cards_html,
            render_match_takeaway_html,
        )

        self.assertTrue(DEFAULT_MATCHUP_BUNDLE.exists())
        self.assertLess(DEFAULT_MATCHUP_BUNDLE.stat().st_size / (1024 * 1024), 10.0)
        pred = MatchWinPredictor.from_local()
        test_auc = float(pred.metadata["test_metrics"]["roc_auc"])
        self.assertGreater(test_auc, 0.60)
        self.assertLess(test_auc, 0.95)

        for sp, na, nb in (("Judo", "FRA", "JPN"), ("Boxing", "ALG", "CHN"), ("Basketball", "USA", "FRA")):
            p_ab = pred.predict_matchup(sp, na, nb, "Medal Match", "Men")
            p_ba = pred.predict_matchup(sp, nb, na, "Medal Match", "Men")
            self.assertAlmostEqual(p_ab["prob_a"] + p_ba["prob_a"], 1.0, places=6)
            p_aa = pred.predict_matchup(sp, na, na, "Medal Match", "Men")
            self.assertAlmostEqual(p_aa["prob_a"], 0.5, places=6)
            self.assertGreater(len(pred.plot_matchup_factors(p_ab).data), 0)
            ui = render_match_hero_html(p_ab) + render_match_result_cards_html(p_ab) + render_match_takeaway_html(p_ab)
            for banned in ("Brier", "ECE", "PR-AUC", "ROC-AUC", "OOF", "Conformal", "log-odds"):
                self.assertNotIn(banned, ui)


class TestTask6BioSportClassifier(unittest.TestCase):
    def test_zero_leakage_contract(self):
        from src.ml.sport_nlp import EXCLUDED_NLP_LEAKAGE_COLS, build_sport_nlp_dataset

        X, y, classes = build_sport_nlp_dataset()
        self.assertEqual(len(X), 11113)
        self.assertEqual(len(classes), 45)
        self.assertEqual(set(X.columns) & set(EXCLUDED_NLP_LEAKAGE_COLS), set())

    def test_bundle_topk_and_presets(self):
        from src.ml.sport_nlp import DEFAULT_NLP_BUNDLE, BioSportClassifier

        self.assertTrue(DEFAULT_NLP_BUNDLE.exists())
        self.assertLess(DEFAULT_NLP_BUNDLE.stat().st_size / (1024 * 1024), 10.0)
        clf = BioSportClassifier.from_local()
        self.assertGreater(float(clf.metadata["test_metrics"]["top5_accuracy"]), 0.65)
        for p in clf.presets:
            res = clf.predict_sport(
                p["bio_text"], p["age"], p["height_cm"], p["gender"],
                p["is_team_athlete"], p["num_languages"], p["continent"],
            )
            self.assertEqual(len(res["top_sports"]), 5)
            self.assertGreater(len(clf.plot_top5_sports(res).data), 0)


class TestTask7SportInvestmentAdvisor(unittest.TestCase):
    def test_zero_leakage_contract(self):
        from src.ml.investment import EXCLUDED_INV_LEAKAGE_COLS, build_investment_dataset

        X, y, groups, meta, _ = build_investment_dataset()
        self.assertGreater(len(X), 1800)
        self.assertEqual(set(X.columns) & set(EXCLUDED_INV_LEAKAGE_COLS), set())
        self.assertNotIn("country_code", X.columns)
        self.assertGreater(float(y.mean()), 0.15)
        self.assertLess(float(y.mean()), 0.40)

    def test_bundle_recommendations_and_plot(self):
        from src.ml.investment import DEFAULT_INVESTMENT_BUNDLE, SportInvestmentAdvisor

        self.assertTrue(DEFAULT_INVESTMENT_BUNDLE.exists())
        self.assertLess(DEFAULT_INVESTMENT_BUNDLE.stat().st_size / (1024 * 1024), 10.0)
        adv = SportInvestmentAdvisor.from_local()
        auc = float(adv.metadata["test_metrics"]["roc_auc"])
        self.assertGreater(auc, 0.70)
        self.assertLess(auc, 0.96)
        rec = adv.recommend_sports("ALG", add_athletes=3, add_coaches=1, scope="all", top_k=8)
        self.assertEqual(len(rec["recommendations"]), 8)
        self.assertGreater(len(adv.plot_investment_roi(rec).data), 0)


class TestTask8PeakAgeCareerForecaster(unittest.TestCase):
    def test_zero_leakage_contract(self):
        from src.ml.career_age import EXCLUDED_CAREER_LEAKAGE_COLS, build_career_datasets

        Xa, ya, Xb, yb, stats, _ = build_career_datasets()
        self.assertEqual(len(stats), 45)
        self.assertGreater(len(Xa), 1800)
        self.assertEqual(len(Xb), 11113)
        self.assertEqual(set(Xa.columns) & set(EXCLUDED_CAREER_LEAKAGE_COLS), set())
        self.assertEqual(set(Xb.columns) & set(EXCLUDED_CAREER_LEAKAGE_COLS), set())

    def test_bundle_career_trajectory_and_presets(self):
        from src.ml.career_age import DEFAULT_CAREER_BUNDLE, PeakAgeCareerForecaster

        self.assertTrue(DEFAULT_CAREER_BUNDLE.exists())
        self.assertLess(DEFAULT_CAREER_BUNDLE.stat().st_size / (1024 * 1024), 10.0)
        fc = PeakAgeCareerForecaster.from_local()
        self.assertLess(float(fc.metadata["engine_a_metrics"]["median_mae_years"]), 5.5)
        for pr in fc.presets:
            res = fc.forecast_career(
                pr["sport"], pr["age"], pr["gender"], pr["country_code"],
                pr["num_events"], pr["is_team_athlete"], pr["has_coach"],
            )
            self.assertLessEqual(res["prime_low"], res["prime_high"])
            self.assertEqual(len(res["games_markers"]), 3)
            self.assertGreater(len(fc.plot_career_trajectory(res).data), 0)


class TestAnalyticsPredictorAlignment(unittest.TestCase):
    def test_all_new_analytics_charts_full_and_filtered(self):
        import numpy as np
        import plotly.graph_objects as go

        from src.analytics.athletes import plot_bio_and_occupations, plot_peak_age_windows
        from src.analytics.filters import (
            ALL_MEDAL_TYPES,
            DEFAULT_FILTER_KEY,
            get_filtered_datasets,
            make_filter_key,
        )
        from src.analytics.geography import plot_noc_sport_matrix, plot_sport_investment_roi
        from src.analytics.sports import (
            plot_head_to_head_analytics,
            plot_road_to_final_funnel,
            plot_team_ecosystem,
        )

        slices = {
            "full": get_filtered_datasets(*DEFAULT_FILTER_KEY),
            "alg": get_filtered_datasets(*make_filter_key(["ALG"], [], [], [], [], list(ALL_MEDAL_TYPES))),
            "boxing": get_filtered_datasets(*make_filter_key([], ["Boxing"], [], [], [], list(ALL_MEDAL_TYPES))),
        }

        for label, filtered in slices.items():
            for mode in ("win_rate", "open_gems"):
                fig = plot_sport_investment_roi(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} sport_roi {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} sport_roi {mode} empty")

            for mode in ("medals", "efficiency"):
                fig = plot_noc_sport_matrix(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} noc_sport {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} noc_sport {mode} empty")

            for mode in ("extremes", "med_vs_all"):
                fig = plot_peak_age_windows(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} peak_age {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} peak_age {mode} empty")

            for mode in ("occupations", "bio_by_sport"):
                fig = plot_bio_and_occupations(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} bio_occ {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} bio_occ {mode} empty")

            dna_fig = plot_team_ecosystem(filtered, mode="sport_dna")
            self.assertIsInstance(dna_fig, go.Figure, f"{label} sport_dna")
            self.assertGreater(len(dna_fig.data), 0, f"{label} sport_dna empty")

            for mode in ("by_round", "by_sport"):
                fig = plot_road_to_final_funnel(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} adv {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} adv {mode} empty")

            for mode in ("by_noc", "by_sport"):
                fig = plot_head_to_head_analytics(filtered, mode=mode)
                self.assertIsInstance(fig, go.Figure, f"{label} h2h {mode}")
                self.assertGreater(len(fig.data), 0, f"{label} h2h {mode} empty")

        # Verify Algeria Road-to-Final pass-through is NOT inflated to 100%
        alg_adv = plot_road_to_final_funnel(slices["alg"], mode="by_round")
        rates = np.asarray(alg_adv.data[0].x, dtype=float)
        self.assertTrue(np.any(rates < 100.0), f"Expected non-100% ALG round pass-through, got {rates}")

    def test_reset_and_global_slicer_tuple_counts(self):
        import app as app_mod
        from src.analytics.filters import ALL_MEDAL_TYPES
        from src.ui.tabs.analytics import build_global_slicer_update_all

        reset_out = app_mod._reset_and_refresh()
        self.assertEqual(len(reset_out), 68)

        slicer_out = build_global_slicer_update_all(
            ["ALG"], [], [], [], [], list(ALL_MEDAL_TYPES),
            "olympic", "daily", "tier",
            "medals", "log", "roi_rank", "continents", "win_rate", "medals",
            "", None, "NONE", "age_box", "roles", "lift", "extremes", "occupations",
            "open", "rosters", "by_round", "by_noc", "by_sport", "finals",
            "paris", "spans", "all", "venues",
        )
        self.assertEqual(len(slicer_out), 37)


class TestGradioAppBuilds(unittest.TestCase):
    def test_build_app(self):
        import app as app_mod

        self.assertIsNotNone(app_mod.demo)


class TestWandbMLOpsExtensions(unittest.TestCase):
    def test_production_model_specs_cover_all_8_tasks(self):
        from src.mlops.wandb_registry import PRODUCTION_MODEL_SPECS

        expected = {f"task{i}" for i in range(1, 9)}
        self.assertEqual(set(PRODUCTION_MODEL_SPECS.keys()), expected)
        for key, spec in PRODUCTION_MODEL_SPECS.items():
            for field in ("artifact_name", "registry_collection", "filename", "metadata_file", "metric_key", "label"):
                self.assertTrue(spec.get(field), f"{key} missing {field}")

    def test_configure_wandb_metrics_and_send_alert(self):
        from src.mlops.wandb_registry import configure_wandb_metrics, send_wandb_alert

        calls: dict = {"define": [], "alert": []}

        class _FakeRun:
            def define_metric(self, name, **kwargs):
                calls["define"].append((name, kwargs))

            def alert(self, **kwargs):
                calls["alert"].append(kwargs)

        fake = _FakeRun()
        configure_wandb_metrics(fake)
        defined_names = {n for n, _ in calls["define"]}
        self.assertIn("iter/step", defined_names)
        self.assertIn("fold/step", defined_names)
        self.assertIn("monitor/step", defined_names)
        self.assertIn("cv/pr_auc", defined_names)

        res_none = send_wandb_alert(None, "Test Title", "Test Body", level="WARN")
        self.assertFalse(res_none["sent"])
        self.assertEqual(res_none["reason"], "no_active_run")

        res_ok = send_wandb_alert(fake, "Drift Alert", "PSI=0.50", level="WARN", wait_duration_minutes=5)
        self.assertTrue(res_ok["sent"])
        self.assertEqual(len(calls["alert"]), 1)

        with self.assertRaises(ValueError):
            send_wandb_alert(fake, "   ", "Body", level="WARN")
        with self.assertRaises(ValueError):
            send_wandb_alert(fake, "Title", "Body", level="CRITICAL")

    def test_decide_promotion_gate_rules(self):
        from src.mlops.wandb_registry import decide_promotion_gate

        prod = {"test_pr_auc": 0.800, "test_ece": 0.011}
        win = decide_promotion_gate(
            {"test_pr_auc": 0.812, "test_ece": 0.012}, prod, "test_pr_auc", higher_is_better=True, min_improvement=0.005, max_ece=0.02
        )
        self.assertTrue(win["approved"])

        lose = decide_promotion_gate(
            {"test_pr_auc": 0.801, "test_ece": 0.012}, prod, "test_pr_auc", higher_is_better=True, min_improvement=0.005, max_ece=0.02
        )
        self.assertFalse(lose["approved"])

        bad_ece = decide_promotion_gate(
            {"test_pr_auc": 0.850, "test_ece": 0.045}, prod, "test_pr_auc", higher_is_better=True, min_improvement=0.005, max_ece=0.02
        )
        self.assertFalse(bad_ece["approved"])
        self.assertIn("ECE", bad_ece["reason"])

    def test_sweep_config_includes_hyperband(self):
        from scripts.sweep import build_sweep_config

        cfg_hb = build_sweep_config("lgbm", "test-hb-sweep", early_terminate=True)
        self.assertEqual(cfg_hb["early_terminate"]["type"], "hyperband")
        self.assertEqual(cfg_hb["method"], "bayes")

        cfg_no = build_sweep_config("lgbm", "test-no-hb-sweep", early_terminate=False)
        self.assertNotIn("early_terminate", cfg_no)

    def test_fit_with_learning_curves_smoke(self):
        from src.ml.features import build_modeling_dataset
        from src.ml.models import create_data_splits, fit_with_learning_curves

        tables = load_ml_source_tables()
        X, y, groups, _ = build_modeling_dataset(tables)
        splits = create_data_splits(X, y, groups, test_size=0.16, cal_size=0.16, random_state=42)
        logged = []

        class _LogRun:
            def log(self, payload):
                logged.append(payload)

        res = fit_with_learning_curves(
            "lgbm",
            {"n_estimators": 20, "learning_rate": 0.05},
            splits["X_train"].iloc[:400],
            splits["y_train"].iloc[:400],
            splits["X_cal"].iloc[:150],
            splits["y_cal"].iloc[:150],
            run=_LogRun(),
            log_every=5,
            prefix="smoke_",
        )
        self.assertEqual(len(res["val_logloss"]), 20)
        self.assertGreater(len(logged), 0)
        self.assertIn("iter/smoke_val_logloss", logged[0])

    def test_monitor_evaluate_and_send_alerts_cooldown(self):
        import src.mlops.monitoring as mon_mod

        orig_log = mon_mod.INFERENCE_LOG_PATH
        tmp_log = ROOT_DIR / "logs" / "_test_alert.jsonl"
        sent_calls = []

        class _AlertRun:
            def alert(self, **kwargs):
                sent_calls.append(kwargs)

        try:
            mon_mod.INFERENCE_LOG_PATH = tmp_log
            mon = LiveInferenceMonitor(max_memory=50, flush_every=999)
            mon._wandb_run = _AlertRun()
            stable = {"overall_status": "Stable", "max_psi": 0.04, "n_queries": 30, "features": []}
            r0 = mon.evaluate_and_send_alerts(stable)
            self.assertFalse(r0["sent"])
            self.assertTrue(r0.get("skipped"))

            drifted = {
                "overall_status": "Drift Alert",
                "max_psi": 0.42,
                "n_queries": 30,
                "features": [{"feature": "age", "psi": 0.42, "status": "Drift Alert"}],
            }
            r1 = mon.evaluate_and_send_alerts(drifted, cooldown_seconds=900)
            self.assertTrue(r1["sent"])
            self.assertEqual(len(sent_calls), 1)

            r2 = mon.evaluate_and_send_alerts(drifted, cooldown_seconds=900)
            self.assertFalse(r2["sent"])
            self.assertEqual(r2.get("reason"), "cooldown_active")
            self.assertEqual(len(sent_calls), 1)
            mon._wandb_run = None
            mon.shutdown()
        finally:
            mon_mod.INFERENCE_LOG_PATH = orig_log
            if tmp_log.exists():
                tmp_log.unlink()


class TestSecurityHardening(unittest.TestCase):
    def test_csv_formula_injection_sanitized(self):
        import csv
        from src.mlops.monitoring import _sanitize_csv_cell
        import src.mlops.monitoring as mon_mod

        self.assertEqual(_sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(_sanitize_csv_cell("  +1+1"), "'  +1+1")
        self.assertEqual(_sanitize_csv_cell("@SUM(A1:A2)"), "'@SUM(A1:A2)")
        self.assertEqual(_sanitize_csv_cell(-0.25), -0.25)
        self.assertEqual(_sanitize_csv_cell("Normal Athlete"), "Normal Athlete")

        orig_log = mon_mod.INFERENCE_LOG_PATH
        tmp_log = ROOT_DIR / "logs" / "_test_sec_inf.jsonl"
        tmp_csv = ROOT_DIR / "logs" / "_test_sec_audit.csv"
        try:
            mon_mod.INFERENCE_LOG_PATH = tmp_log
            mon = LiveInferenceMonitor(max_memory=10, flush_every=999)
            mon._events.clear()
            mon._ensure_wandb_run = lambda: False
            mon.log_prediction("predictor", "=HYPERLINK(\"http://evil\")", 0.5, "Uncertain", 5.0, {})
            mon.export_audit_csv(tmp_csv)
            with tmp_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["profile_summary"].startswith("'="))
            mon.shutdown()
        finally:
            mon_mod.INFERENCE_LOG_PATH = orig_log
            for p in (tmp_log, tmp_csv):
                if p.exists():
                    p.unlink()

    def test_jsonl_rotation_bounds_disk_usage(self):
        import src.mlops.monitoring as mon_mod

        orig_log = mon_mod.INFERENCE_LOG_PATH
        orig_max = mon_mod.MAX_JSONL_LINES
        orig_keep = mon_mod.KEEP_JSONL_LINES
        tmp_log = ROOT_DIR / "logs" / "_test_rot.jsonl"
        try:
            mon_mod.INFERENCE_LOG_PATH = tmp_log
            mon_mod.MAX_JSONL_LINES = 10
            mon_mod.KEEP_JSONL_LINES = 5
            mon = LiveInferenceMonitor(max_memory=20, flush_every=999)
            mon._events.clear()
            mon._ensure_wandb_run = lambda: False
            for i in range(15):
                mon.log_prediction("predictor", f"row-{i}", 0.2, "Low", 1.0, {})
            lines = tmp_log.read_text(encoding="utf-8").splitlines()
            self.assertLessEqual(len(lines), 10)
            mon.shutdown()
        finally:
            mon_mod.INFERENCE_LOG_PATH = orig_log
            mon_mod.MAX_JSONL_LINES = orig_max
            mon_mod.KEEP_JSONL_LINES = orig_keep
            if tmp_log.exists():
                tmp_log.unlink()

    def test_wandb_pull_rejects_traversal_alias(self):
        from src.mlops.wandb_registry import pull_production_models_from_registry

        with self.assertRaises(ValueError):
            pull_production_models_from_registry(alias="../evil", verify_only=True)
        with self.assertRaises(ValueError):
            pull_production_models_from_registry(alias="prod/../../x", verify_only=True)

    def test_bio_text_length_capped(self):
        from src.ml.sport_nlp import MAX_BIO_CHARS, _clean_bio_text

        cleaned = _clean_bio_text("a" * (MAX_BIO_CHARS + 5000))
        self.assertLessEqual(len(cleaned), MAX_BIO_CHARS)

    def test_safe_https_url_blocks_javascript(self):
        from src.ui.tabs.monitoring import _safe_https_url

        self.assertEqual(_safe_https_url("javascript:alert(1)"), "#")
        self.assertEqual(_safe_https_url("http://insecure.example"), "#")
        self.assertEqual(_safe_https_url("https://wandb.ai/org/proj"), "https://wandb.ai/org/proj")


if __name__ == "__main__":
    unittest.main()
