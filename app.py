"""Gradio entry point — Executive Power BI Paris 2024 dashboard + Simple Predict & Analyst Lab."""

import gc
import html
import os

import gradio as gr

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    DEFAULT_FILTER_KEY,
    get_filter_options,
    get_filtered_datasets,
    load_datasets,
)
from src.ui.components import render_active_filter_chips_html
from src.ui.tabs import (
    DEFAULT_PAGE_ID,
    INITIAL_RESIZE_JS,
    NAV_PAGES,
    NAV_PAGES_BY_ID,
    build_athletes_profile_only_update,
    build_athletes_search_update,
    build_athletes_tab,
    build_geography_tab,
    build_global_slicer_update_all,
    build_ml_monitoring_tab,
    build_ml_predictor_tab,
    build_overview_tab,
    build_placeholder_page,
    build_schedule_tab,
    build_scope_pill_html,
    build_slicers_bar,
    build_sports_tab,
    build_vertical_navbar,
    clear_single_filter_chip,
    make_page_switch_js,
    render_athletes_outputs,
    render_geography_outputs,
    render_overview_outputs,
    render_schedule_outputs,
    render_sports_outputs,
    update_ath_bio_occ,
    update_ath_dist,
    update_ath_driver,
    update_ath_parity,
    update_ath_peak_age,
    update_geo_compare,
    update_geo_hier,
    update_geo_map,
    update_geo_noc_sport,
    update_geo_roi,
    update_geo_sport_roi,
    update_ov_donut,
    update_ov_top_bar,
    update_ov_top_right,
    update_sch_gantt,
    update_sch_heat,
    update_sch_map,
    update_sch_ops,
    update_sp_adv,
    update_sp_dom,
    update_sp_h2h,
    update_sp_irm,
    update_sp_results,
    update_sp_team,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme


def _reset_and_refresh() -> tuple:
    default_slicers = ([], [], [], [], [], list(ALL_MEDAL_TYPES))
    default_ov_toggles = ("olympic", "daily", "tier")
    default_geo_toggles = ("medals", "log", "roi_rank", "continents", "win_rate", "medals")
    default_search = ""
    default_ath_toggles = ("age_box", "roles", "lift", "extremes", "occupations")
    default_sp_toggles = ("open", "rosters", "by_round", "by_noc", "by_sport", "finals")
    default_sch_toggles = ("paris", "spans", "all", "venues")

    filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
    scope_html = build_scope_pill_html("All Paris 2024")
    chips_html = render_active_filter_chips_html(filtered["active_filters"], filtered)
    ov_u = render_overview_outputs(filtered, *default_ov_toggles)
    geo_u = render_geography_outputs(filtered, *default_geo_toggles)
    ath_u = render_athletes_outputs(filtered, default_search, None, "NONE", *default_ath_toggles)
    sp_u = render_sports_outputs(filtered, *default_sp_toggles)
    sch_u = render_schedule_outputs(filtered, *default_sch_toggles)

    return (
        *default_slicers,
        *default_ov_toggles,
        *default_geo_toggles,
        default_search,
        *default_ath_toggles,
        *default_sp_toggles,
        *default_sch_toggles,
        scope_html,
        chips_html,
        *ov_u,
        *geo_u,
        *ath_u,
        *sp_u,
        *sch_u,
    )


def build_app() -> gr.Blocks:
    """Assemble executive Power BI shell with sticky sidebar, filter chips & Simple Predict."""
    datasets = load_datasets()
    filter_options = get_filter_options(datasets)
    initial_filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
    default_page = NAV_PAGES_BY_ID[DEFAULT_PAGE_ID]

    with gr.Blocks(
        title="Paris 2024 Olympics — Executive Monitor",
        fill_width=True,
    ) as app:
        with gr.Row(elem_classes=["app-shell"]):
            with gr.Column(scale=0, min_width=216, elem_classes=["side-nav"]):
                nav_buttons = build_vertical_navbar()

            with gr.Column(scale=1, elem_classes=["main-workspace"]):
                with gr.Row(elem_classes=["title-row"]):
                    gr.HTML(
                        value=(
                            '<div class="exec-header-left">'
                            '<button id="sidebar-toggle-btn" class="sidebar-toggle-btn" type="button" '
                            'aria-label="Toggle navigation" aria-expanded="true" title="Toggle navigation">'
                            '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
                            '<rect x="2" y="3" width="12" height="1.5" rx="0.75" fill="currentColor"/>'
                            '<rect x="2" y="7.25" width="12" height="1.5" rx="0.75" fill="currentColor"/>'
                            '<rect x="2" y="11.5" width="12" height="1.5" rx="0.75" fill="currentColor"/>'
                            "</svg>"
                            "</button>"
                            f'<h1 id="exec-page-title" class="exec-title">'
                            f"{html.escape(default_page['title'])} &mdash; Paris 2024 Olympic Games"
                            "</h1>"
                            "</div>"
                        ),
                        elem_classes=["title-text-wrap"],
                    )
                    scope_pill_html = gr.HTML(
                        value=build_scope_pill_html("All Paris 2024"),
                        elem_classes=["scope-pill-wrap"],
                    )
                    reset_btn = gr.Button(
                        "Reset All Filters",
                        variant="secondary",
                        size="sm",
                        elem_id="reset-slicer-btn",
                        elem_classes=["reset-slicer-btn"],
                        scale=0,
                        min_width=120,
                    )

                with gr.Column(
                    visible=True,
                    elem_id="slicers-wrapper",
                    elem_classes=["slicers-row-wrap"],
                ):
                    filters = build_slicers_bar(filter_options, initial_filtered)

                overview: dict = {}
                geography: dict = {}
                athletes: dict = {}
                sports: dict = {}
                schedule: dict = {}
                for page in NAV_PAGES:
                    pid = page["id"]
                    active_cls = "page-active" if pid == DEFAULT_PAGE_ID else "page-inactive"
                    with gr.Column(
                        visible=True,
                        elem_id=f"page-{pid}",
                        elem_classes=["page-body", active_cls],
                    ):
                        if pid == "analytics_overview":
                            overview = build_overview_tab(initial_filtered)
                        elif pid == "analytics_geography":
                            geography = build_geography_tab(initial_filtered)
                        elif pid == "analytics_athletes":
                            athletes = build_athletes_tab(initial_filtered)
                        elif pid == "analytics_sports":
                            sports = build_sports_tab(initial_filtered)
                        elif pid == "analytics_schedule":
                            schedule = build_schedule_tab(initial_filtered)
                        elif pid == "ml_predictor":
                            build_ml_predictor_tab(datasets["athletes"])
                        elif pid == "ml_monitoring":
                            build_ml_monitoring_tab()
                        else:
                            build_placeholder_page(pid)

        global_slicers = [
            filters["countries"],
            filters["sports"],
            filters["event_formats"],
            filters["age_groups"],
            filters["genders"],
            filters["medal_types"],
        ]
        overview_toggles = [overview["sort_by"], overview["top_right_mode"], overview["donut_mode"]]
        geography_toggles = [geography["map_metric"], geography["roi_scale"], geography["hier_mode"], geography["compare_mode"], geography["sport_roi_mode"], geography["noc_sport_mode"]]
        athletes_toggles = [athletes["dist_mode"], athletes["parity_mode"], athletes["driver_mode"], athletes["peak_age_mode"], athletes["bio_occ_mode"]]
        sports_toggles = [sports["dom_mode"], sports["team_mode"], sports["adv_mode"], sports["h2h_mode"], sports["irm_mode"], sports["stage_filter"]]
        schedule_toggles = [schedule["venue_region"], schedule["gantt_mode"], schedule["heat_mode"], schedule["ops_mode"]]

        overview_outputs = [overview["kpi_html"], overview["top_bar_plot"], overview["top_right_plot"], overview["donut_plot"], overview["stars_html"]]
        geography_outputs = [geography["kpi_html"], geography["map_plot"], geography["roi_plot"], geography["hier_plot"], geography["compare_plot"], geography["sport_roi_plot"], geography["noc_sport_plot"], geography["matrix_html"]]
        athletes_outputs = [athletes["kpi_html"], athletes["athlete_picker"], athletes["compare_picker"], athletes["profile_html"], athletes["dist_plot"], athletes["parity_plot"], athletes["driver_plot"], athletes["peak_age_plot"], athletes["bio_occ_plot"]]
        sports_outputs = [sports["kpi_html"], sports["dom_plot"], sports["team_plot"], sports["adv_plot"], sports["h2h_plot"], sports["irm_plot"], sports["results_html"]]
        schedule_outputs = [schedule["kpi_html"], schedule["map_plot"], schedule["gantt_plot"], schedule["heat_plot"], schedule["ops_plot"], schedule["venues_html"]]

        all_tab_outputs = [
            *overview_outputs,
            *geography_outputs,
            *athletes_outputs,
            *sports_outputs,
            *schedule_outputs,
        ]
        all_ui_inputs = [
            *global_slicers,
            *overview_toggles,
            *geography_toggles,
            athletes["search_query"],
            athletes["athlete_picker"],
            athletes["compare_picker"],
            *athletes_toggles,
            *sports_toggles,
            *schedule_toggles,
        ]
        all_slicer_outputs = [scope_pill_html, filters["active_chips_html"], *all_tab_outputs]

        # 1. Pure client-side <5 ms tab switching
        for page in NAV_PAGES:
            pid = page["id"]
            nav_buttons[pid].click(fn=None, inputs=[], outputs=[], js=make_page_switch_js(pid))

        app.load(fn=None, inputs=[], outputs=[], js=INITIAL_RESIZE_JS)

        # 2. Global top slicers -> scope pill, active chips, and all 5 analytics tabs
        for component in global_slicers:
            component.change(
                fn=build_global_slicer_update_all,
                inputs=all_ui_inputs,
                outputs=all_slicer_outputs,
            )

        # Dismissible filter chip removal bridge
        filters["chip_clear_trigger"].change(
            fn=clear_single_filter_chip,
            inputs=[filters["chip_clear_trigger"], *global_slicers],
            outputs=global_slicers,
            show_progress="hidden",
        ).then(
            fn=build_global_slicer_update_all,
            inputs=all_ui_inputs,
            outputs=all_slicer_outputs,
            show_progress="hidden",
        )

        # 3. Surgical 1-plot local toggle callbacks
        overview["sort_by"].change(fn=update_ov_top_bar, inputs=[*global_slicers, overview["sort_by"]], outputs=[overview["top_bar_plot"]], show_progress="hidden")
        overview["top_right_mode"].change(fn=update_ov_top_right, inputs=[*global_slicers, overview["top_right_mode"]], outputs=[overview["top_right_plot"]], show_progress="hidden")
        overview["donut_mode"].change(fn=update_ov_donut, inputs=[*global_slicers, overview["donut_mode"]], outputs=[overview["donut_plot"]], show_progress="hidden")

        geography["map_metric"].change(fn=update_geo_map, inputs=[*global_slicers, geography["map_metric"]], outputs=[geography["map_plot"]], show_progress="hidden")
        geography["roi_scale"].change(fn=update_geo_roi, inputs=[*global_slicers, geography["roi_scale"]], outputs=[geography["roi_plot"]], show_progress="hidden")
        geography["hier_mode"].change(fn=update_geo_hier, inputs=[*global_slicers, geography["hier_mode"]], outputs=[geography["hier_plot"]], show_progress="hidden")
        geography["compare_mode"].change(fn=update_geo_compare, inputs=[*global_slicers, geography["compare_mode"]], outputs=[geography["compare_plot"]], show_progress="hidden")
        geography["sport_roi_mode"].change(fn=update_geo_sport_roi, inputs=[*global_slicers, geography["sport_roi_mode"]], outputs=[geography["sport_roi_plot"]], show_progress="hidden")
        geography["noc_sport_mode"].change(fn=update_geo_noc_sport, inputs=[*global_slicers, geography["noc_sport_mode"]], outputs=[geography["noc_sport_plot"]], show_progress="hidden")

        athletes["search_query"].change(
            fn=build_athletes_search_update,
            inputs=[*global_slicers, athletes["search_query"], athletes["athlete_picker"], athletes["compare_picker"]],
            outputs=[athletes["athlete_picker"], athletes["compare_picker"], athletes["profile_html"]],
            show_progress="hidden",
        )
        athletes["athlete_picker"].change(
            fn=build_athletes_profile_only_update,
            inputs=[*global_slicers, athletes["athlete_picker"], athletes["compare_picker"]],
            outputs=[athletes["profile_html"]],
            show_progress="hidden",
        )
        athletes["compare_picker"].change(
            fn=build_athletes_profile_only_update,
            inputs=[*global_slicers, athletes["athlete_picker"], athletes["compare_picker"]],
            outputs=[athletes["profile_html"]],
            show_progress="hidden",
        )
        athletes["dist_mode"].change(fn=update_ath_dist, inputs=[*global_slicers, athletes["dist_mode"]], outputs=[athletes["dist_plot"]], show_progress="hidden")
        athletes["parity_mode"].change(fn=update_ath_parity, inputs=[*global_slicers, athletes["parity_mode"]], outputs=[athletes["parity_plot"]], show_progress="hidden")
        athletes["driver_mode"].change(fn=update_ath_driver, inputs=[*global_slicers, athletes["driver_mode"]], outputs=[athletes["driver_plot"]], show_progress="hidden")
        athletes["peak_age_mode"].change(fn=update_ath_peak_age, inputs=[*global_slicers, athletes["peak_age_mode"]], outputs=[athletes["peak_age_plot"]], show_progress="hidden")
        athletes["bio_occ_mode"].change(fn=update_ath_bio_occ, inputs=[*global_slicers, athletes["bio_occ_mode"]], outputs=[athletes["bio_occ_plot"]], show_progress="hidden")

        sports["dom_mode"].change(fn=update_sp_dom, inputs=[*global_slicers, sports["dom_mode"]], outputs=[sports["dom_plot"]], show_progress="hidden")
        sports["team_mode"].change(fn=update_sp_team, inputs=[*global_slicers, sports["team_mode"]], outputs=[sports["team_plot"]], show_progress="hidden")
        sports["adv_mode"].change(fn=update_sp_adv, inputs=[*global_slicers, sports["adv_mode"]], outputs=[sports["adv_plot"]], show_progress="hidden")
        sports["h2h_mode"].change(fn=update_sp_h2h, inputs=[*global_slicers, sports["h2h_mode"]], outputs=[sports["h2h_plot"]], show_progress="hidden")
        sports["irm_mode"].change(fn=update_sp_irm, inputs=[*global_slicers, sports["irm_mode"]], outputs=[sports["irm_plot"]], show_progress="hidden")
        sports["stage_filter"].change(fn=update_sp_results, inputs=[*global_slicers, sports["stage_filter"]], outputs=[sports["results_html"]], show_progress="hidden")

        schedule["venue_region"].change(fn=update_sch_map, inputs=[*global_slicers, schedule["venue_region"]], outputs=[schedule["map_plot"]], show_progress="hidden")
        schedule["gantt_mode"].change(fn=update_sch_gantt, inputs=[*global_slicers, schedule["gantt_mode"]], outputs=[schedule["gantt_plot"]], show_progress="hidden")
        schedule["heat_mode"].change(fn=update_sch_heat, inputs=[*global_slicers, schedule["heat_mode"]], outputs=[schedule["heat_plot"]], show_progress="hidden")
        schedule["ops_mode"].change(fn=update_sch_ops, inputs=[*global_slicers, schedule["ops_mode"]], outputs=[schedule["ops_plot"]], show_progress="hidden")

        # 4. Reset All Filters (athlete_picker & compare_picker updated inside all_tab_outputs)
        reset_controls = [
            *global_slicers,
            *overview_toggles,
            *geography_toggles,
            athletes["search_query"],
            *athletes_toggles,
            *sports_toggles,
            *schedule_toggles,
        ]
        reset_btn.click(
            fn=_reset_and_refresh,
            inputs=[],
            outputs=[*reset_controls, *all_slicer_outputs],
        )

    return app


if os.getenv("WANDB_PULL_MODELS", "0").strip() == "1":
    from src.mlops.wandb_registry import pull_production_models_from_registry

    _pull_res = pull_production_models_from_registry(verify_only=False)
    _ok = sum(1 for r in _pull_res if r.get("copied"))
    print(f"[W&B Registry] Pulled {_ok}/{len(_pull_res)} :production model bundles.")


demo = build_app()
gc.collect()


def _create_render_fastapi_app(host: str, port: int):
    """Mount Gradio Blocks onto FastAPI with /healthz and security headers for Render Docker deployments."""
    from fastapi import FastAPI

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def _security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "frame-ancestors 'self' https://huggingface.co https://*.hf.space",
        )
        return response

    @fastapi_app.get("/healthz")
    def _healthz() -> dict[str, str]:
        return {"status": "ok"}

    return gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/",
        server_name=host,
        server_port=port,
        theme=build_gradio_theme(),
        css=CUSTOM_CSS,
        ssr_mode=False,
    )


if __name__ == "__main__":
    _is_render = os.getenv("RENDER", "").strip().lower() in ("1", "true", "yes")
    _default_host = "0.0.0.0" if (os.getenv("SPACE_ID") or _is_render) else "127.0.0.1"
    _host = os.getenv("GRADIO_SERVER_NAME", _default_host)
    _port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    if _is_render:
        import uvicorn

        print(f"* Serving Gradio via FastAPI/Uvicorn on http://{_host}:{_port} (health: /healthz)", flush=True)
        uvicorn.run(
            _create_render_fastapi_app(_host, _port),
            host=_host,
            port=_port,
            log_level="info",
        )
    else:
        demo.launch(
            server_name=_host,
            server_port=_port,
            theme=build_gradio_theme(),
            css=CUSTOM_CSS,
        )
