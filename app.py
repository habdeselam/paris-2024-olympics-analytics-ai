"""Gradio entry point — Executive Power BI full-viewport Paris 2024 dashboard."""

import gradio as gr

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    DEFAULT_FILTER_KEY,
    get_filter_options,
    get_filtered_datasets,
    load_datasets,
)
from src.ui.tabs import (
    DEFAULT_PAGE_ID,
    LIVE_ANALYTICS_IDS,
    NAV_PAGES,
    NAV_PAGES_BY_ID,
    build_athletes_profile_only_update,
    build_athletes_search_update,
    build_athletes_tab,
    build_geography_tab,
    build_global_slicer_update,
    build_overview_tab,
    build_placeholder_page,
    build_schedule_tab,
    build_slicers_bar,
    build_sports_tab,
    build_vertical_navbar,
    make_page_switch_fn,
    render_active_tab_tuple,
    update_ath_dist,
    update_ath_driver,
    update_ath_parity,
    update_geo_compare,
    update_geo_hier,
    update_geo_map,
    update_geo_roi,
    update_ov_donut,
    update_ov_top_bar,
    update_ov_top_right,
    update_sch_gantt,
    update_sch_heat,
    update_sch_map,
    update_sch_ops,
    update_sp_dom,
    update_sp_irm,
    update_sp_results,
    update_sp_team,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme, build_page_header_html


def _reset_and_refresh(active_page_id: str) -> tuple:
    default_slicers = ([], [], [], [], [], list(ALL_MEDAL_TYPES))
    default_ov_toggles = ("olympic", "daily", "tier")
    default_geo_toggles = ("medals", "log", "treemap", "continents")
    default_search = ""
    default_ath_toggles = ("age_box", "roles", "lift")
    default_sp_toggles = ("open", "rosters", "by_sport", "finals")
    default_sch_toggles = ("paris", "spans", "all", "venues")

    page = NAV_PAGES_BY_ID.get(active_page_id, NAV_PAGES_BY_ID[DEFAULT_PAGE_ID])
    scope = "All Paris 2024" if page["show_filters"] else ""
    header_html = build_page_header_html(page["title"], scope)

    filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY) if page["show_filters"] else None
    new_synced = {active_page_id: DEFAULT_FILTER_KEY} if active_page_id in LIVE_ANALYTICS_IDS else {}
    tab_updates = render_active_tab_tuple(
        active_page_id,
        filtered,
        *default_ov_toggles,
        *default_geo_toggles,
        default_search,
        None,
        *default_ath_toggles,
        *default_sp_toggles,
        *default_sch_toggles,
    )

    return (
        *default_slicers,
        *default_ov_toggles,
        *default_geo_toggles,
        default_search,
        *default_ath_toggles,
        *default_sp_toggles,
        *default_sch_toggles,
        new_synced,
        header_html,
        *tab_updates,
    )


def build_app() -> gr.Blocks:
    """Assemble full-viewport Power BI shell with lazy tabs, LRU cache & 1-plot callbacks."""
    datasets = load_datasets()
    filter_options = get_filter_options(datasets)
    initial_filtered = get_filtered_datasets(*DEFAULT_FILTER_KEY)
    default_page = NAV_PAGES_BY_ID[DEFAULT_PAGE_ID]

    with gr.Blocks(
        title="Paris 2024 Olympics — Executive Monitor",
        fill_width=True,
        fill_height=True,
    ) as app:
        active_page = gr.State(DEFAULT_PAGE_ID)
        synced_tabs = gr.State({DEFAULT_PAGE_ID: DEFAULT_FILTER_KEY})

        with gr.Row(elem_classes=["app-shell"]):
            with gr.Column(scale=0, min_width=174, elem_classes=["side-nav"]):
                nav_buttons = build_vertical_navbar()

            with gr.Column(scale=1, elem_classes=["main-workspace"]):
                with gr.Row(elem_classes=["title-row"]):
                    page_header = gr.HTML(
                        value=build_page_header_html(
                            default_page["title"], "All Paris 2024"
                        )
                    )
                    reset_btn = gr.Button(
                        "Reset Filters",
                        variant="secondary",
                        size="sm",
                        visible=bool(default_page["show_filters"]),
                        elem_classes=["reset-slicer-btn"],
                        scale=0,
                        min_width=92,
                    )

                with gr.Column(
                    visible=bool(default_page["show_filters"]),
                    elem_classes=["slicers-row-wrap"],
                ) as filter_wrapper:
                    filters = build_slicers_bar(filter_options)

                page_containers: list[gr.Column] = []
                overview: dict = {}
                geography: dict = {}
                athletes: dict = {}
                sports: dict = {}
                schedule: dict = {}
                for page in NAV_PAGES:
                    pid = page["id"]
                    with gr.Column(
                        visible=(pid == DEFAULT_PAGE_ID), elem_classes=["page-body"]
                    ) as container:
                        if pid == "analytics_overview":
                            overview = build_overview_tab(initial_filtered)
                        elif pid == "analytics_geography":
                            geography = build_geography_tab()
                        elif pid == "analytics_athletes":
                            athletes = build_athletes_tab()
                        elif pid == "analytics_sports":
                            sports = build_sports_tab()
                        elif pid == "analytics_schedule":
                            schedule = build_schedule_tab()
                        else:
                            build_placeholder_page(pid)
                    page_containers.append(container)

        global_slicers = [
            filters["countries"],
            filters["sports"],
            filters["event_formats"],
            filters["age_groups"],
            filters["genders"],
            filters["medal_types"],
        ]
        overview_toggles = [
            overview["sort_by"],
            overview["top_right_mode"],
            overview["donut_mode"],
        ]
        geography_toggles = [
            geography["map_metric"],
            geography["roi_scale"],
            geography["hier_mode"],
            geography["compare_mode"],
        ]
        athletes_toggles = [
            athletes["dist_mode"],
            athletes["parity_mode"],
            athletes["driver_mode"],
        ]
        sports_toggles = [
            sports["dom_mode"],
            sports["team_mode"],
            sports["irm_mode"],
            sports["stage_filter"],
        ]
        schedule_toggles = [
            schedule["venue_region"],
            schedule["gantt_mode"],
            schedule["heat_mode"],
            schedule["ops_mode"],
        ]

        overview_outputs = [
            overview["kpi_html"],
            overview["top_bar_plot"],
            overview["top_right_plot"],
            overview["donut_plot"],
            overview["stars_html"],
        ]
        geography_outputs = [
            geography["kpi_html"],
            geography["map_plot"],
            geography["roi_plot"],
            geography["hier_plot"],
            geography["compare_plot"],
        ]
        athletes_outputs = [
            athletes["kpi_html"],
            athletes["athlete_picker"],
            athletes["profile_html"],
            athletes["dist_plot"],
            athletes["parity_plot"],
            athletes["driver_plot"],
        ]
        sports_outputs = [
            sports["kpi_html"],
            sports["dom_plot"],
            sports["team_plot"],
            sports["irm_plot"],
            sports["results_html"],
        ]
        schedule_outputs = [
            schedule["kpi_html"],
            schedule["map_plot"],
            schedule["gantt_plot"],
            schedule["heat_plot"],
            schedule["ops_plot"],
        ]
        all_tab_outputs = [
            *overview_outputs,
            *geography_outputs,
            *athletes_outputs,
            *sports_outputs,
            *schedule_outputs,
        ]

        # 1. Left sidebar page switching (27 inputs -> 45 outputs; instant skip when synced)
        ordered_nav_btns = [nav_buttons[p["id"]] for p in NAV_PAGES]
        nav_inputs = [
            *global_slicers,
            *overview_toggles,
            *geography_toggles,
            athletes["search_query"],
            athletes["athlete_picker"],
            *athletes_toggles,
            *sports_toggles,
            *schedule_toggles,
        ]
        nav_outputs = [
            active_page,
            synced_tabs,
            page_header,
            filter_wrapper,
            reset_btn,
            *page_containers,
            *ordered_nav_btns,
            *all_tab_outputs,
        ]
        for page in NAV_PAGES:
            pid = page["id"]
            nav_buttons[pid].click(
                fn=make_page_switch_fn(pid),
                inputs=[synced_tabs, *nav_inputs],
                outputs=nav_outputs,
                show_progress="hidden",
            )

        # 2. Global top slicers (27 inputs -> 28 outputs; updates active tab & invalidates others)
        slicer_inputs = [active_page, *nav_inputs]
        slicer_outputs = [synced_tabs, page_header, *all_tab_outputs]
        for component in global_slicers:
            component.change(
                fn=build_global_slicer_update,
                inputs=slicer_inputs,
                outputs=slicer_outputs,
            )

        # 3. Surgical 1-plot local toggle callbacks (0.0 ms cache hits, hidden progress)
        overview["sort_by"].change(
            fn=update_ov_top_bar,
            inputs=[*global_slicers, overview["sort_by"]],
            outputs=[overview["top_bar_plot"]],
            show_progress="hidden",
        )
        overview["top_right_mode"].change(
            fn=update_ov_top_right,
            inputs=[*global_slicers, overview["top_right_mode"]],
            outputs=[overview["top_right_plot"]],
            show_progress="hidden",
        )
        overview["donut_mode"].change(
            fn=update_ov_donut,
            inputs=[*global_slicers, overview["donut_mode"]],
            outputs=[overview["donut_plot"]],
            show_progress="hidden",
        )

        geography["map_metric"].change(
            fn=update_geo_map,
            inputs=[*global_slicers, geography["map_metric"]],
            outputs=[geography["map_plot"]],
            show_progress="hidden",
        )
        geography["roi_scale"].change(
            fn=update_geo_roi,
            inputs=[*global_slicers, geography["roi_scale"]],
            outputs=[geography["roi_plot"]],
            show_progress="hidden",
        )
        geography["hier_mode"].change(
            fn=update_geo_hier,
            inputs=[*global_slicers, geography["hier_mode"]],
            outputs=[geography["hier_plot"]],
            show_progress="hidden",
        )
        geography["compare_mode"].change(
            fn=update_geo_compare,
            inputs=[*global_slicers, geography["compare_mode"]],
            outputs=[geography["compare_plot"]],
            show_progress="hidden",
        )

        athletes["search_query"].change(
            fn=build_athletes_search_update,
            inputs=[*global_slicers, athletes["search_query"], athletes["athlete_picker"]],
            outputs=[athletes["athlete_picker"], athletes["profile_html"]],
            show_progress="hidden",
        )
        athletes["athlete_picker"].change(
            fn=build_athletes_profile_only_update,
            inputs=[*global_slicers, athletes["athlete_picker"]],
            outputs=[athletes["profile_html"]],
            show_progress="hidden",
        )
        athletes["dist_mode"].change(
            fn=update_ath_dist,
            inputs=[*global_slicers, athletes["dist_mode"]],
            outputs=[athletes["dist_plot"]],
            show_progress="hidden",
        )
        athletes["parity_mode"].change(
            fn=update_ath_parity,
            inputs=[*global_slicers, athletes["parity_mode"]],
            outputs=[athletes["parity_plot"]],
            show_progress="hidden",
        )
        athletes["driver_mode"].change(
            fn=update_ath_driver,
            inputs=[*global_slicers, athletes["driver_mode"]],
            outputs=[athletes["driver_plot"]],
            show_progress="hidden",
        )

        sports["dom_mode"].change(
            fn=update_sp_dom,
            inputs=[*global_slicers, sports["dom_mode"]],
            outputs=[sports["dom_plot"]],
            show_progress="hidden",
        )
        sports["team_mode"].change(
            fn=update_sp_team,
            inputs=[*global_slicers, sports["team_mode"]],
            outputs=[sports["team_plot"]],
            show_progress="hidden",
        )
        sports["irm_mode"].change(
            fn=update_sp_irm,
            inputs=[*global_slicers, sports["irm_mode"]],
            outputs=[sports["irm_plot"]],
            show_progress="hidden",
        )
        sports["stage_filter"].change(
            fn=update_sp_results,
            inputs=[*global_slicers, sports["stage_filter"]],
            outputs=[sports["results_html"]],
            show_progress="hidden",
        )

        schedule["venue_region"].change(
            fn=update_sch_map,
            inputs=[*global_slicers, schedule["venue_region"]],
            outputs=[schedule["map_plot"]],
            show_progress="hidden",
        )
        schedule["gantt_mode"].change(
            fn=update_sch_gantt,
            inputs=[*global_slicers, schedule["gantt_mode"]],
            outputs=[schedule["gantt_plot"]],
            show_progress="hidden",
        )
        schedule["heat_mode"].change(
            fn=update_sch_heat,
            inputs=[*global_slicers, schedule["heat_mode"]],
            outputs=[schedule["heat_plot"]],
            show_progress="hidden",
        )
        schedule["ops_mode"].change(
            fn=update_sch_ops,
            inputs=[*global_slicers, schedule["ops_mode"]],
            outputs=[schedule["ops_plot"]],
            show_progress="hidden",
        )

        # 4. Reset Filters (no duplicate athlete_picker output)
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
            inputs=[active_page],
            outputs=[*reset_controls, synced_tabs, page_header, *all_tab_outputs],
        )

    return app


demo = build_app()


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=build_gradio_theme(),
        css=CUSTOM_CSS,
    )
