"""Gradio entry point — Executive Power BI full-viewport Paris 2024 dashboard."""

import gradio as gr

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    apply_global_filters,
    get_filter_options,
    load_datasets,
)
from src.ui.tabs import (
    DEFAULT_PAGE_ID,
    NAV_PAGES,
    NAV_PAGES_BY_ID,
    build_athletes_charts_update,
    build_athletes_profile_only_update,
    build_athletes_search_update,
    build_athletes_tab,
    build_geography_local_update,
    build_geography_tab,
    build_global_slicer_update,
    build_overview_local_update,
    build_overview_tab,
    build_placeholder_page,
    build_schedule_local_update,
    build_schedule_tab,
    build_slicers_bar,
    build_sports_local_update,
    build_sports_tab,
    build_vertical_navbar,
    make_page_switch_fn,
    render_active_tab_tuple,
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

    filtered = apply_global_filters(load_datasets()) if page["show_filters"] else None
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
        header_html,
        *tab_updates,
    )


def build_app() -> gr.Blocks:
    """Assemble full-viewport Power BI shell with left rail and 5 live Analytics pages."""
    datasets = load_datasets()
    filter_options = get_filter_options(datasets)
    initial_filtered = apply_global_filters(datasets)
    default_page = NAV_PAGES_BY_ID[DEFAULT_PAGE_ID]

    with gr.Blocks(
        title="Paris 2024 Olympics — Executive Monitor",
        fill_width=True,
        fill_height=True,
    ) as app:
        active_page = gr.State(DEFAULT_PAGE_ID)

        with gr.Row(elem_classes=["app-shell"]):
            with gr.Column(scale=0, min_width=180, elem_classes=["side-nav"]):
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
                            geography = build_geography_tab(initial_filtered)
                        elif pid == "analytics_athletes":
                            athletes = build_athletes_tab(initial_filtered)
                        elif pid == "analytics_sports":
                            sports = build_sports_tab(initial_filtered)
                        elif pid == "analytics_schedule":
                            schedule = build_schedule_tab(initial_filtered)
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

        # 1. Left sidebar page switching (26 inputs -> 44 outputs)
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
                inputs=nav_inputs,
                outputs=nav_outputs,
            )

        # 2. Global top slicers (27 inputs -> 27 outputs; refreshes active live tab only)
        slicer_inputs = [active_page, *nav_inputs]
        slicer_outputs = [page_header, *all_tab_outputs]
        for component in global_slicers:
            component.change(
                fn=build_global_slicer_update,
                inputs=slicer_inputs,
                outputs=slicer_outputs,
            )

        # 3. Tab 1 local toggles
        for component in overview_toggles:
            component.change(
                fn=build_overview_local_update,
                inputs=[*global_slicers, *overview_toggles],
                outputs=overview_outputs,
            )

        # 4. Tab 2 local toggles
        for component in geography_toggles:
            component.change(
                fn=build_geography_local_update,
                inputs=[*global_slicers, *geography_toggles],
                outputs=geography_outputs,
            )

        # 5. Tab 3 local controls (search -> picker+card; picker -> card only; toggles -> 3 charts)
        athletes["search_query"].change(
            fn=build_athletes_search_update,
            inputs=[*global_slicers, athletes["search_query"], athletes["athlete_picker"]],
            outputs=[athletes["athlete_picker"], athletes["profile_html"]],
        )
        athletes["athlete_picker"].change(
            fn=build_athletes_profile_only_update,
            inputs=[*global_slicers, athletes["athlete_picker"]],
            outputs=[athletes["profile_html"]],
        )
        for component in athletes_toggles:
            component.change(
                fn=build_athletes_charts_update,
                inputs=[*global_slicers, *athletes_toggles],
                outputs=[athletes["dist_plot"], athletes["parity_plot"], athletes["driver_plot"]],
            )

        # 6. Tab 4 local toggles
        for component in sports_toggles:
            component.change(
                fn=build_sports_local_update,
                inputs=[*global_slicers, *sports_toggles],
                outputs=sports_outputs,
            )

        # 7. Tab 5 local toggles
        for component in schedule_toggles:
            component.change(
                fn=build_schedule_local_update,
                inputs=[*global_slicers, *schedule_toggles],
                outputs=schedule_outputs,
            )

        # 8. Reset Filters (no duplicate athlete_picker output)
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
            outputs=[*reset_controls, page_header, *all_tab_outputs],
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
