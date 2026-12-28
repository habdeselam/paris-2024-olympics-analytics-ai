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
    build_geography_local_update,
    build_geography_tab,
    build_global_slicer_update,
    build_overview_local_update,
    build_overview_tab,
    build_placeholder_page,
    build_slicers_bar,
    build_vertical_navbar,
    make_page_switch_fn,
    render_geography_outputs,
    render_overview_outputs,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme, build_page_header_html


def _reset_and_refresh(active_page_id: str) -> tuple:
    default_slicers = ([], [], [], [], [], list(ALL_MEDAL_TYPES))
    default_ov_toggles = ("olympic", "daily", "tier")
    default_geo_toggles = ("medals", "log", "treemap", "continents")

    page = NAV_PAGES_BY_ID.get(active_page_id, NAV_PAGES_BY_ID[DEFAULT_PAGE_ID])
    scope = "All Paris 2024" if page["show_filters"] else ""
    header_html = build_page_header_html(page["title"], scope)

    filtered = apply_global_filters(load_datasets())
    if active_page_id == "analytics_overview":
        ov_updates = render_overview_outputs(filtered, *default_ov_toggles)
        geo_updates = tuple(gr.skip() for _ in range(5))
    elif active_page_id == "analytics_geography":
        ov_updates = tuple(gr.skip() for _ in range(5))
        geo_updates = render_geography_outputs(filtered, *default_geo_toggles)
    else:
        ov_updates = tuple(gr.skip() for _ in range(5))
        geo_updates = tuple(gr.skip() for _ in range(5))

    return (
        *default_slicers,
        *default_ov_toggles,
        *default_geo_toggles,
        header_html,
        *ov_updates,
        *geo_updates,
    )


def build_app() -> gr.Blocks:
    """Assemble full-viewport Power BI shell with left rail and right canvas."""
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
            # Slim fixed left vertical rail (Analytics + Machine Learning)
            with gr.Column(scale=0, min_width=180, elem_classes=["side-nav"]):
                nav_buttons = build_vertical_navbar()

            # Fluid right executive canvas (flush top, zero scroll, zero overlap)
            with gr.Column(scale=1, elem_classes=["main-workspace"]):
                # Row 1: Flush-top Title + Scope Pill + Reset Filters button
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

                # Row 2: Dedicated full-width 6-slicer bar
                with gr.Column(
                    visible=bool(default_page["show_filters"]),
                    elem_classes=["slicers-row-wrap"],
                ) as filter_wrapper:
                    filters = build_slicers_bar(filter_options)

                # Rows 3-5: Page containers
                page_containers: list[gr.Column] = []
                overview: dict = {}
                geography: dict = {}
                for page in NAV_PAGES:
                    pid = page["id"]
                    with gr.Column(
                        visible=(pid == DEFAULT_PAGE_ID), elem_classes=["page-body"]
                    ) as container:
                        if pid == "analytics_overview":
                            overview = build_overview_tab(initial_filtered)
                        elif pid == "analytics_geography":
                            geography = build_geography_tab(initial_filtered)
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

        # 1. Wire left sidebar page switching (preserves active slicers & refreshes target tab)
        ordered_nav_btns = [nav_buttons[p["id"]] for p in NAV_PAGES]
        nav_inputs = [*global_slicers, *overview_toggles, *geography_toggles]
        nav_outputs = [
            active_page,
            page_header,
            filter_wrapper,
            reset_btn,
            *page_containers,
            *ordered_nav_btns,
            *overview_outputs,
            *geography_outputs,
        ]
        for page in NAV_PAGES:
            pid = page["id"]
            nav_buttons[pid].click(
                fn=make_page_switch_fn(pid),
                inputs=nav_inputs,
                outputs=nav_outputs,
            )

        # 2. Wire global top slicers (updates header + active live tab only)
        slicer_inputs = [active_page, *global_slicers, *overview_toggles, *geography_toggles]
        slicer_outputs = [page_header, *overview_outputs, *geography_outputs]
        for component in global_slicers:
            component.change(
                fn=build_global_slicer_update,
                inputs=slicer_inputs,
                outputs=slicer_outputs,
            )

        # 3. Wire Tab 1 inline chart toggles (local fast refresh)
        ov_local_inputs = [*global_slicers, *overview_toggles]
        for component in overview_toggles:
            component.change(
                fn=build_overview_local_update,
                inputs=ov_local_inputs,
                outputs=overview_outputs,
            )

        # 4. Wire Tab 2 inline chart toggles (local fast refresh)
        geo_local_inputs = [*global_slicers, *geography_toggles]
        for component in geography_toggles:
            component.change(
                fn=build_geography_local_update,
                inputs=geo_local_inputs,
                outputs=geography_outputs,
            )

        # 5. Wire Reset Filters (resets slicers + all toggles, refreshes active tab)
        reset_btn.click(
            fn=_reset_and_refresh,
            inputs=[active_page],
            outputs=[
                *global_slicers,
                *overview_toggles,
                *geography_toggles,
                page_header,
                *overview_outputs,
                *geography_outputs,
            ],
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
