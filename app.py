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
    build_overview_tab,
    build_overview_update,
    build_placeholder_page,
    build_slicers_bar,
    build_vertical_navbar,
    make_page_switch_fn,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme, build_page_header_html


def _reset_and_refresh() -> tuple:
    defaults = ([], [], [], [], [], list(ALL_MEDAL_TYPES), "olympic", "daily", "tier")
    header_html, kpi_html, top_bar_fig, top_right_fig, donut_fig, stars_html = (
        build_overview_update(*defaults)
    )
    return (
        *defaults,
        header_html,
        kpi_html,
        top_bar_fig,
        top_right_fig,
        donut_fig,
        stars_html,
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

                # Row 2: Dedicated full-width 5-slicer bar
                with gr.Column(
                    visible=bool(default_page["show_filters"]),
                    elem_classes=["slicers-row-wrap"],
                ) as filter_wrapper:
                    filters = build_slicers_bar(filter_options)

                # Rows 3-5: Page containers
                page_containers: list[gr.Column] = []
                overview: dict = {}
                for page in NAV_PAGES:
                    pid = page["id"]
                    with gr.Column(
                        visible=(pid == DEFAULT_PAGE_ID), elem_classes=["page-body"]
                    ) as container:
                        if pid == DEFAULT_PAGE_ID:
                            overview = build_overview_tab(initial_filtered)
                        else:
                            build_placeholder_page(pid)
                    page_containers.append(container)

        # Wire left sidebar page switching
        ordered_nav_btns = [nav_buttons[p["id"]] for p in NAV_PAGES]
        nav_outputs = [
            page_header,
            filter_wrapper,
            reset_btn,
            *page_containers,
            *ordered_nav_btns,
        ]
        for page in NAV_PAGES:
            pid = page["id"]
            nav_buttons[pid].click(
                fn=make_page_switch_fn(pid),
                inputs=[],
                outputs=nav_outputs,
            )

        # Wire global top slicers & inline chart toggles
        filter_inputs = [
            filters["countries"],
            filters["sports"],
            filters["event_formats"],
            filters["age_groups"],
            filters["genders"],
            filters["medal_types"],
            overview["sort_by"],
            overview["top_right_mode"],
            overview["donut_mode"],
        ]
        overview_outputs = [
            page_header,
            overview["kpi_html"],
            overview["top_bar_plot"],
            overview["top_right_plot"],
            overview["donut_plot"],
            overview["stars_html"],
        ]

        for component in filter_inputs:
            component.change(
                fn=build_overview_update,
                inputs=filter_inputs,
                outputs=overview_outputs,
            )

        reset_btn.click(
            fn=_reset_and_refresh,
            inputs=[],
            outputs=[*filter_inputs, *overview_outputs],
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
