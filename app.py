"""Gradio application entry point for Paris 2024 Olympics Analytics & AI Studio."""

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
    build_global_filter_bar,
    build_overview_tab,
    build_overview_update,
    build_placeholder_page,
    build_vertical_navbar,
    make_page_switch_fn,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme, build_page_header_html


def _reset_and_refresh() -> tuple:
    defaults = ([], [], [], list(ALL_MEDAL_TYPES), "olympic", 10)
    scope_md, kpi_html, donut_fig, top_bar_fig, cumulative_fig = build_overview_update(
        *defaults
    )
    return (*defaults, scope_md, kpi_html, donut_fig, top_bar_fig, cumulative_fig)


def build_app() -> gr.Blocks:
    """Assemble the left-vertical-navbar Gradio app (Analytics & Machine Learning)."""
    datasets = load_datasets()
    filter_options = get_filter_options(datasets)
    initial_filtered = apply_global_filters(datasets)
    default_page = NAV_PAGES_BY_ID[DEFAULT_PAGE_ID]

    with gr.Blocks(title="Paris 2024 Olympics — Analytics & AI Studio") as app:
        with gr.Row(elem_classes=["app-shell"]):
            # Persistent left vertical navbar with 2 sections: Analytics & Machine Learning
            with gr.Column(scale=0, min_width=260, elem_classes=["side-nav"]):
                nav_buttons = build_vertical_navbar()

            # Right workspace area
            with gr.Column(scale=1, elem_classes=["main-workspace"]):
                page_header = gr.HTML(
                    value=build_page_header_html(
                        default_page["section"],
                        default_page["title"],
                        default_page["subtitle"],
                    )
                )

                with gr.Column(visible=bool(default_page["show_filters"])) as filter_wrapper:
                    filters = build_global_filter_bar(filter_options)

                page_containers: list[gr.Column] = []
                overview: dict = {}
                for page in NAV_PAGES:
                    pid = page["id"]
                    with gr.Column(visible=(pid == DEFAULT_PAGE_ID)) as container:
                        if pid == DEFAULT_PAGE_ID:
                            overview = build_overview_tab(initial_filtered)
                        else:
                            build_placeholder_page(pid)
                    page_containers.append(container)

        # Wire sidebar navigation switching
        ordered_nav_btns = [nav_buttons[p["id"]] for p in NAV_PAGES]
        nav_outputs = [page_header, filter_wrapper, *page_containers, *ordered_nav_btns]
        for page in NAV_PAGES:
            pid = page["id"]
            nav_buttons[pid].click(
                fn=make_page_switch_fn(pid),
                inputs=[],
                outputs=nav_outputs,
            )

        # Wire global filter slicers & Overview controls
        filter_inputs = [
            filters["continents"],
            filters["countries"],
            filters["sports"],
            filters["medal_types"],
            overview["sort_by"],
            overview["top_n"],
        ]
        overview_outputs = [
            filters["scope_badge"],
            overview["kpi_html"],
            overview["donut_plot"],
            overview["top_bar_plot"],
            overview["cumulative_plot"],
        ]

        for component in filter_inputs:
            component.change(
                fn=build_overview_update,
                inputs=filter_inputs,
                outputs=overview_outputs,
            )

        filters["reset_btn"].click(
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
