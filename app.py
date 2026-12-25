"""Gradio application entry point for Paris 2024 Olympics Analytics & AI Studio."""

import gradio as gr

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    apply_global_filters,
    get_filter_options,
    load_datasets,
)
from src.ui.tabs import (
    build_global_filter_bar,
    build_overview_tab,
    build_overview_update,
    build_placeholder_tabs,
)
from src.ui.theme import CUSTOM_CSS, build_gradio_theme, build_header_html


def _reset_and_refresh() -> tuple:
    defaults = ([], [], [], list(ALL_MEDAL_TYPES), "olympic", 10)
    scope_md, kpi_html, donut_fig, top_bar_fig, cumulative_fig = build_overview_update(
        *defaults
    )
    return (*defaults, scope_md, kpi_html, donut_fig, top_bar_fig, cumulative_fig)


def build_app() -> gr.Blocks:
    """Assemble the multi-tab Gradio Blocks app with global filters and Tab 1."""
    datasets = load_datasets()
    filter_options = get_filter_options(datasets)
    initial_filtered = apply_global_filters(datasets)

    with gr.Blocks(title="Paris 2024 Olympics — Analytics & AI Studio") as app:
        gr.HTML(value=build_header_html())

        filters = build_global_filter_bar(filter_options)

        with gr.Tabs():
            with gr.Tab("Tab 1 · Overview & KPIs"):
                overview = build_overview_tab(initial_filtered)
            build_placeholder_tabs()

        inputs = [
            filters["continents"],
            filters["countries"],
            filters["sports"],
            filters["medal_types"],
            overview["sort_by"],
            overview["top_n"],
        ]
        outputs = [
            filters["scope_badge"],
            overview["kpi_html"],
            overview["donut_plot"],
            overview["top_bar_plot"],
            overview["cumulative_plot"],
        ]

        for component in inputs:
            component.change(
                fn=build_overview_update,
                inputs=inputs,
                outputs=outputs,
            )

        filters["reset_btn"].click(
            fn=_reset_and_refresh,
            inputs=[],
            outputs=[*inputs, *outputs],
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
