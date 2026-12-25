"""Modular Gradio tab builders and live callback functions."""

from typing import Any

import gradio as gr
import plotly.graph_objects as go

from src.analytics.filters import (
    apply_global_filters,
    format_filter_badge,
    load_datasets,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_medal_distribution_donut,
    plot_medals_by_day_cumulative,
    plot_top_countries_medals,
    render_kpi_cards_html,
)


def _scope_markdown(active_filters: dict[str, Any]) -> str:
    badge = format_filter_badge(active_filters)
    return f"**Active Scope:** `{badge}`"


def build_overview_update(
    continents: list[str] | None,
    countries: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_n: int,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure]:
    """Recompute global scope badge, 5 KPI cards, and all Tab 1 Plotly figures."""
    datasets = load_datasets()
    filtered = apply_global_filters(
        datasets,
        countries=countries or [],
        sports=sports or [],
        medal_types=[] if medal_types is None else medal_types,
        continents=continents or [],
    )
    kpis = compute_overview_kpis(filtered)
    scope_md = _scope_markdown(filtered["active_filters"])
    kpi_html = render_kpi_cards_html(kpis)
    donut_fig = plot_medal_distribution_donut(filtered)
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=int(top_n), sort_by=sort_by or "olympic"
    )
    cumulative_fig = plot_medals_by_day_cumulative(filtered, top_n=8)
    return scope_md, kpi_html, donut_fig, top_bar_fig, cumulative_fig


def build_global_filter_bar(filter_options: dict[str, Any]) -> dict[str, Any]:
    """Render shared global multiselect filters affecting all analytical tabs."""
    with gr.Group(elem_classes=["filter-panel"]):
        with gr.Row():
            continents = gr.Dropdown(
                choices=filter_options["continents"],
                value=[],
                multiselect=True,
                label="Continent",
                info="All continents if empty",
                scale=2,
            )
            countries = gr.Dropdown(
                choices=filter_options["countries"],
                value=[],
                multiselect=True,
                label="Country (NOC)",
                info="Search by name or NOC code",
                scale=3,
            )
            sports = gr.Dropdown(
                choices=filter_options["sports"],
                value=[],
                multiselect=True,
                label="Sport / Discipline",
                info="All 45 disciplines if empty",
                scale=3,
            )
        with gr.Row(elem_classes=["filter-meta-row"]):
            medal_types = gr.CheckboxGroup(
                choices=filter_options["medal_types"],
                value=list(filter_options["medal_types"]),
                label="Medal Type",
                scale=5,
            )
            scope_badge = gr.Markdown(
                value="**Active Scope:** `All Paris 2024`",
                scale=3,
            )
            reset_btn = gr.Button(
                "Reset Filters",
                variant="secondary",
                size="sm",
                scale=1,
            )
    return {
        "continents": continents,
        "countries": countries,
        "sports": sports,
        "medal_types": medal_types,
        "scope_badge": scope_badge,
        "reset_btn": reset_btn,
    }


def build_overview_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Build Tab 1: 5 KPI cards, standings controls, donut, bar, and cumulative medal race."""
    initial_kpis = compute_overview_kpis(initial_filtered)
    kpi_html = gr.HTML(value=render_kpi_cards_html(initial_kpis))

    with gr.Row():
        sort_by = gr.Radio(
            choices=[
                ("Gold-First (Olympic)", "olympic"),
                ("Total Medals", "total"),
            ],
            value="olympic",
            label="Rank Standings By",
            scale=2,
        )
        top_n = gr.Slider(
            minimum=5,
            maximum=20,
            step=1,
            value=10,
            label="Top Countries Displayed",
            scale=2,
        )

    with gr.Row():
        with gr.Column(scale=5, elem_classes=["chart-card"]):
            donut_plot = gr.Plot(
                value=plot_medal_distribution_donut(initial_filtered),
                label="Medal Distribution",
            )
        with gr.Column(scale=7, elem_classes=["chart-card"]):
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic"
                ),
                label="Top Medal Standings",
            )

    with gr.Row():
        with gr.Column(elem_classes=["chart-card"]):
            cumulative_plot = gr.Plot(
                value=plot_medals_by_day_cumulative(initial_filtered, top_n=8),
                label="Cumulative Medal Race by Day",
            )

    return {
        "kpi_html": kpi_html,
        "sort_by": sort_by,
        "top_n": top_n,
        "donut_plot": donut_plot,
        "top_bar_plot": top_bar_plot,
        "cumulative_plot": cumulative_plot,
    }


def _placeholder_html(title: str, subtitle: str, items: list[str]) -> str:
    bullets = "".join(f"<li style='margin:6px 0;'>{item}</li>" for item in items)
    return f"""
    <div class="placeholder-card">
        <h3 style="margin:0 0 8px 0; color:#0F172A; font-size:20px;">{title}</h3>
        <p style="margin:0 0 14px 0; color:#64748B; font-size:14px;">{subtitle}</p>
        <ul style="display:inline-block; text-align:left; margin:0; padding-left:20px; color:#334155; font-size:13.5px;">
            {bullets}
        </ul>
    </div>
    """


def build_placeholder_tabs() -> None:
    """Create structured placeholder tabs for upcoming modules (Tabs 2-5)."""
    with gr.Tab("Tab 2 · Global & Continental"):
        gr.HTML(
            _placeholder_html(
                "Coming Next: Global & Continental Analysis",
                "Step 2 — src/analytics/geography.py",
                [
                    "Interactive World Choropleth (204 ISO-3 countries fixed)",
                    "Continent &rarr; Country &rarr; Sport medal hierarchy sunburst",
                    "Side-by-side comparison &amp; Athlete Talent Migration flow",
                ],
            )
        )
    with gr.Tab("Tab 3 · Athletes & Profiles"):
        gr.HTML(
            _placeholder_html(
                "Coming Next: Athlete Performance & Profile Cards",
                "Step 2 — src/analytics/athletes.py",
                [
                    "Searchable Athlete Profile Card (NOC, age, height, coach, disciplines, medals)",
                    "Age distributions by sport (violin / box plots)",
                    "Gender parity &amp; sport-relative extreme flags",
                ],
            )
        )
    with gr.Tab("Tab 4 · Arena & Schedule"):
        gr.HTML(
            _placeholder_html(
                "Coming Next: Competition Arena & Schedule",
                "Step 2 — src/analytics/schedule.py",
                [
                    "Interactive schedule timeline / Gantt charts",
                    "All 35 geocoded Paris, France &amp; Tahiti venues map",
                    "73-stage Olympic Torch Relay route replay",
                ],
            )
        )
    with gr.Tab("Tab 5 · AI Predictor & MLOps"):
        gr.HTML(
            _placeholder_html(
                "Planned: Interactive ML Model & W&B Live Monitoring",
                "Steps 3 &amp; 4 — src/ml/* &amp; src/mlops/monitoring.py",
                [
                    "Calibrated prediction model loaded from W&amp;B Model Registry",
                    "Per-prediction SHAP explainability &amp; What-If simulator",
                    "Live inference, latency, user feedback &amp; drift logging to W&amp;B",
                ],
            )
        )
