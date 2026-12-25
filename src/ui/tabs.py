"""Modular vertical navigation shell, global filters, and page builders for Gradio."""

from typing import Any, Callable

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
from src.ui.theme import (
    build_page_header_html,
    build_sidebar_brand_html,
    build_sidebar_footer_html,
)

# Single source of truth for the left vertical navbar (2 sections, 6 pages)
NAV_PAGES: list[dict[str, Any]] = [
    {
        "id": "analytics_overview",
        "section": "Analytics",
        "label": "Overview & KPIs",
        "title": "Overview & KPIs",
        "subtitle": "5 core KPIs, medal distribution, standings, and cumulative daily medal race",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_geography",
        "section": "Analytics",
        "label": "Global & Continental",
        "title": "Global & Continental",
        "subtitle": "World choropleth, Continent → Country → Sport hierarchy, and talent migration",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/geography.py",
        "bullets": [
            "Interactive World Choropleth (204 ISO-3 countries mapped)",
            "Continent → Country → Sport medal hierarchy sunburst / treemap",
            "Side-by-side comparison &amp; Athlete Talent Migration flow",
        ],
    },
    {
        "id": "analytics_athletes",
        "section": "Analytics",
        "label": "Athletes & Profiles",
        "title": "Athletes & Profiles",
        "subtitle": "Searchable athlete profile cards, age distributions, and gender parity",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/athletes.py",
        "bullets": [
            "Searchable Athlete Profile Card (NOC, age, height, coach, disciplines, medals)",
            "Age &amp; height distributions by sport (violin / box plots)",
            "Gender parity &amp; sport-relative extreme flags",
        ],
    },
    {
        "id": "analytics_schedule",
        "section": "Analytics",
        "label": "Arena & Schedule",
        "title": "Arena & Schedule",
        "subtitle": "Interactive competition timelines, 35 geocoded venues map, and torch relay",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/schedule.py",
        "bullets": [
            "Interactive schedule timeline / Gantt charts",
            "All 35 geocoded Paris, France &amp; Tahiti venues map",
            "73-stage Olympic Torch Relay route replay",
        ],
    },
    {
        "id": "ml_predictor",
        "section": "Machine Learning",
        "label": "AI Predictor & SHAP",
        "title": "AI Predictor & SHAP",
        "subtitle": "Interactive real-time predictions, confidence scores, and SHAP explainability",
        "show_filters": False,
        "status_note": "Steps 3 & 4 — src/ml/*",
        "bullets": [
            "Calibrated prediction model loaded from W&amp;B Model Registry",
            "Per-prediction SHAP breakdown &amp; What-If simulator",
            "User feedback buttons logged directly to W&amp;B",
        ],
    },
    {
        "id": "ml_monitoring",
        "section": "Machine Learning",
        "label": "W&B MLOps & Monitor",
        "title": "W&B MLOps & Monitor",
        "subtitle": "Model registry lineage, experiment metrics, live query logs, and drift",
        "show_filters": False,
        "status_note": "Steps 3 & 4 — src/mlops/monitoring.py",
        "bullets": [
            "Dataset → Run → Model Registry lineage links",
            "Live Gradio inference logs, latency &amp; error monitoring",
            "Input distribution drift checks vs. training data",
        ],
    },
]

NAV_PAGES_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in NAV_PAGES}
DEFAULT_PAGE_ID = "analytics_overview"


def build_vertical_navbar() -> dict[str, gr.Button]:
    """Build the dark left vertical navbar with 2 collapsible main sections."""
    gr.HTML(value=build_sidebar_brand_html())
    buttons: dict[str, gr.Button] = {}

    with gr.Accordion("ANALYTICS", open=True, elem_classes=["nav-section"]):
        for page in NAV_PAGES:
            if page["section"] != "Analytics":
                continue
            buttons[page["id"]] = gr.Button(
                page["label"],
                variant="primary" if page["id"] == DEFAULT_PAGE_ID else "secondary",
                size="sm",
            )

    with gr.Accordion("MACHINE LEARNING", open=True, elem_classes=["nav-section"]):
        for page in NAV_PAGES:
            if page["section"] != "Machine Learning":
                continue
            buttons[page["id"]] = gr.Button(
                page["label"],
                variant="secondary",
                size="sm",
            )

    gr.HTML(value=build_sidebar_footer_html())
    return buttons


def make_page_switch_fn(target_page_id: str) -> Callable[[], tuple[Any, ...]]:
    """Create a Gradio callback that switches active page, header, filters, and nav state."""
    if target_page_id not in NAV_PAGES_BY_ID:
        raise KeyError(f"Unknown navigation page id: {target_page_id}")
    target = NAV_PAGES_BY_ID[target_page_id]

    def _switch() -> tuple[Any, ...]:
        header_html = build_page_header_html(
            target["section"], target["title"], target["subtitle"]
        )
        filter_vis = gr.update(visible=bool(target["show_filters"]))
        page_updates = [
            gr.update(visible=(p["id"] == target_page_id)) for p in NAV_PAGES
        ]
        btn_updates = [
            gr.update(variant=("primary" if p["id"] == target_page_id else "secondary"))
            for p in NAV_PAGES
        ]
        return (header_html, filter_vis, *page_updates, *btn_updates)

    return _switch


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
    """Recompute global scope badge, 5 KPI cards, and all Overview Plotly figures."""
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
    """Render shared global multiselect slicers displayed on Analytics pages."""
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
    """Build Analytics Page 1: Overview & 5 KPI cards + standings + medal race."""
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


def build_placeholder_page(page_id: str) -> None:
    """Render a clean placeholder card for an upcoming Analytics or ML page."""
    page = NAV_PAGES_BY_ID[page_id]
    bullets_html = "".join(
        f"<li style='margin:6px 0;'>{item}</li>" for item in page["bullets"]
    )
    gr.HTML(
        f"""
        <div class="placeholder-card">
            <h3 style="margin:0 0 8px 0; color:#0F172A; font-size:20px;">
                Planned: {page['title']}
            </h3>
            <p style="margin:0 0 14px 0; color:#64748B; font-size:13.5px;">
                {page['status_note']}
            </p>
            <ul style="display:inline-block; text-align:left; margin:0; padding-left:20px; color:#334155; font-size:13.5px;">
                {bullets_html}
            </ul>
        </div>
        """
    )
