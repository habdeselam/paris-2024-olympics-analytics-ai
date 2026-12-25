"""Modular Power BI–style left rail navigation, compact top slicers, and Overview page."""

from typing import Any, Callable

import gradio as gr
import plotly.graph_objects as go

from src.analytics.filters import (
    apply_global_filters,
    load_datasets,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_medal_distribution_donut,
    plot_medals_by_day_cumulative,
    plot_top_countries_medals,
    render_executive_summary_html,
    render_footer_html,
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
        "label": "Executive Overview",
        "title": "Executive Overview",
        "subtitle": "5 core KPIs, cumulative medal pace, standings, and evidence-led findings",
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
    """Always-visible flat Power BI–style left rail with Analytics & Machine Learning sections."""
    gr.HTML(value=build_sidebar_brand_html())
    buttons: dict[str, gr.Button] = {}

    gr.HTML(value='<div class="nav-section-label">Analytics</div>')
    for page in NAV_PAGES:
        if page["section"] != "Analytics":
            continue
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="primary" if page["id"] == DEFAULT_PAGE_ID else "secondary",
            size="sm",
        )

    gr.HTML(
        value='<div class="nav-section-label nav-section-divider">Machine Learning</div>'
    )
    for page in NAV_PAGES:
        if page["section"] != "Machine Learning":
            continue
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="secondary",
            size="sm",
        )

    with gr.Column(elem_classes=["nav-guide-wrap"]):
        gr.HTML(value=build_sidebar_footer_html())
    return buttons


def make_page_switch_fn(target_page_id: str) -> Callable[[], tuple[Any, ...]]:
    """Create a callback switching header, slicer visibility, active page, and nav highlight."""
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


def build_overview_update(
    continents: list[str] | None,
    countries: list[str] | None,
    sports: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, str]:
    """Recompute KPIs, Board Summary, 3 compact Overview visuals, and footer scope."""
    datasets = load_datasets()
    filtered = apply_global_filters(
        datasets,
        countries=countries or [],
        sports=sports or [],
        medal_types=[] if medal_types is None else medal_types,
        continents=continents or [],
    )
    kpi_html = render_kpi_cards_html(compute_overview_kpis(filtered))
    summary_html = render_executive_summary_html(filtered)
    cumulative_fig = plot_medals_by_day_cumulative(filtered, top_n=6)
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=10, sort_by=sort_by or "olympic"
    )
    donut_fig = plot_medal_distribution_donut(filtered)
    footer_html = render_footer_html(filtered)
    return kpi_html, summary_html, cumulative_fig, top_bar_fig, donut_fig, footer_html


def build_top_slicers(filter_options: dict[str, Any]) -> dict[str, Any]:
    """Render ultra-compact Power BI inline slicers tucked onto the single-row top bar."""
    medal_choices = [
        ("G", "Gold Medal"),
        ("S", "Silver Medal"),
        ("B", "Bronze Medal"),
    ]
    with gr.Row(elem_classes=["slicers-strip"]):
        continents = gr.Dropdown(
            choices=filter_options["continents"],
            value=[],
            multiselect=True,
            label="Continent",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=130,
        )
        countries = gr.Dropdown(
            choices=filter_options["countries"],
            value=[],
            multiselect=True,
            label="Country",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=145,
        )
        sports = gr.Dropdown(
            choices=filter_options["sports"],
            value=[],
            multiselect=True,
            label="Sport",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=135,
        )
        medal_types = gr.CheckboxGroup(
            choices=medal_choices,
            value=list(filter_options["medal_types"]),
            label="Medals",
            container=True,
            elem_classes=["medal-slicer"],
            scale=0,
            min_width=116,
        )
        reset_btn = gr.Button(
            "Reset Filters",
            variant="secondary",
            size="sm",
            elem_classes=["reset-slicer-btn"],
            scale=0,
            min_width=92,
        )
    return {
        "continents": continents,
        "countries": countries,
        "sports": sports,
        "medal_types": medal_types,
        "reset_btn": reset_btn,
    }


def build_overview_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Build Power BI–style Executive Overview fitting 100% viewport with zero scroll."""
    kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_overview_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            cumulative_plot = gr.Plot(
                value=plot_medals_by_day_cumulative(initial_filtered, top_n=6),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=4, elem_classes=["viz-card"], elem_id="exec-summary-wrap"):
            summary_html = gr.HTML(value=render_executive_summary_html(initial_filtered))

    with gr.Row(elem_classes=["viz-grid-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            sort_by = gr.Radio(
                choices=[("Gold-First", "olympic"), ("Total", "total")],
                value="olympic",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic"
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=4, elem_classes=["viz-card"]):
            donut_plot = gr.Plot(
                value=plot_medal_distribution_donut(initial_filtered),
                show_label=False,
                container=False,
            )

    footer_html = gr.HTML(value=render_footer_html(initial_filtered))

    return {
        "kpi_html": kpi_html,
        "summary_html": summary_html,
        "cumulative_plot": cumulative_plot,
        "sort_by": sort_by,
        "top_bar_plot": top_bar_plot,
        "donut_plot": donut_plot,
        "footer_html": footer_html,
    }


def build_placeholder_page(page_id: str) -> None:
    """Clean executive placeholder card for upcoming Analytics & ML pages."""
    page = NAV_PAGES_BY_ID[page_id]
    bullets_html = "".join(
        f"<li style='margin:6px 0;'>{item}</li>" for item in page["bullets"]
    )
    gr.HTML(
        f"""
        <div class="placeholder-card">
            <h3 style="margin:0 0 6px 0; color:#0F172A; font-size:17px;">
                Planned: {page['title']}
            </h3>
            <p style="margin:0 0 12px 0; color:#64748B; font-size:12px;">
                {page['status_note']}
            </p>
            <ul style="display:inline-block; text-align:left; margin:0; padding-left:18px; color:#334155; font-size:12.5px;">
                {bullets_html}
            </ul>
        </div>
        """
    )
