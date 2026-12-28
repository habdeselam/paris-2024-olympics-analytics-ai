"""Modular Power BI–style left rail, full-width slicers, and all 5 live Analytics pages."""

from typing import Any, Callable

import gradio as gr
import plotly.graph_objects as go

from src.analytics.athletes import (
    compute_athletes_kpis,
    get_athlete_choices,
    plot_age_height_distribution,
    plot_gender_parity_audit,
    plot_medallist_drivers,
    render_athlete_profile_card_html,
)
from src.analytics.filters import (
    apply_global_filters,
    format_filter_badge,
    load_datasets,
)
from src.analytics.geography import (
    compute_geography_kpis,
    plot_continental_or_compare_or_migration,
    plot_delegation_roi_scatter,
    plot_medal_hierarchy,
    plot_world_choropleth,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_daily_medals_or_format,
    plot_medal_distribution_donut,
    plot_top_countries_medals,
    render_kpi_cards_html,
    render_top_stars_table_html,
)
from src.analytics.schedule import (
    compute_schedule_kpis,
    plot_schedule_gantt,
    plot_schedule_load_heatmap,
    plot_venue_load_or_cancellations,
    plot_venue_map,
)
from src.analytics.sports import (
    compute_sports_kpis,
    plot_irm_and_outcomes,
    plot_sport_dominance,
    plot_team_ecosystem,
    render_results_table_html,
)
from src.ui.theme import (
    build_page_header_html,
    build_sidebar_brand_html,
    build_sidebar_footer_html,
)

# Single source of truth for the left vertical navbar (2 sections, 7 pages)
NAV_PAGES: list[dict[str, Any]] = [
    {
        "id": "analytics_overview",
        "section": "Analytics",
        "label": "Executive Overview",
        "title": "Executive Overview",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_geography",
        "section": "Analytics",
        "label": "Global & Delegation ROI",
        "title": "Global & Delegation ROI",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_athletes",
        "section": "Analytics",
        "label": "Athletes, Parity & Profiles",
        "title": "Athletes, Parity & Profiles",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_sports",
        "section": "Analytics",
        "label": "Sports, Teams & Results",
        "title": "Sports, Teams & Results",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_schedule",
        "section": "Analytics",
        "label": "Venues & Schedule Ops",
        "title": "Venues & Schedule Ops",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "ml_predictor",
        "section": "Machine Learning",
        "label": "AI Predictor & SHAP",
        "title": "AI Predictor & SHAP",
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
    """Always-visible flat left rail with Analytics & Machine Learning sections."""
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


def _apply_filters_from_inputs(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
) -> dict[str, Any]:
    datasets = load_datasets()
    return apply_global_filters(
        datasets,
        countries=countries or [],
        sports=sports or [],
        event_formats=event_formats or [],
        age_groups=age_groups or [],
        genders=genders or [],
        medal_types=[] if medal_types is None else medal_types,
    )


def render_overview_outputs(
    filtered: dict[str, Any],
    sort_by: str = "olympic",
    top_right_mode: str = "daily",
    donut_mode: str = "tier",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    """Render the 5 reactive outputs for Tab 1 Executive Overview."""
    kpi_html = render_kpi_cards_html(compute_overview_kpis(filtered))
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=10, sort_by=sort_by or "olympic", height=414
    )
    top_right_fig = plot_daily_medals_or_format(
        filtered, mode=top_right_mode or "daily", height=198
    )
    donut_fig = plot_medal_distribution_donut(
        filtered, mode=donut_mode or "tier", height=198
    )
    stars_html = render_top_stars_table_html(filtered, top_n=6)
    return kpi_html, top_bar_fig, top_right_fig, donut_fig, stars_html


def render_geography_outputs(
    filtered: dict[str, Any],
    map_metric: str = "medals",
    roi_scale: str = "log",
    hier_mode: str = "treemap",
    compare_mode: str = "continents",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Render the 5 reactive outputs for Tab 2 Global & Delegation ROI."""
    kpi_html = render_kpi_cards_html(compute_geography_kpis(filtered))
    map_fig = plot_world_choropleth(
        filtered, metric=map_metric or "medals", height=218
    )
    roi_fig = plot_delegation_roi_scatter(
        filtered, scale=roi_scale or "log", height=218
    )
    hier_fig = plot_medal_hierarchy(
        filtered, mode=hier_mode or "treemap", height=196
    )
    compare_fig = plot_continental_or_compare_or_migration(
        filtered, mode=compare_mode or "continents", height=196
    )
    return kpi_html, map_fig, roi_fig, hier_fig, compare_fig


def _resolve_picker_and_profile(
    filtered: dict[str, Any],
    search_query: str = "",
    selected_code: str | None = None,
) -> tuple[Any, str]:
    choices = get_athlete_choices(filtered, search_query=search_query or "", limit=200)
    valid_codes = {code for _, code in choices}
    target_code = selected_code if (selected_code and str(selected_code) in valid_codes) else (
        choices[0][1] if choices else None
    )
    picker_update = gr.update(choices=choices, value=target_code)
    profile_html = render_athlete_profile_card_html(filtered, target_code)
    return picker_update, profile_html


def render_athletes_outputs(
    filtered: dict[str, Any],
    search_query: str = "",
    selected_code: str | None = None,
    dist_mode: str = "age_box",
    parity_mode: str = "roles",
    driver_mode: str = "lift",
) -> tuple[str, Any, str, go.Figure, go.Figure, go.Figure]:
    """Render the 6 reactive outputs for Tab 3 Athletes, Parity & Profiles."""
    kpi_html = render_kpi_cards_html(compute_athletes_kpis(filtered))
    picker_update, profile_html = _resolve_picker_and_profile(
        filtered, search_query=search_query, selected_code=selected_code
    )
    dist_fig = plot_age_height_distribution(
        filtered, mode=dist_mode or "age_box", height=204
    )
    parity_fig = plot_gender_parity_audit(
        filtered, mode=parity_mode or "roles", height=198
    )
    driver_fig = plot_medallist_drivers(
        filtered, mode=driver_mode or "lift", height=198
    )
    return kpi_html, picker_update, profile_html, dist_fig, parity_fig, driver_fig


def render_sports_outputs(
    filtered: dict[str, Any],
    dom_mode: str = "open",
    team_mode: str = "rosters",
    irm_mode: str = "by_sport",
    stage_filter: str = "finals",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    """Render the 5 reactive outputs for Tab 4 Sports, Teams & Results."""
    kpi_html = render_kpi_cards_html(compute_sports_kpis(filtered))
    dom_fig = plot_sport_dominance(
        filtered, mode=dom_mode or "open", height=215
    )
    team_fig = plot_team_ecosystem(
        filtered, mode=team_mode or "rosters", height=215
    )
    irm_fig = plot_irm_and_outcomes(
        filtered, mode=irm_mode or "by_sport", height=198
    )
    results_html = render_results_table_html(
        filtered, stage_filter=stage_filter or "finals", max_rows=25
    )
    return kpi_html, dom_fig, team_fig, irm_fig, results_html


def render_schedule_outputs(
    filtered: dict[str, Any],
    venue_region: str = "paris",
    gantt_mode: str = "spans",
    heat_mode: str = "all",
    ops_mode: str = "venues",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Render the 5 reactive outputs for Tab 5 Venues & Schedule Ops."""
    kpi_html = render_kpi_cards_html(compute_schedule_kpis(filtered))
    map_fig = plot_venue_map(
        filtered, region_view=venue_region or "paris", height=218
    )
    gantt_fig = plot_schedule_gantt(
        filtered, mode=gantt_mode or "spans", height=218
    )
    heat_fig = plot_schedule_load_heatmap(
        filtered, mode=heat_mode or "all", height=196
    )
    ops_fig = plot_venue_load_or_cancellations(
        filtered, mode=ops_mode or "venues", height=196
    )
    return kpi_html, map_fig, gantt_fig, heat_fig, ops_fig


def _skip_tuple(n: int) -> tuple[Any, ...]:
    return tuple(gr.skip() for _ in range(n))


def render_active_tab_tuple(
    active_page_id: str,
    filtered: dict[str, Any] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
    search_query: str,
    athlete_code: str | None,
    dist_mode: str,
    parity_mode: str,
    driver_mode: str,
    dom_mode: str,
    team_mode: str,
    irm_mode: str,
    stage_filter: str,
    venue_region: str,
    gantt_mode: str,
    heat_mode: str,
    ops_mode: str,
) -> tuple[Any, ...]:
    """Return 26-slot output tuple recomputing ONLY the active live analytics tab."""
    ov_u = _skip_tuple(5)
    geo_u = _skip_tuple(5)
    ath_u = _skip_tuple(6)
    sp_u = _skip_tuple(5)
    sch_u = _skip_tuple(5)

    if filtered is not None:
        if active_page_id == "analytics_overview":
            ov_u = render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)
        elif active_page_id == "analytics_geography":
            geo_u = render_geography_outputs(filtered, map_metric, roi_scale, hier_mode, compare_mode)
        elif active_page_id == "analytics_athletes":
            ath_u = render_athletes_outputs(
                filtered, search_query, athlete_code, dist_mode, parity_mode, driver_mode
            )
        elif active_page_id == "analytics_sports":
            sp_u = render_sports_outputs(filtered, dom_mode, team_mode, irm_mode, stage_filter)
        elif active_page_id == "analytics_schedule":
            sch_u = render_schedule_outputs(filtered, venue_region, gantt_mode, heat_mode, ops_mode)

    return (*ov_u, *geo_u, *ath_u, *sp_u, *sch_u)


def make_page_switch_fn(target_page_id: str) -> Callable[..., tuple[Any, ...]]:
    """Create callback switching active page, header scope pill, slicers, nav state, and active tab charts."""
    if target_page_id not in NAV_PAGES_BY_ID:
        raise KeyError(f"Unknown navigation page id: {target_page_id}")
    target = NAV_PAGES_BY_ID[target_page_id]

    def _switch(
        countries: list[str] | None,
        sports: list[str] | None,
        event_formats: list[str] | None,
        age_groups: list[str] | None,
        genders: list[str] | None,
        medal_types: list[str] | None,
        sort_by: str,
        top_right_mode: str,
        donut_mode: str,
        map_metric: str,
        roi_scale: str,
        hier_mode: str,
        compare_mode: str,
        search_query: str,
        athlete_code: str | None,
        dist_mode: str,
        parity_mode: str,
        driver_mode: str,
        dom_mode: str,
        team_mode: str,
        irm_mode: str,
        stage_filter: str,
        venue_region: str,
        gantt_mode: str,
        heat_mode: str,
        ops_mode: str,
    ) -> tuple[Any, ...]:
        if target["show_filters"]:
            filtered = _apply_filters_from_inputs(
                countries, sports, event_formats, age_groups, genders, medal_types
            )
            scope = format_filter_badge(filtered["active_filters"])
        else:
            filtered = None
            scope = ""

        header_html = build_page_header_html(target["title"], scope)
        filter_vis = gr.update(visible=bool(target["show_filters"]))
        reset_vis = gr.update(visible=bool(target["show_filters"]))
        page_updates = [
            gr.update(visible=(p["id"] == target_page_id)) for p in NAV_PAGES
        ]
        btn_updates = [
            gr.update(variant=("primary" if p["id"] == target_page_id else "secondary"))
            for p in NAV_PAGES
        ]
        tab_updates = render_active_tab_tuple(
            target_page_id,
            filtered,
            sort_by,
            top_right_mode,
            donut_mode,
            map_metric,
            roi_scale,
            hier_mode,
            compare_mode,
            search_query,
            athlete_code,
            dist_mode,
            parity_mode,
            driver_mode,
            dom_mode,
            team_mode,
            irm_mode,
            stage_filter,
            venue_region,
            gantt_mode,
            heat_mode,
            ops_mode,
        )
        return (
            target_page_id,
            header_html,
            filter_vis,
            reset_vis,
            *page_updates,
            *btn_updates,
            *tab_updates,
        )

    return _switch


def build_overview_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, str]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = format_filter_badge(filtered["active_filters"])
    header_html = build_page_header_html("Executive Overview", scope_label)
    return (header_html, *render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode))


def build_overview_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)


def build_geography_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, go.Figure]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = format_filter_badge(filtered["active_filters"])
    header_html = build_page_header_html("Global & Delegation ROI", scope_label)
    return (header_html, *render_geography_outputs(filtered, map_metric, roi_scale, hier_mode, compare_mode))


def build_geography_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_geography_outputs(filtered, map_metric, roi_scale, hier_mode, compare_mode)


def build_athletes_search_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    search_query: str,
    current_code: str | None,
) -> tuple[Any, str]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return _resolve_picker_and_profile(filtered, search_query=search_query, selected_code=current_code)


def build_athletes_profile_only_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    selected_code: str | None,
) -> str:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_athlete_profile_card_html(filtered, selected_code)


def build_athletes_charts_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    dist_mode: str,
    parity_mode: str,
    driver_mode: str,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    dist_fig = plot_age_height_distribution(filtered, mode=dist_mode or "age_box", height=204)
    parity_fig = plot_gender_parity_audit(filtered, mode=parity_mode or "roles", height=198)
    driver_fig = plot_medallist_drivers(filtered, mode=driver_mode or "lift", height=198)
    return dist_fig, parity_fig, driver_fig


def build_sports_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    dom_mode: str,
    team_mode: str,
    irm_mode: str,
    stage_filter: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_sports_outputs(filtered, dom_mode, team_mode, irm_mode, stage_filter)


def build_schedule_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    venue_region: str,
    gantt_mode: str,
    heat_mode: str,
    ops_mode: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_schedule_outputs(filtered, venue_region, gantt_mode, heat_mode, ops_mode)


def build_global_slicer_update(
    active_page_id: str,
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
    search_query: str,
    athlete_code: str | None,
    dist_mode: str,
    parity_mode: str,
    driver_mode: str,
    dom_mode: str,
    team_mode: str,
    irm_mode: str,
    stage_filter: str,
    venue_region: str,
    gantt_mode: str,
    heat_mode: str,
    ops_mode: str,
) -> tuple[Any, ...]:
    """Update header scope pill and recompute only the currently visible live tab."""
    page = NAV_PAGES_BY_ID.get(active_page_id, NAV_PAGES_BY_ID[DEFAULT_PAGE_ID])
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = (
        format_filter_badge(filtered["active_filters"]) if page["show_filters"] else ""
    )
    header_html = build_page_header_html(page["title"], scope_label)
    tab_updates = render_active_tab_tuple(
        active_page_id,
        filtered,
        sort_by,
        top_right_mode,
        donut_mode,
        map_metric,
        roi_scale,
        hier_mode,
        compare_mode,
        search_query,
        athlete_code,
        dist_mode,
        parity_mode,
        driver_mode,
        dom_mode,
        team_mode,
        irm_mode,
        stage_filter,
        venue_region,
        gantt_mode,
        heat_mode,
        ops_mode,
    )
    return (header_html, *tab_updates)


def build_slicers_bar(filter_options: dict[str, Any]) -> dict[str, Any]:
    """Compact full-width 6-slicer row sitting directly below the flush-top title."""
    medal_choices = [
        ("G", "Gold Medal"),
        ("S", "Silver Medal"),
        ("B", "Bronze Medal"),
    ]
    with gr.Row(elem_classes=["slicers-row"]):
        countries = gr.Dropdown(
            choices=filter_options["countries"],
            value=[],
            multiselect=True,
            label="Country (NOC)",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=130,
        )
        sports = gr.Dropdown(
            choices=filter_options["sports"],
            value=[],
            multiselect=True,
            label="Sport",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=120,
        )
        event_formats = gr.Dropdown(
            choices=filter_options["event_formats"],
            value=[],
            multiselect=True,
            label="Event Format",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=120,
        )
        age_groups = gr.Dropdown(
            choices=filter_options["age_groups"],
            value=[],
            multiselect=True,
            label="Age Group",
            container=True,
            elem_classes=["slicer-dd"],
            scale=1,
            min_width=105,
        )
        genders = gr.Dropdown(
            choices=filter_options["genders"],
            value=[],
            multiselect=True,
            label="Gender",
            container=True,
            elem_classes=["slicer-dd"],
            scale=1,
            min_width=105,
        )
        medal_types = gr.CheckboxGroup(
            choices=medal_choices,
            value=list(filter_options["medal_types"]),
            label="Medal Type",
            container=True,
            elem_classes=["medal-slicer"],
            scale=0,
            min_width=140,
        )
    return {
        "countries": countries,
        "sports": sports,
        "event_formats": event_formats,
        "age_groups": age_groups,
        "genders": genders,
        "medal_types": medal_types,
    }


def build_overview_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 1 Executive Overview — Layout A (3-Panel Hero)."""
    kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_overview_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["hero-layout-row"]):
        with gr.Column(scale=5, elem_classes=["hero-left-col", "viz-card"]):
            sort_by = gr.Radio(
                choices=[("Gold-First", "olympic"), ("Total", "total")],
                value="olympic",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic", height=414
                ),
                show_label=False,
                container=False,
            )

        with gr.Column(scale=7, elem_classes=["hero-right-col"]):
            with gr.Column(elem_classes=["hero-right-top", "viz-card"]):
                top_right_mode = gr.Radio(
                    choices=[("Daily Pace", "daily"), ("Solo vs. Team", "format")],
                    value="daily",
                    show_label=False,
                    container=False,
                    elem_classes=["inline-sort-toggle"],
                )
                top_right_plot = gr.Plot(
                    value=plot_daily_medals_or_format(
                        initial_filtered, mode="daily", height=198
                    ),
                    show_label=False,
                    container=False,
                )

            with gr.Row(elem_classes=["hero-right-bottom"]):
                with gr.Column(scale=4, elem_classes=["viz-card"]):
                    donut_mode = gr.Radio(
                        choices=[
                            ("Tier", "tier"),
                            ("Continent", "continent"),
                            ("Format", "format"),
                        ],
                        value="tier",
                        show_label=False,
                        container=False,
                        elem_classes=["inline-sort-toggle"],
                    )
                    donut_plot = gr.Plot(
                        value=plot_medal_distribution_donut(
                            initial_filtered, mode="tier", height=198
                        ),
                        show_label=False,
                        container=False,
                    )
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    stars_html = gr.HTML(
                        value=render_top_stars_table_html(initial_filtered, top_n=6)
                    )

    return {
        "kpi_html": kpi_html,
        "sort_by": sort_by,
        "top_right_mode": top_right_mode,
        "donut_mode": donut_mode,
        "top_bar_plot": top_bar_plot,
        "top_right_plot": top_right_plot,
        "donut_plot": donut_plot,
        "stars_html": stars_html,
    }


def build_geography_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 2 Global & Delegation ROI: 5 KPIs + 2x2 executive visual grid."""
    geo_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_geography_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            map_metric = gr.Radio(
                choices=[
                    ("Medals", "medals"),
                    ("ROI/100", "roi"),
                    ("Athletes", "athletes"),
                ],
                value="medals",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            map_plot = gr.Plot(
                value=plot_world_choropleth(
                    initial_filtered, metric="medals", height=218
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            roi_scale = gr.Radio(
                choices=[("Log", "log"), ("Linear", "linear")],
                value="log",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            roi_plot = gr.Plot(
                value=plot_delegation_roi_scatter(
                    initial_filtered, scale="log", height=218
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            hier_mode = gr.Radio(
                choices=[("Treemap", "treemap"), ("Sunburst", "sunburst")],
                value="treemap",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            hier_plot = gr.Plot(
                value=plot_medal_hierarchy(
                    initial_filtered, mode="treemap", height=196
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            compare_mode = gr.Radio(
                choices=[
                    ("Continents", "continents"),
                    ("NOC Compare", "noc_compare"),
                    ("Talent Flow", "migration"),
                ],
                value="continents",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            compare_plot = gr.Plot(
                value=plot_continental_or_compare_or_migration(
                    initial_filtered, mode="continents", height=196
                ),
                show_label=False,
                container=False,
            )

    return {
        "kpi_html": geo_kpi_html,
        "map_metric": map_metric,
        "roi_scale": roi_scale,
        "hier_mode": hier_mode,
        "compare_mode": compare_mode,
        "map_plot": map_plot,
        "roi_plot": roi_plot,
        "hier_plot": hier_plot,
        "compare_plot": compare_plot,
    }


def build_athletes_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 3 Athletes, Parity & Profiles: 5 KPIs + Profile Card + Distributions + Parity + Drivers."""
    ath_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_athletes_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )
    init_choices = get_athlete_choices(initial_filtered, search_query="", limit=200)
    init_code = init_choices[0][1] if init_choices else None

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            with gr.Row(elem_classes=["ath-search-row"]):
                search_query = gr.Textbox(
                    value="",
                    placeholder="Search athlete, NOC, sport…",
                    show_label=False,
                    container=False,
                    elem_classes=["ath-search-box"],
                    scale=4,
                    min_width=120,
                )
                athlete_picker = gr.Dropdown(
                    choices=init_choices,
                    value=init_code,
                    multiselect=False,
                    show_label=False,
                    container=False,
                    elem_classes=["ath-picker-dd"],
                    scale=6,
                    min_width=150,
                )
            profile_html = gr.HTML(
                value=render_athlete_profile_card_html(initial_filtered, init_code),
                elem_classes=["ath-card-wrap"],
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            dist_mode = gr.Radio(
                choices=[
                    ("Age Box", "age_box"),
                    ("Violin", "age_violin"),
                    ("Height", "height_box"),
                ],
                value="age_box",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            dist_plot = gr.Plot(
                value=plot_age_height_distribution(
                    initial_filtered, mode="age_box", height=204
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            parity_mode = gr.Radio(
                choices=[("Roles", "roles"), ("By Sport", "by_sport")],
                value="roles",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            parity_plot = gr.Plot(
                value=plot_gender_parity_audit(
                    initial_filtered, mode="roles", height=198
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            driver_mode = gr.Radio(
                choices=[("Feature Lift", "lift"), ("Age Curve", "age_curve")],
                value="lift",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            driver_plot = gr.Plot(
                value=plot_medallist_drivers(
                    initial_filtered, mode="lift", height=198
                ),
                show_label=False,
                container=False,
            )

    return {
        "kpi_html": ath_kpi_html,
        "search_query": search_query,
        "athlete_picker": athlete_picker,
        "profile_html": profile_html,
        "dist_mode": dist_mode,
        "parity_mode": parity_mode,
        "driver_mode": driver_mode,
        "dist_plot": dist_plot,
        "parity_plot": parity_plot,
        "driver_plot": driver_plot,
    }


def build_sports_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 4 Sports, Teams & Results: 5 KPIs + Dominance + Teams + IRM + Results Table."""
    sp_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_sports_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            dom_mode = gr.Radio(
                choices=[
                    ("Most Open", "open"),
                    ("Concentrated", "concentrated"),
                    ("Volume", "volume"),
                ],
                value="open",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            dom_plot = gr.Plot(
                value=plot_sport_dominance(
                    initial_filtered, mode="open", height=215
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            team_mode = gr.Radio(
                choices=[("Rosters", "rosters"), ("Format Mix", "format_mix")],
                value="rosters",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            team_plot = gr.Plot(
                value=plot_team_ecosystem(
                    initial_filtered, mode="rosters", height=215
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            irm_mode = gr.Radio(
                choices=[
                    ("By Sport", "by_sport"),
                    ("IRM Codes", "irm_types"),
                    ("Qual Marks", "qual_marks"),
                ],
                value="by_sport",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            irm_plot = gr.Plot(
                value=plot_irm_and_outcomes(
                    initial_filtered, mode="by_sport", height=198
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            stage_filter = gr.Radio(
                choices=[
                    ("Finals", "finals"),
                    ("Semis", "semis"),
                    ("IRM", "irm"),
                    ("All", "all"),
                ],
                value="finals",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            results_html = gr.HTML(
                value=render_results_table_html(
                    initial_filtered, stage_filter="finals", max_rows=25
                )
            )

    return {
        "kpi_html": sp_kpi_html,
        "dom_mode": dom_mode,
        "team_mode": team_mode,
        "irm_mode": irm_mode,
        "stage_filter": stage_filter,
        "dom_plot": dom_plot,
        "team_plot": team_plot,
        "irm_plot": irm_plot,
        "results_html": results_html,
    }


def build_schedule_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 5 Venues & Schedule Ops: 5 KPIs + Venue Map + Gantt + Heatmap + Load/Cancellations."""
    sch_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_schedule_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            venue_region = gr.Radio(
                choices=[
                    ("Paris", "paris"),
                    ("France", "france"),
                    ("Tahiti", "tahiti"),
                ],
                value="paris",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            map_plot = gr.Plot(
                value=plot_venue_map(
                    initial_filtered, region_view="paris", height=218
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            gantt_mode = gr.Radio(
                choices=[("Gantt", "spans"), ("Daily Pace", "daily")],
                value="spans",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            gantt_plot = gr.Plot(
                value=plot_schedule_gantt(
                    initial_filtered, mode="spans", height=218
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            heat_mode = gr.Radio(
                choices=[("All Sessions", "all"), ("Medal Only", "medal")],
                value="all",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            heat_plot = gr.Plot(
                value=plot_schedule_load_heatmap(
                    initial_filtered, mode="all", height=196
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            ops_mode = gr.Radio(
                choices=[("Top Venues", "venues"), ("Cancelled", "cancellations")],
                value="venues",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            ops_plot = gr.Plot(
                value=plot_venue_load_or_cancellations(
                    initial_filtered, mode="venues", height=196
                ),
                show_label=False,
                container=False,
            )

    return {
        "kpi_html": sch_kpi_html,
        "venue_region": venue_region,
        "gantt_mode": gantt_mode,
        "heat_mode": heat_mode,
        "ops_mode": ops_mode,
        "map_plot": map_plot,
        "gantt_plot": gantt_plot,
        "heat_plot": heat_plot,
        "ops_plot": ops_plot,
    }


def build_placeholder_page(page_id: str) -> None:
    """Clean executive placeholder card for upcoming ML pages."""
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
