"""Modular Power BI–style shell, flex card headers, eager tabs, and instant JS switching."""

import html
import json
from typing import Any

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
    format_filter_badge,
    get_filtered_datasets,
    make_filter_key,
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

INITIAL_RESIZE_JS = """() => {
  const fitPlots = (root) => {
    if (!window.Plotly) return;
    const scope = root || document.querySelector(".page-body.page-active") || document;
    scope.querySelectorAll('[data-testid="plotly"].js-plotly-plot').forEach((gd) => {
      const box = gd.parentElement || gd;
      const rect = box.getBoundingClientRect();
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      if (w < 60 || h < 60) return;
      const curW = Math.floor(gd._fullLayout?.width || 0);
      const curH = Math.floor(gd._fullLayout?.height || 0);
      if (Math.abs(curW - w) > 2 || Math.abs(curH - h) > 2) {
        try {
          window.Plotly.relayout(gd, { width: w, height: h });
        } catch (e) {
          try { window.Plotly.Plots.resize(gd); } catch (_) {}
        }
      }
    });
  };
  window.__parisFitPlots = fitPlots;

  const syncSidebarAria = () => {
    const shell = document.querySelector(".app-shell");
    const btn = document.getElementById("sidebar-toggle-btn");
    if (!shell || !btn) return;
    const expanded = window.innerWidth >= 960
      ? !shell.classList.contains("sidebar-collapsed")
      : shell.classList.contains("sidebar-open");
    btn.setAttribute("aria-expanded", expanded ? "true" : "false");
  };

  if (!window.__parisSidebarReady) {
    window.__parisSidebarReady = true;
    document.addEventListener("click", (evt) => {
      const btn = evt.target && evt.target.closest ? evt.target.closest("#sidebar-toggle-btn") : null;
      if (!btn) return;
      const shell = document.querySelector(".app-shell");
      if (!shell) return;
      if (window.innerWidth >= 960) {
        shell.classList.toggle("sidebar-collapsed");
      } else {
        shell.classList.toggle("sidebar-open");
      }
      syncSidebarAria();
      setTimeout(() => fitPlots(), 220);
    });
    window.addEventListener("resize", () => syncSidebarAria());
  }
  syncSidebarAria();

  if (!window.__parisObserversReady) {
    window.__parisObserversReady = true;
    let resizeTimer = null;
    const scheduleFit = (delay = 40) => {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => fitPlots(), delay);
    };
    const ws = document.querySelector(".main-workspace") || document.body;
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => scheduleFit(40));
      ro.observe(ws);
    }
    if (window.MutationObserver) {
      const mo = new MutationObserver(() => scheduleFit(60));
      mo.observe(ws, { childList: true, subtree: true });
    }
    window.addEventListener("resize", () => scheduleFit(50));
  }

  requestAnimationFrame(() => fitPlots());
  [120, 350, 700, 1200].forEach((ms) => setTimeout(() => fitPlots(), ms));
}"""


def make_page_switch_js(target_page_id: str) -> str:
    """Pure client-side <5 ms tab switcher (zero Python round-trip)."""
    target = NAV_PAGES_BY_ID[target_page_id]
    pid_json = json.dumps(target_page_id)
    title_json = json.dumps(f"{target['title']} — Paris 2024 Olympic Games")
    show_json = "true" if target["show_filters"] else "false"
    return f"""() => {{
  const pid = {pid_json};
  const titleText = {title_json};
  const showFilters = {show_json};
  document.querySelectorAll(".page-body").forEach((el) => {{
    const match = el.id === "page-" + pid;
    el.classList.toggle("page-active", match);
    el.classList.toggle("page-inactive", !match);
  }});
  document.querySelectorAll(".side-nav .nav-btn").forEach((el) => {{
    const match = el.id === "nav-" + pid || (el.closest && el.closest("[id]")?.id === "nav-" + pid);
    el.classList.toggle("nav-active", match);
  }});
  if (window.innerWidth < 960) {{
    const shell = document.querySelector(".app-shell");
    if (shell) shell.classList.remove("sidebar-open");
    const btn = document.getElementById("sidebar-toggle-btn");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }}
  const titleEl = document.getElementById("exec-page-title");
  if (titleEl) titleEl.textContent = titleText;
  const sw = document.getElementById("slicers-wrapper");
  if (sw) sw.style.display = showFilters ? "" : "none";
  const rb = document.getElementById("reset-slicer-btn");
  if (rb) rb.style.display = showFilters ? "" : "none";
  const sp = document.getElementById("exec-scope-pill");
  if (sp) sp.style.display = showFilters ? "" : "none";
  const resizePlots = () => {{
    const container = document.getElementById("page-" + pid);
    if (window.__parisFitPlots && container) {{
      window.__parisFitPlots(container);
    }} else if (container && window.Plotly) {{
      container.querySelectorAll(".js-plotly-plot").forEach((gd) => {{
        try {{ window.Plotly.Plots.resize(gd); }} catch (e) {{}}
      }});
      window.dispatchEvent(new Event("resize"));
    }} else {{
      window.dispatchEvent(new Event("resize"));
    }}
  }};
  requestAnimationFrame(resizePlots);
  setTimeout(resizePlots, 60);
  setTimeout(resizePlots, 200);
  setTimeout(resizePlots, 450);
}}"""


def build_scope_pill_html(scope_label: str) -> str:
    return f'<span id="exec-scope-pill" class="scope-pill">{html.escape(scope_label)}</span>'


def _card_header(
    title: str,
    choices: list[tuple[str, str]] | None = None,
    value: str | None = None,
) -> gr.Radio | None:
    """Dedicated flex header bar with title on left and optional toggle pills on right."""
    with gr.Row(elem_classes=["card-header"]):
        gr.HTML(
            value=f'<div class="card-title" title="{html.escape(title)}">{html.escape(title)}</div>',
            elem_classes=["card-title-wrap"],
        )
        if choices is not None:
            return gr.Radio(
                choices=choices,
                value=value,
                show_label=False,
                container=False,
                elem_classes=["card-toggle"],
                scale=0,
                min_width=40,
            )
    return None


def build_vertical_navbar() -> dict[str, gr.Button]:
    """Always-visible flat left rail with Analytics & Machine Learning sections."""
    gr.HTML(value=build_sidebar_brand_html())
    buttons: dict[str, gr.Button] = {}

    gr.HTML(value='<div class="nav-section-label">Analytics</div>')
    for page in NAV_PAGES:
        if page["section"] != "Analytics":
            continue
        is_default = page["id"] == DEFAULT_PAGE_ID
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="secondary",
            size="sm",
            elem_id=f"nav-{page['id']}",
            elem_classes=["nav-btn", "nav-active"] if is_default else ["nav-btn"],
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
            elem_id=f"nav-{page['id']}",
            elem_classes=["nav-btn"],
        )

    with gr.Column(elem_classes=["nav-guide-wrap"]):
        gr.HTML(value=build_sidebar_footer_html())
    return buttons


def _get_cached_filtered(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
) -> dict[str, Any]:
    key = make_filter_key(
        countries,
        sports,
        event_formats,
        age_groups,
        genders,
        [] if medal_types is None else medal_types,
    )
    return get_filtered_datasets(*key)


def render_overview_outputs(
    filtered: dict[str, Any],
    sort_by: str = "olympic",
    top_right_mode: str = "daily",
    donut_mode: str = "tier",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    kpi_html = render_kpi_cards_html(compute_overview_kpis(filtered))
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=10, sort_by=sort_by or "olympic", height=None
    )
    top_right_fig = plot_daily_medals_or_format(
        filtered, mode=top_right_mode or "daily", height=None
    )
    donut_fig = plot_medal_distribution_donut(
        filtered, mode=donut_mode or "tier", height=None
    )
    stars_html = render_top_stars_table_html(filtered, top_n=8)
    return kpi_html, top_bar_fig, top_right_fig, donut_fig, stars_html


def render_geography_outputs(
    filtered: dict[str, Any],
    map_metric: str = "medals",
    roi_scale: str = "log",
    hier_mode: str = "treemap",
    compare_mode: str = "continents",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    kpi_html = render_kpi_cards_html(compute_geography_kpis(filtered))
    map_fig = plot_world_choropleth(
        filtered, metric=map_metric or "medals", height=None
    )
    roi_fig = plot_delegation_roi_scatter(
        filtered, scale=roi_scale or "log", height=None
    )
    hier_fig = plot_medal_hierarchy(
        filtered, mode=hier_mode or "treemap", height=None
    )
    compare_fig = plot_continental_or_compare_or_migration(
        filtered, mode=compare_mode or "continents", height=None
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
    kpi_html = render_kpi_cards_html(compute_athletes_kpis(filtered))
    picker_update, profile_html = _resolve_picker_and_profile(
        filtered, search_query=search_query, selected_code=selected_code
    )
    dist_fig = plot_age_height_distribution(
        filtered, mode=dist_mode or "age_box", height=None
    )
    parity_fig = plot_gender_parity_audit(
        filtered, mode=parity_mode or "roles", height=None
    )
    driver_fig = plot_medallist_drivers(
        filtered, mode=driver_mode or "lift", height=None
    )
    return kpi_html, picker_update, profile_html, dist_fig, parity_fig, driver_fig


def render_sports_outputs(
    filtered: dict[str, Any],
    dom_mode: str = "open",
    team_mode: str = "rosters",
    irm_mode: str = "by_sport",
    stage_filter: str = "finals",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    kpi_html = render_kpi_cards_html(compute_sports_kpis(filtered))
    dom_fig = plot_sport_dominance(
        filtered, mode=dom_mode or "open", height=None
    )
    team_fig = plot_team_ecosystem(
        filtered, mode=team_mode or "rosters", height=None
    )
    irm_fig = plot_irm_and_outcomes(
        filtered, mode=irm_mode or "by_sport", height=None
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
    kpi_html = render_kpi_cards_html(compute_schedule_kpis(filtered))
    map_fig = plot_venue_map(
        filtered, region_view=venue_region or "paris", height=None
    )
    gantt_fig = plot_schedule_gantt(
        filtered, mode=gantt_mode or "spans", height=None
    )
    heat_fig = plot_schedule_load_heatmap(
        filtered, mode=heat_mode or "all", height=None
    )
    ops_fig = plot_venue_load_or_cancellations(
        filtered, mode=ops_mode or "venues", height=None
    )
    return kpi_html, map_fig, gantt_fig, heat_fig, ops_fig


def build_global_slicer_update_all(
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
    """Update scope pill and all 5 eager analytics tabs so switching stays <5 ms instant."""
    filtered = _get_cached_filtered(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_html = build_scope_pill_html(format_filter_badge(filtered["active_filters"]))
    ov_u = render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)
    geo_u = render_geography_outputs(filtered, map_metric, roi_scale, hier_mode, compare_mode)
    ath_u = render_athletes_outputs(
        filtered, search_query, athlete_code, dist_mode, parity_mode, driver_mode
    )
    sp_u = render_sports_outputs(filtered, dom_mode, team_mode, irm_mode, stage_filter)
    sch_u = render_schedule_outputs(filtered, venue_region, gantt_mode, heat_mode, ops_mode)
    return (scope_html, *ov_u, *geo_u, *ath_u, *sp_u, *sch_u)


# ---------- Surgical 1-Plot Local Toggle Callbacks (0.0 ms cache hit) ----------

def update_ov_top_bar(c, s, ef, ag, g, m, sort_by: str) -> go.Figure:
    return plot_top_countries_medals(_get_cached_filtered(c, s, ef, ag, g, m), top_n=10, sort_by=sort_by or "olympic", height=None)


def update_ov_top_right(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_daily_medals_or_format(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "daily", height=None)


def update_ov_donut(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medal_distribution_donut(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "tier", height=None)


def update_geo_map(c, s, ef, ag, g, m, metric: str) -> go.Figure:
    return plot_world_choropleth(_get_cached_filtered(c, s, ef, ag, g, m), metric=metric or "medals", height=None)


def update_geo_roi(c, s, ef, ag, g, m, scale: str) -> go.Figure:
    return plot_delegation_roi_scatter(_get_cached_filtered(c, s, ef, ag, g, m), scale=scale or "log", height=None)


def update_geo_hier(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medal_hierarchy(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "treemap", height=None)


def update_geo_compare(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_continental_or_compare_or_migration(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "continents", height=None)


def build_athletes_search_update(c, s, ef, ag, g, m, search_query: str, current_code: str | None) -> tuple[Any, str]:
    return _resolve_picker_and_profile(_get_cached_filtered(c, s, ef, ag, g, m), search_query=search_query, selected_code=current_code)


def build_athletes_profile_only_update(c, s, ef, ag, g, m, selected_code: str | None) -> str:
    return render_athlete_profile_card_html(_get_cached_filtered(c, s, ef, ag, g, m), selected_code)


def update_ath_dist(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_age_height_distribution(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "age_box", height=None)


def update_ath_parity(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_gender_parity_audit(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "roles", height=None)


def update_ath_driver(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medallist_drivers(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "lift", height=None)


def update_sp_dom(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_sport_dominance(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "open", height=None)


def update_sp_team(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_team_ecosystem(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "rosters", height=None)


def update_sp_irm(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_irm_and_outcomes(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "by_sport", height=None)


def update_sp_results(c, s, ef, ag, g, m, stage_filter: str) -> str:
    return render_results_table_html(_get_cached_filtered(c, s, ef, ag, g, m), stage_filter=stage_filter or "finals", max_rows=25)


def update_sch_map(c, s, ef, ag, g, m, region: str) -> go.Figure:
    return plot_venue_map(_get_cached_filtered(c, s, ef, ag, g, m), region_view=region or "paris", height=None)


def update_sch_gantt(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_schedule_gantt(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "spans", height=None)


def update_sch_heat(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_schedule_load_heatmap(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "all", height=None)


def update_sch_ops(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_venue_load_or_cancellations(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "venues", height=None)


def build_slicers_bar(filter_options: dict[str, Any]) -> dict[str, Any]:
    """Compact full-width 6-slicer row sitting directly below the flush-top title."""
    medal_choices = [
        ("G", "Gold Medal"),
        ("S", "Silver Medal"),
        ("B", "Bronze Medal"),
    ]
    with gr.Row(elem_classes=["slicers-row"]):
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            countries = gr.Dropdown(
                choices=filter_options["countries"],
                value=[],
                multiselect=True,
                label="Country (NOC)",
                container=True,
                elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            sports = gr.Dropdown(
                choices=filter_options["sports"],
                value=[],
                multiselect=True,
                label="Sport",
                container=True,
                elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            event_formats = gr.Dropdown(
                choices=filter_options["event_formats"],
                value=[],
                multiselect=True,
                label="Event Format",
                container=True,
                elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            age_groups = gr.Dropdown(
                choices=filter_options["age_groups"],
                value=[],
                multiselect=True,
                label="Age Group",
                container=True,
                elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            genders = gr.Dropdown(
                choices=filter_options["genders"],
                value=[],
                multiselect=True,
                label="Gender",
                container=True,
                elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            medal_types = gr.CheckboxGroup(
                choices=medal_choices,
                value=list(filter_options["medal_types"]),
                label="Medal Type",
                container=True,
                elem_classes=["medal-slicer"],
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
    """Tab 1 Executive Overview — eager pre-rendered full-width visuals."""
    kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_overview_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["hero-layout-row"]):
        with gr.Column(scale=5, elem_classes=["hero-left-col", "viz-card"]):
            sort_by = _card_header(
                "Top 10 Medal Standings",
                [("Gold-First", "olympic"), ("Total", "total")],
                "olympic",
            )
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic", height=None
                ),
                show_label=False,
                container=False,
            )

        with gr.Column(scale=7, elem_classes=["hero-right-col"]):
            with gr.Column(elem_classes=["hero-right-top", "viz-card"]):
                top_right_mode = _card_header(
                    "Daily Medals & Format Mix",
                    [("Daily Pace", "daily"), ("Solo vs. Team", "format")],
                    "daily",
                )
                top_right_plot = gr.Plot(
                    value=plot_daily_medals_or_format(
                        initial_filtered, mode="daily", height=None
                    ),
                    show_label=False,
                    container=False,
                )

            with gr.Row(elem_classes=["hero-right-bottom"]):
                with gr.Column(scale=4, elem_classes=["viz-card"]):
                    donut_mode = _card_header(
                        "Medal Share",
                        [("Tier", "tier"), ("Cont.", "continent"), ("Fmt", "format")],
                        "tier",
                    )
                    donut_plot = gr.Plot(
                        value=plot_medal_distribution_donut(
                            initial_filtered, mode="tier", height=None
                        ),
                        show_label=False,
                        container=False,
                    )
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    _card_header("Top Multi-Medal Stars")
                    stars_html = gr.HTML(
                        value=render_top_stars_table_html(initial_filtered, top_n=8),
                        elem_classes=["stars-card-wrap"],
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
    """Tab 2 Global & Delegation ROI — eager pre-rendered full-width visuals."""
    kpi_html, map_fig, roi_fig, hier_fig, compare_fig = render_geography_outputs(
        initial_filtered, "medals", "log", "treemap", "continents"
    )
    geo_kpi_html = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            map_metric = _card_header(
                "Global Map",
                [("Medals", "medals"), ("ROI/100", "roi"), ("Athletes", "athletes")],
                "medals",
            )
            map_plot = gr.Plot(value=map_fig, show_label=False, container=False)
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            roi_scale = _card_header(
                "Delegation ROI",
                [("Log", "log"), ("Linear", "linear")],
                "log",
            )
            roi_plot = gr.Plot(value=roi_fig, show_label=False, container=False)

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            hier_mode = _card_header(
                "Medal Hierarchy",
                [("Treemap", "treemap"), ("Sunburst", "sunburst")],
                "treemap",
            )
            hier_plot = gr.Plot(value=hier_fig, show_label=False, container=False)
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            compare_mode = _card_header(
                "Continents & Flows",
                [("Continents", "continents"), ("NOCs", "noc_compare"), ("Talent Flow", "migration")],
                "continents",
            )
            compare_plot = gr.Plot(value=compare_fig, show_label=False, container=False)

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
    """Tab 3 Athletes, Parity & Profiles — eager pre-rendered full-width visuals."""
    init_choices = get_athlete_choices(initial_filtered, search_query="", limit=200)
    init_code = init_choices[0][1] if init_choices else None
    ath_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_athletes_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            _card_header("Athlete Profile Card")
            with gr.Row(elem_classes=["ath-search-row"]):
                search_query = gr.Textbox(
                    value="",
                    placeholder="Search athlete, NOC…",
                    show_label=False,
                    container=False,
                    elem_classes=["ath-search-box"],
                    scale=4,
                    min_width=100,
                )
                athlete_picker = gr.Dropdown(
                    choices=init_choices,
                    value=init_code,
                    multiselect=False,
                    show_label=False,
                    container=False,
                    elem_classes=["ath-picker-dd"],
                    scale=6,
                    min_width=130,
                )
            profile_html = gr.HTML(
                value=render_athlete_profile_card_html(initial_filtered, init_code),
                elem_classes=["ath-card-wrap"],
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            dist_mode = _card_header(
                "Age & Height by Sport",
                [("Age Box", "age_box"), ("Violin", "age_violin"), ("Height", "height_box")],
                "age_box",
            )
            dist_plot = gr.Plot(
                value=plot_age_height_distribution(
                    initial_filtered, mode="age_box", height=None
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            parity_mode = _card_header(
                "Gender Parity Audit",
                [("Roles", "roles"), ("By Sport", "by_sport")],
                "roles",
            )
            parity_plot = gr.Plot(
                value=plot_gender_parity_audit(
                    initial_filtered, mode="roles", height=None
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            driver_mode = _card_header(
                "Medallist Drivers (ML Bridge)",
                [("Lift %", "lift"), ("Age Curve", "age_curve")],
                "lift",
            )
            driver_plot = gr.Plot(
                value=plot_medallist_drivers(
                    initial_filtered, mode="lift", height=None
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
    """Tab 4 Sports, Teams & Results — eager pre-rendered full-width visuals."""
    kpi_html, dom_fig, team_fig, irm_fig, results_val = render_sports_outputs(
        initial_filtered, "open", "rosters", "by_sport", "finals"
    )
    sp_kpi_html = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            dom_mode = _card_header(
                "Sport Dominance",
                [("Open", "open"), ("Conc.", "concentrated"), ("Volume", "volume")],
                "open",
            )
            dom_plot = gr.Plot(value=dom_fig, show_label=False, container=False)
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            team_mode = _card_header(
                "Team Ecosystem",
                [("Rosters", "rosters"), ("Format Mix", "format_mix")],
                "rosters",
            )
            team_plot = gr.Plot(value=team_fig, show_label=False, container=False)

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            irm_mode = _card_header(
                "IRM & Outcomes",
                [("By Sport", "by_sport"), ("Codes", "irm_types"), ("Qual Marks", "qual_marks")],
                "by_sport",
            )
            irm_plot = gr.Plot(value=irm_fig, show_label=False, container=False)
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            stage_filter = _card_header(
                "Stage Results",
                [("Finals", "finals"), ("Semis", "semis"), ("IRM", "irm"), ("All", "all")],
                "finals",
            )
            results_html = gr.HTML(
                value=results_val,
                elem_classes=["results-card-wrap"],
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
    """Tab 5 Venues & Schedule Ops — eager pre-rendered full-width visuals."""
    kpi_html, map_fig, gantt_fig, heat_fig, ops_fig = render_schedule_outputs(
        initial_filtered, "paris", "spans", "all", "venues"
    )
    sch_kpi_html = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            venue_region = _card_header(
                "Venue Map",
                [("Paris", "paris"), ("France", "france"), ("Tahiti", "tahiti")],
                "paris",
            )
            map_plot = gr.Plot(value=map_fig, show_label=False, container=False)
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            gantt_mode = _card_header(
                "Competition Timeline",
                [("Gantt", "spans"), ("Daily Pace", "daily")],
                "spans",
            )
            gantt_plot = gr.Plot(value=gantt_fig, show_label=False, container=False)

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            heat_mode = _card_header(
                "Peak Load (Paris Hour)",
                [("All", "all"), ("Medal Only", "medal")],
                "all",
            )
            heat_plot = gr.Plot(value=heat_fig, show_label=False, container=False)
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            ops_mode = _card_header(
                "Venues & Cancellations",
                [("Top Venues", "venues"), ("Cancelled", "cancellations")],
                "venues",
            )
            ops_plot = gr.Plot(value=ops_fig, show_label=False, container=False)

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
    """Clean editorial placeholder card for upcoming ML pages."""
    page = NAV_PAGES_BY_ID[page_id]
    bullets_html = "".join(
        f"<li style='margin:7px 0; line-height:1.45;'>{item}</li>" for item in page["bullets"]
    )
    gr.HTML(
        f"""
        <div class="placeholder-card">
            <div class="placeholder-badge">{page['status_note']}</div>
            <h3 style="margin:0 0 14px 0; color:#0F172A; font-size:18px; font-weight:700; letter-spacing:-0.02em;">
                Planned: {page['title']}
            </h3>
            <ul style="display:inline-block; text-align:left; margin:0; padding-left:20px; color:#334155; font-size:13px;">
                {bullets_html}
            </ul>
        </div>
        """
    )
