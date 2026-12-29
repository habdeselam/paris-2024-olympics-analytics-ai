"""Reusable Power BI–grade HTML and Gradio UI presentation components."""

import html
from typing import Any

import gradio as gr


def render_kpi_cards_html(kpis: list[dict[str, Any]]) -> str:
    """Render 4–5 executive KPI cards with non-truncated labels, chips & micro-context."""
    cards_html: list[str] = []
    for kpi in kpis:
        chip = kpi.get("chip")
        tone = str(kpi.get("chip_tone", "neutral"))
        if tone not in ("neutral", "teal", "gold", "alert", "crimson"):
            tone = "neutral"
        if tone == "crimson":
            tone = "alert"
        chip_html = (
            f'<span class="kpi-chip kpi-chip--{tone}">{html.escape(str(chip))}</span>'
            if chip
            else ""
        )
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-head">'
            f'<span class="kpi-label">{html.escape(str(kpi["title"]))}</span>'
            f"{chip_html}"
            f"</div>"
            f'<div class="kpi-value">{html.escape(str(kpi["value_fmt"]))}</div>'
            f'<div class="kpi-sub">{html.escape(str(kpi["subtitle"]))}</div>'
            f"</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards_html)}</div>'


def render_active_filter_chips_html(
    active_filters: dict[str, Any],
    filtered: dict[str, Any] | None = None,
) -> str:
    """Render dismissible active filter chips, or a clean unfiltered scope summary."""
    chips: list[tuple[str, str, str]] = []
    for code in active_filters.get("countries", []):
        chips.append(("countries", str(code), f"NOC: {code}"))
    for sp in active_filters.get("sports", []):
        chips.append(("sports", str(sp), f"Sport: {sp}"))
    if active_filters.get("is_format_filtered"):
        for fmt in active_filters.get("event_formats", []):
            chips.append(("event_formats", str(fmt), f"Format: {fmt}"))
    if active_filters.get("is_age_filtered"):
        for ag in active_filters.get("age_groups", []):
            chips.append(("age_groups", str(ag), f"Age: {ag}"))
    if active_filters.get("is_gender_filtered"):
        for g in active_filters.get("genders", []):
            chips.append(("genders", str(g), f"Division: {g}"))
    if active_filters.get("is_medal_filtered"):
        active_meds = set(active_filters.get("medal_types", []))
        if not active_meds:
            chips.append(("medal_types", "ALL_NONE", "Medals: None selected"))
        else:
            for mt in active_filters.get("medal_types", []):
                short = str(mt).replace(" Medal", "")
                chips.append(("medal_types", str(mt), f"Medal: {short}"))

    if not chips:
        if filtered is not None:
            n_ath = len(filtered.get("athletes", []))
            n_noc = len(filtered.get("countries_summary", []))
            n_med = len(filtered.get("medals", []))
            summary = f"All Paris 2024 · {n_ath:,} athletes · {n_noc:,} NOCs · {n_med:,} medals"
        else:
            summary = "All Paris 2024 · No active filters"
        return (
            '<div class="active-chips-bar is-empty">'
            f'<span class="chips-scope-note">{html.escape(summary)}</span>'
            "</div>"
        )

    chip_html = "".join(
        f'<span class="filter-chip">'
        f"<span>{html.escape(label)}</span>"
        f'<button type="button" class="filter-chip-x" '
        f'data-dim="{html.escape(dim)}" data-val="{html.escape(val)}" '
        f'aria-label="Remove filter {html.escape(label)}" title="Remove filter">&times;</button>'
        f"</span>"
        for dim, val, label in chips
    )
    return (
        '<div class="active-chips-bar">'
        '<span class="chips-prefix">Active Filters:</span>'
        f'<div class="chips-list">{chip_html}</div>'
        "</div>"
    )


def card_header(
    title: str,
    subtitle: str = "",
    choices: list[tuple[str, str]] | None = None,
    value: str | None = None,
) -> gr.Radio | None:
    """Wrap-safe executive card header with title, optional unit subtitle & right toggle pills."""
    sub_html = f'<div class="card-subtitle">{html.escape(subtitle)}</div>' if subtitle else ""
    with gr.Row(elem_classes=["card-header"]):
        gr.HTML(
            value=(
                '<div class="card-title-block">'
                f'<div class="card-title" title="{html.escape(title)}">{html.escape(title)}</div>'
                f"{sub_html}"
                "</div>"
            ),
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


def render_exec_table_html(
    headers: list[dict[str, Any]],
    rows: list[list[dict[str, Any]]],
    *,
    meta_text: str = "",
    empty_msg: str = "No rows match the current filter selection.",
    max_height_px: int = 380,
) -> str:
    """Render an executive data table with sticky headers, pinned identifier column & tabular-nums."""
    meta_html = f'<div class="table-meta-bar">{html.escape(meta_text)}</div>' if meta_text else ""
    if not rows:
        return f'<div class="exec-table-card">{meta_html}<div class="table-empty">{html.escape(empty_msg)}</div></div>'

    th_parts: list[str] = []
    for h in headers:
        cls_list: list[str] = []
        if h.get("align") == "right":
            cls_list.append("num")
        elif h.get("align") == "center":
            cls_list.append("badge-col")
        if h.get("pin"):
            cls_list.append("col-pin")
        cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""
        style_parts: list[str] = []
        if h.get("min_w"):
            style_parts.append(f"min-width:{h['min_w']}")
        if h.get("width"):
            style_parts.append(f"width:{h['width']}")
        style_attr = f' style="{";".join(style_parts)}"' if style_parts else ""
        th_parts.append(f"<th{cls_attr}{style_attr}>{html.escape(str(h['label']))}</th>")

    tr_parts: list[str] = []
    for r in rows:
        td_parts: list[str] = []
        for idx, cell in enumerate(r):
            h = headers[idx]
            cls_list = []
            if h.get("align") == "right":
                cls_list.append("num")
            elif h.get("align") == "center":
                cls_list.append("badge-col")
            if h.get("pin"):
                cls_list.append("col-pin")
            if cell.get("class"):
                cls_list.append(str(cell["class"]))
            cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""
            title_attr = f' title="{html.escape(str(cell["title"]))}"' if cell.get("title") else ""
            content = str(cell["html"]) if "html" in cell else html.escape(str(cell.get("text", "—")))
            td_parts.append(f"<td{cls_attr}{title_attr}>{content}</td>")
        tr_parts.append(f"<tr>{''.join(td_parts)}</tr>")

    return (
        '<div class="exec-table-card">'
        f"{meta_html}"
        f'<div class="exec-table-scroll" style="max-height:{int(max_height_px)}px;">'
        '<table class="exec-table">'
        f'<thead><tr>{"".join(th_parts)}</tr></thead>'
        f'<tbody>{"".join(tr_parts)}</tbody>'
        "</table></div></div>"
    )
