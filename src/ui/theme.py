"""Executive Power BI design tokens, CSS loader, Gradio theme, and sidebar HTML helpers."""

import html
from pathlib import Path

import gradio as gr

from src.ui.chart_theme import configure_matplotlib_theme

TOKENS: dict[str, str] = {
    "bg_canvas": "#F4F6F9",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F8FAFC",
    "border_subtle": "#E2E8F0",
    "ink_primary": "#0F172A",
    "ink_secondary": "#334155",
    "ink_muted": "#64748B",
    "brand_primary": "#0F766E",
    "medal_gold": "#D97706",
    "medal_silver": "#64748B",
    "medal_bronze": "#9A3412",
    "delta_pos": "#0F766E",
    "delta_neg": "#B91C1C",
}

_STYLES_PATH = Path(__file__).with_name("styles.css")
CUSTOM_CSS: str = _STYLES_PATH.read_text(encoding="utf-8")


def build_gradio_theme() -> gr.themes.Base:
    """Editorial light analytics theme with Inter + JetBrains Mono typography."""
    configure_matplotlib_theme()
    return gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_sm,
        font=(
            gr.themes.GoogleFont("Inter", weights=(400, 500, 600, 700)),
            "-apple-system",
            "BlinkMacSystemFont",
            "Segoe UI",
            "sans-serif",
        ),
        font_mono=(
            gr.themes.GoogleFont("JetBrains Mono", weights=(400, 500, 600)),
            "ui-monospace",
            "SFMono-Regular",
            "Consolas",
            "monospace",
        ),
    ).set(
        body_background_fill="#F4F6F9",
        body_background_fill_dark="#F4F6F9",
        body_text_color="#0F172A",
        body_text_color_dark="#0F172A",
        body_text_color_subdued="#64748B",
        body_text_color_subdued_dark="#64748B",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F8FAFC",
        background_fill_secondary_dark="#F8FAFC",
        color_accent_soft="rgba(15, 118, 110, 0.10)",
        color_accent_soft_dark="rgba(15, 118, 110, 0.10)",
        border_color_accent="#0F766E",
        border_color_accent_dark="#0F766E",
        border_color_accent_subdued="rgba(15, 118, 110, 0.24)",
        border_color_accent_subdued_dark="rgba(15, 118, 110, 0.24)",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#E2E8F0",
        block_border_color_dark="#E2E8F0",
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="12px",
        block_shadow="0 1px 2px rgba(15, 23, 42, 0.04)",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_text_color="#475569",
        block_label_text_color_dark="#475569",
        block_label_text_size="11px",
        block_label_text_weight="600",
        panel_background_fill="#F8FAFC",
        panel_background_fill_dark="#F8FAFC",
        table_text_color="#0F172A",
        table_text_color_dark="#0F172A",
        table_even_background_fill="#FAFBFD",
        table_even_background_fill_dark="#FAFBFD",
        table_odd_background_fill="#FFFFFF",
        table_odd_background_fill_dark="#FFFFFF",
        table_border_color="#E2E8F0",
        table_border_color_dark="#E2E8F0",
        table_row_focus="#EDF2F7",
        table_row_focus_dark="#EDF2F7",
        input_background_fill="#F8FAFC",
        input_background_fill_dark="#F8FAFC",
        input_background_fill_focus="#FFFFFF",
        input_background_fill_focus_dark="#FFFFFF",
        input_background_fill_hover="#FFFFFF",
        input_background_fill_hover_dark="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_color_dark="#CBD5E1",
        input_border_color_focus="#0F766E",
        input_border_color_focus_dark="#0F766E",
        input_border_width="1px",
        input_border_width_dark="1px",
        input_placeholder_color="#64748B",
        input_placeholder_color_dark="#64748B",
        input_radius="8px",
        input_shadow="none",
        input_shadow_dark="none",
        checkbox_background_color="#FFFFFF",
        checkbox_background_color_dark="#FFFFFF",
        checkbox_background_color_selected="#0F766E",
        checkbox_background_color_selected_dark="#0F766E",
        checkbox_border_color="#CBD5E1",
        checkbox_border_color_dark="#CBD5E1",
        checkbox_border_color_selected="#0F766E",
        checkbox_border_color_selected_dark="#0F766E",
        checkbox_label_background_fill="#FFFFFF",
        checkbox_label_background_fill_dark="#FFFFFF",
        checkbox_label_text_color="#334155",
        checkbox_label_text_color_dark="#334155",
        button_primary_background_fill="#0F766E",
        button_primary_background_fill_dark="#0F766E",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#FFFFFF",
        button_secondary_background_fill_dark="#FFFFFF",
        button_secondary_border_color="#CBD5E1",
        button_secondary_border_color_dark="#CBD5E1",
        button_secondary_text_color="#334155",
        button_secondary_text_color_dark="#334155",
    )


def build_sidebar_brand_html() -> str:
    """Clean editorial brand block with semantic Olympic accent dots."""
    return """
    <div class="nav-brand">
        <div class="nav-brand-rings" aria-hidden="true">
            <span class="nav-dot nav-dot-teal"></span>
            <span class="nav-dot nav-dot-gold"></span>
            <span class="nav-dot nav-dot-slate"></span>
            <span class="nav-dot nav-dot-steel"></span>
            <span class="nav-dot nav-dot-bronze"></span>
        </div>
        <div class="nav-brand-kicker">Paris 2024 Studio</div>
        <p class="nav-brand-title">Olympic Monitor</p>
        <p class="nav-brand-sub">206 NOCs &middot; 45 Sports</p>
    </div>
    """


def build_sidebar_footer_html() -> str:
    """Structured data & reading guide inset card anchored to bottom of sidebar."""
    return """
    <div class="nav-guide">
        <div class="nav-guide-title">Data &amp; Reading Guide</div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Athletes</span>
            <span class="nav-guide-val">11,113</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Medals</span>
            <span class="nav-guide-val">1,044</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Stage results</span>
            <span class="nav-guide-val">21,316</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Grain</span>
            <span class="nav-guide-val">Event-level</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">ML Suite</span>
            <span class="nav-guide-val">8 Models</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">W&amp;B</span>
            <span class="nav-guide-val"><code>v3-suite</code></span>
        </div>
    </div>
    """


def build_page_header_html(title: str, scope_label: str = "") -> str:
    """Single-line editorial page title with optional scope pill."""
    safe_title = html.escape(title)
    pill_html = (
        f'<span class="scope-pill">{html.escape(scope_label)}</span>'
        if scope_label
        else ""
    )
    return (
        '<div class="exec-title-wrap">'
        f'<h1 class="exec-title">{safe_title} &mdash; Paris 2024 Olympic Games</h1>'
        f"{pill_html}"
        "</div>"
    )
