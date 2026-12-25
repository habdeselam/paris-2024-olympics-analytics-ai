"""Executive Power BI–style theme, full-viewport zero-scroll CSS, and HTML helpers."""

import html

import gradio as gr

CUSTOM_CSS = """
html, body {
    margin: 0 !important;
    padding: 0 !important;
    background: #F4F6F9 !important;
    font-family: "Segoe UI", Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    background: #F4F6F9 !important;
    border: none !important;
    box-shadow: none !important;
}

.gradio-container .main,
.gradio-container .contain,
.gradio-container > .wrap {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
}

/* Strip Gradio's default block gaps/padding so Power BI grid feels crisp */
.app-shell {
    display: flex !important;
    flex-direction: row !important;
    align-items: stretch !important;
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100vw !important;
}

@media (min-width: 1024px) {
    html, body, .gradio-container {
        height: 100vh !important;
        overflow: hidden !important;
    }
    .app-shell {
        height: 100vh !important;
        overflow: hidden !important;
    }
    .side-nav {
        height: 100vh !important;
        overflow-y: auto !important;
    }
    .main-workspace {
        height: 100vh !important;
        overflow: hidden !important;
    }
}

/* ---------- Slim Executive Left Rail (Power BI style) ---------- */
.side-nav {
    width: 196px !important;
    min-width: 196px !important;
    max-width: 196px !important;
    flex: 0 0 196px !important;
    background: #E7F0F2 !important;
    border-right: 1px solid #D3E1E5 !important;
    border-radius: 0 !important;
    padding: 14px 10px 12px 10px !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 3px !important;
    box-shadow: none !important;
}

.side-nav > div,
.side-nav .block,
.side-nav .html-container,
.side-nav .prose {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
}

.nav-brand {
    padding: 2px 6px 12px 6px;
    border-bottom: 1px solid #CBDADE;
    margin-bottom: 6px;
}

.nav-brand-kicker {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #0F5C6E;
    margin-bottom: 2px;
}

.nav-brand-title {
    margin: 0;
    font-size: 14.5px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}

.nav-brand-sub {
    margin: 2px 0 0 0;
    font-size: 10px;
    color: #64748B;
}

.nav-section-label {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    padding: 10px 8px 4px 8px;
}

.nav-section-divider {
    border-top: 1px solid #CBDADE;
    margin-top: 8px;
}

/* Flat sidebar buttons — zero childish pill/shadow chrome */
.side-nav button {
    border-radius: 3px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 7px 10px !important;
    font-size: 12px !important;
    line-height: 1.25 !important;
    min-height: 0 !important;
    height: auto !important;
    box-shadow: none !important;
    width: 100% !important;
    transition: background 0.12s ease !important;
}

.side-nav button.secondary {
    background: transparent !important;
    color: #334155 !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
}

.side-nav button.secondary:hover {
    background: #DCE8EB !important;
    color: #0F172A !important;
}

.side-nav button.primary {
    background: #FFFFFF !important;
    color: #0F172A !important;
    font-weight: 700 !important;
    border: 1px solid #D3E1E5 !important;
    border-left: 3px solid #0F5C6E !important;
}

.nav-guide-wrap {
    margin-top: auto !important;
    padding-top: 12px !important;
}

.nav-guide {
    border-top: 1px solid #CBDADE;
    padding: 10px 6px 2px 6px;
    font-size: 9.5px;
    line-height: 1.5;
    color: #475569;
}

.nav-guide-title {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F5C6E;
    margin-bottom: 4px;
}

/* ---------- Right Full-Viewport Canvas ---------- */
.main-workspace {
    flex: 1 1 0% !important;
    min-width: 0 !important;
    background: #F4F6F9 !important;
    padding: 10px 14px 8px 14px !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
}

.main-workspace .html-container,
.main-workspace .prose {
    padding: 0 !important;
    margin: 0 !important;
}

/* ---------- Single-Row Executive Header + Inline Slicers ---------- */
.top-bar {
    display: flex !important;
    align-items: flex-end !important;
    justify-content: space-between !important;
    gap: 12px !important;
    border-bottom: 1px solid #DCE4EC !important;
    padding-bottom: 8px !important;
    margin: 0 !important;
    flex-shrink: 0 !important;
    flex-wrap: nowrap !important;
}

.header-block {
    flex: 1 1 auto !important;
    min-width: 240px !important;
}

.exec-title {
    margin: 0;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #0F172A;
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.exec-subtitle {
    margin: 2px 0 0 0;
    font-size: 10.5px;
    color: #64748B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.slicers-strip {
    display: flex !important;
    flex-direction: row !important;
    align-items: flex-end !important;
    gap: 8px !important;
    flex: 0 0 auto !important;
    margin: 0 !important;
    padding: 0 !important;
}

.slicers-strip .block,
.slicers-strip .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-width: 0 !important;
}

/* Remove childish Gradio blue pill labels completely */
.slicer-dd label > span,
.medal-slicer > span {
    display: block !important;
    background: transparent !important;
    color: #64748B !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-size: 9px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0 0 2px 1px !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}

.slicer-dd .wrap-inner,
.slicer-dd .wrap {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    min-height: 28px !important;
    max-height: 28px !important;
    overflow: hidden !important;
    padding: 0 6px !important;
    box-shadow: none !important;
    font-size: 11px !important;
}

.slicer-dd input {
    font-size: 11px !important;
    color: #0F172A !important;
    padding: 2px 0 !important;
    height: 24px !important;
}

.slicer-dd .token {
    background: #E7F0F2 !important;
    color: #0F172A !important;
    border: 1px solid #CBDADE !important;
    border-radius: 2px !important;
    font-size: 10px !important;
    padding: 1px 4px !important;
    margin: 1px 2px 1px 0 !important;
}

/* Compact flat Medal Type checkbox strip */
.medal-slicer .wrap {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 4px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.medal-slicer label {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    padding: 3px 7px !important;
    margin: 0 !important;
    height: 28px !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 4px !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    color: #334155 !important;
    cursor: pointer !important;
    box-shadow: none !important;
    white-space: nowrap !important;
}

.medal-slicer label.selected {
    background: #E7F0F2 !important;
    border-color: #0F5C6E !important;
    color: #0F172A !important;
}

.medal-slicer input[type="checkbox"] {
    width: 12px !important;
    height: 12px !important;
    accent-color: #0F5C6E !important;
    border-radius: 2px !important;
    margin: 0 !important;
}

.reset-slicer-btn {
    background: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    height: 28px !important;
    min-height: 28px !important;
    padding: 0 10px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    white-space: nowrap !important;
}

.reset-slicer-btn:hover {
    background: #F1F5F9 !important;
    border-color: #94A3B8 !important;
    color: #0F172A !important;
}

/* ---------- Page Container & 2×2 Flat Visual Grid ---------- */
.page-body {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    padding: 0 !important;
    margin: 0 !important;
}

.kpi-row-wrap {
    flex: 0 0 auto !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
}

.viz-grid-row {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    gap: 10px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
}

.viz-card {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 3px !important;
    padding: 4px 6px 2px 6px !important;
    margin: 0 !important;
    min-width: 0 !important;
    min-height: 0 !important;
    position: relative !important;
    box-shadow: none !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: stretch !important;
}

.viz-card .block,
.viz-card .plot-container {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Ultra-slim inline sort toggle tucked neatly inside top-right of Standings card */
.inline-sort-toggle {
    position: absolute !important;
    top: 8px !important;
    right: 12px !important;
    z-index: 10 !important;
    width: auto !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.inline-sort-toggle > span {
    display: none !important;
}

.inline-sort-toggle .wrap {
    display: flex !important;
    gap: 3px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.inline-sort-toggle label {
    background: #F4F6F9 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 2px !important;
    padding: 1px 6px !important;
    font-size: 9.5px !important;
    font-weight: 600 !important;
    color: #475569 !important;
    margin: 0 !important;
    box-shadow: none !important;
}

.inline-sort-toggle label.selected {
    background: #0F5C6E !important;
    border-color: #0F5C6E !important;
    color: #FFFFFF !important;
}

.inline-sort-toggle input[type="radio"] {
    display: none !important;
}

/* ---------- Board / Executive Summary Card (matches Power BI top-right) ---------- */
.exec-summary-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 2.5px solid #1E293B;
    border-radius: 3px;
    padding: 10px 14px 9px 14px;
    height: 100%;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    font-family: "Segoe UI", Inter, sans-serif;
}

.exec-summary-head {
    border-bottom: 1px solid #EEF2F6;
    padding-bottom: 5px;
    margin-bottom: 6px;
}

.exec-summary-title {
    font-size: 12px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}

.exec-summary-sub {
    font-size: 9.5px;
    color: #64748B;
    margin-top: 1px;
}

.exec-summary-list {
    margin: 0;
    padding-left: 15px;
    font-size: 10.5px;
    color: #334155;
    flex: 1 1 auto;
}

.exec-summary-note {
    margin-top: 6px;
    padding-top: 5px;
    border-top: 1px solid #EEF2F6;
    font-size: 9.5px;
    color: #64748B;
    line-height: 1.3;
}

.exec-summary-note code {
    background: #F1F5F9;
    padding: 0 3px;
    border-radius: 2px;
    font-size: 9px;
    color: #0F5C6E;
}

/* ---------- Micro Footer Strip ---------- */
.canvas-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 3px 2px 0 2px;
    border-top: 1px solid #E2E8F0;
    font-size: 9.5px;
    color: #64748B;
    flex-shrink: 0;
}

.placeholder-card {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 4px;
    padding: 36px 28px;
    text-align: center;
    color: #475569;
    margin-top: 12px;
}

footer {
    display: none !important;
}

@media (max-width: 1023px) {
    .app-shell {
        flex-direction: column !important;
        width: 100% !important;
    }
    .side-nav {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        flex: none !important;
    }
    .top-bar {
        flex-wrap: wrap !important;
    }
    .slicers-strip {
        flex-wrap: wrap !important;
    }
}
"""


def build_gradio_theme() -> gr.themes.Base:
    """Minimal neutral base theme so Gradio stops injecting childish pill labels."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.slate,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_none,
        spacing_size=gr.themes.sizes.spacing_sm,
    ).set(
        body_background_fill="#F4F6F9",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        block_border_width="0px",
        block_label_background_fill="transparent",
        block_label_text_color="#64748B",
        block_label_text_size="10px",
        block_shadow="none",
        checkbox_background_color_selected="#0F5C6E",
        checkbox_border_color_selected="#0F5C6E",
        input_background_fill="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_width="1px",
        input_radius="3px",
        button_primary_background_fill="#0F5C6E",
        button_primary_text_color="#FFFFFF",
    )


def build_sidebar_brand_html() -> str:
    """Clean editorial brand block matching Power BI left rail."""
    return """
    <div class="nav-brand">
        <div class="nav-brand-kicker">Paris 2024 Studio</div>
        <p class="nav-brand-title">Olympic Monitor</p>
        <p class="nav-brand-sub">206 NOCs | 45 Sports</p>
    </div>
    """


def build_sidebar_footer_html() -> str:
    """Compact data & reading guide anchored to bottom of left rail."""
    return """
    <div class="nav-guide">
        <div class="nav-guide-title">Data &amp; Reading Guide</div>
        &bull; Grain: 11,113 athletes, 1,044 event medals, 21,316 stage results.<br/>
        &bull; Team medals counted once per event (no double-counting).<br/>
        &bull; W&amp;B Dataset: <code>v3-step1-final</code><br/>
        &bull; 35 geocoded venues incl. Tahiti.
    </div>
    """


def build_page_header_html(section: str, title: str, subtitle: str) -> str:
    """Compact single-line executive title + subtitle inside the top bar."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    safe_section = html.escape(section)
    return f"""
    <div class="header-block">
        <h1 class="exec-title">{safe_title} &mdash; Paris 2024 Olympic Games</h1>
        <p class="exec-subtitle">{safe_section} &middot; {safe_sub}</p>
    </div>
    """
