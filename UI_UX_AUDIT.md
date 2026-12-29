# Paris 2024 Olympics ("Olympic Monitor") — Comprehensive UI/UX Audit

**Date:** 2026-12-29  
**Target:** `http://127.0.0.1:7863` (Gradio 6.34.0)  
**Viewports Audited:** `1440×900`, `1280×800`, `1024×768`  
**Console Errors:** 0 console errors (5 standard Gradio SSE reconnect aborts on tab updates)

---

## 1. Research Benchmarks (Firecrawl MCP)

### 1.1 Executive Power BI / Tableau / Looker Studio Dashboards
- **5-Second Rule & Inverted Pyramid:** Place 4–5 headline KPI cards across the top row with explicit comparison deltas and micro-context; follow with a primary visual pair (50/50 or 60/40) explaining trends and comparisons; place detailed, sortable drill-through tables or matrices at the bottom (`epcgroup.net`, `appdeck.com`, `datacamp.com`).
- **Filter Discipline:** Short, plain top-rail labels with explicit `"All"` default states; active selections surfaced visibly so users never lose context.

### 1.2 Modern SaaS Analytics Systems (Stripe, Vercel, Linear)
- **Tables as First-Class Citizens:** Sticky headers, right-aligned numerals with `tabular-nums`, generous column spacing, subtle zebra striping, pinned primary identifier column, and no clipped headers (`vercel.com/geist/table`, `adminlte.io`).
- **Monochrome Chrome, Semantic Color Only:** Quiet neutral canvas (`#F4F6F9`) and crisp white card surfaces (`#FFFFFF`); reserve chromatic accents strictly for medals (Gold `#D97706`, Silver `#64748B`, Bronze `#9A3412`), positive/negative deltas (Teal `#0F766E`, Crimson `#B91C1C`), and active navigation/status.
- **Zero-Truncation Discipline:** Use `min-width: 0`, wrap-safe headers, and responsive CSS grids rather than forcing fixed `100vh` clipping boxes that crush inner content on laptop screens.

### 1.3 Consumer-Grade ML / AI Predictor UX (Google PAIR & AI UX Playground)
- **Progressive Disclosure:** Lead with the plain-language answer and essential controls only (country preset + quick scenario → 3 plain-English result cards + 1-sentence takeaway + top 3 factors). Defer raw parameter sliders and expert diagnostics behind a collapsed accordion and an explicit **Analyst Mode** toggle (`pair.withgoogle.com/guidebook/patterns`, `aiuxplayground.com/pattern/progressive-disclosure`).
- **Calibrated Human Confidence:** Translate statistical outputs (conformal intervals, calibration splits, log residuals) into plain-language ranges and trust bands (*"High confidence — narrow expected range"*) on the default screen; keep raw metrics inside Analyst Mode.

---

## 2. Live Defect Inventory (Verified Across 1440×900, 1280×800, 1024×768)

### A. Global & Shell Defects
| Severity | Issue | Viewports | Root Cause |
| --- | --- | --- | --- |
| High | Rigid `100vh` viewport lock (`overflow: hidden`) crushes tables, cards, and headers | `1440`, `1280`, `1024` | `@media (min-width: 1024px) and (min-height: 780px)` locks `.app-shell` and `.page-body` to `100vh` |
| High | Left sidebar remains expanded at `1024×768`, leaving only ~760px width | `1024×768` | Collapse breakpoint was `< 960px` instead of `<= 1120px` |
| High | Top filter dropdowns look blank when unfiltered (no `"All"` label) | All | Gradio `gr.Dropdown` lacks `placeholder` kwarg; no JS placeholder injection or active-chips bar |
| Medium | Tiny `G / S / B` dots in Medal Type slicer are ambiguous without labels | All | Labels were `"G"`, `"S"`, `"B"` with tiny 7px dots |
| Medium | Narrow viewport (`~749px`) lets `Medal Share` donut grow to 450px and clip | Narrow | Missing responsive container height guards |

### B. Executive Overview
- **`1280×800`:** `Medal Share` card header truncates to **`Meda...`** beside `Tier | Cont. | Fmt` pills.
- **`1280×800` & `1024×768`:** **`Top Multi-Medal Stars`** sits in a cramped bottom-right 35% card, crushing athlete names to `ZH...`, `MA...`, `HU...`, `O'...`, `SM...`, `MC...`, `BI...`, headers to `SPOR...` / `TO` / `T`, and dropping columns at `1024×768`.
- **Missing Executive Toggle:** Needs a clean **Cumulative** medal pace view alongside **Daily Pace** and **Solo vs. Team**, plus guaranteed Plotly `categoryorder="array"` re-sorting when toggling **Gold-First** vs **Total**.

### C. Global & Delegation ROI
- **All viewports:** **`Delegation ROI` log-scale axis** renders misleading repeated `"2"` and `"5"` minor tick labels in every decade (`1, 2, 5, 10, 2, 5, 100, 2, 5`).
- **`1440×900`:** `PRK` text label overlaps neighboring scatter bubbles; missing quadrant benchmark lines and quadrant labels (*High Efficiency* vs *Scale Powerhouses*).
- **All viewports:** Missing ranked **`Medals per 100 Athletes`** bar chart for direct efficiency comparison.
- **`1440×900`:** **`Continents & Flows` (`NOCs` mode)** plots `ROI (M/100A)` on a `%` Y-axis (unit mismatch).
- **`1440×900`:** **Treemap / Sunburst** omit/clip `S. America` and `N. America` labels.
- **`1024×768`:** All 5 KPI headers truncate (`Medalling NO...`, `Leadin...`, `Top Del...`, `Most Ef...`, `Talent Mob...`).

### D. Athletes, Parity & Profiles
- **All viewports:** **`Athlete Profile Card`** is a dense 8-box metadata dump inside an inner scrollbar that clips `Background`/`Interests` and truncates `EVENTS`. No optional **Athlete A vs. B** comparison exists.
- **`1440×900`:** **`Medallist Drivers (ML Bridge)`** bars are unsorted (`Team Athlete +54.1%` appears above `Team Count +60.9%`).
- **`1440×900`:** **`Age & Height by Sport` (`Height` mode)** median annotation reads `Med 178` without unit (`cm`).
- **`1440×900`:** **`Gender Parity Audit` (`By Sport` mode)** X-axis extends to **`120%`** for percentage data capped at `100%`.
- **`1280×800` & `1024×768`:** `Search athlete, NOC...` box wraps/clips; KPI cards truncate (`Staff...`, `Heig...`, `5,078 valid · Med 17...`).

### E. Sports, Teams & Results
- **All viewports:** **`Sport Dominance`** X-axis extends to **`120%`** in `Open` and `Conc.` modes.
- **High — Data Integrity Display Bug:** In **`Stage Results` (`Finals` mode)**, `#1` finishers of **Final B** (e.g., `CORBERA Maria`, `LOVEMORE Hamish`) are erroneously tagged **`G` (Gold)**.
- **All viewports:** `Stage Results` truncates `Sport`, `Event`, `Stage`, and `Participant` columns (`Final Res...`, `Cycling T...`, `Weightlift...`).
- **All viewports:** **`IRM & Outcomes` (`Qual Marks` mode)** renders cryptic codes (`Q`, `q`, `Re`, `R`, `QF`, `SF`, `FA`, `FB`) with no human-readable descriptions.
- **`1024×768`:** All 5 KPI cards truncate (`Sports...`, `Stage...`, `Active Tea...`, `Most ...`, `Disrup...`).

### F. Venues & Schedule Ops
- **All viewports:** **`Venues & Cancellations` (`Top Venues` mode)** displays `Marseille` (~125 active sessions) *above* `Invalides` (~175 sessions) because 55 cancelled sessions were included in the sort total but omitted from the stacked bar traces.
- **`1024×768`:** KPI cards truncate (`Meda...`, `Active Ven...`, `Busiest Venue`, `Cancelled S...`).
- **Missing Drill-Through:** Lacks a structured venue utilization matrix table at the bottom.

### G. AI Predictor & Studio
- **High — UX / Cognitive Overload:** Default view exposes **4 technical sub-tabs** and **8 dense sliders** alongside raw statistical jargon (`OOF-Cal`, `Conformal log residual`, `thr 0.28`, `F1-optimal on calibration split`, `ΔSHAP`).
- **All viewports:** Typo/spacing glitch `"Calibration: isotonic ."` (stray space before period); duplicate accordion arrow (`▼` inside label next to native Gradio chevron); tight kerning/small labels on `"+3 Teams"` (looks like `"+3 Tearns"`) and cramped sensitivity chart x-axis; `Team / Relay Athlete` checkbox sits too close to slider above it.
- **`1280×800` & `1024×768`:** Delegation mini-KPI cards truncate severely: **`Expe...`**, **`80% B...`**, **`Conformal log resi...`**, and at `1024×768` crush to single characters (`I`, `8`, `P...`, `Clo...`).
- **`1024×768`:** 4th sub-tab (`Delegation Simulator & Overperformance`) overflows into a `...` dropdown; **`OLYMPIC LEGENDS:`** overlaps directly onto the **`Kaylia Nemour (ALG)`** button; **`W&B Feedback:`** bar overlaps controls and clips `Logged #...`.
- **`Head-to-Head Duel`:** Pickers stack vertically in 3 full-width rows instead of side-by-side; VS badge shows `+82.0 pp` while displayed percentages are `87.0%` vs `4.9%` (`82.1 pp` difference); Tale of the Tape & Differential SHAP axis footer truncate.
- **`Olympic Twin & 45-Sport Atlas`:** Central PCA cluster labels collide; `Biometric (14)` clips `Equestrian` to **`E`**; Radar chart clips `Languages` and `Global Reach` at bottom; `"Height-Matched"` label confuses users when top-5 twins show `Height N/R`.
- **`Delegation Overperformance` table:** `EOR EOR` repeats NOC code as country name; `UA Emirates` inconsistently abbreviated.

### H. W&B MLOps & Monitor
- **Critical Bug (`src/mlops/monitoring.py` line 545):** `rows.append(...)` is unindented outside `for e in events:`, so **`Live Inference Feed`** displays only **1 row** even when `Live Queries` shows **`54`**.
- **All viewports:** `Noc Delegation Size` capitalization bug (should be `NOC Delegation Size`); PSI threshold `0.10` omits `"Watch"` label (unlike `0.25 Alert`); Task 3 Arena X-axis displays raw snake_case IDs (`catboost_log1p`, `rf_log1p`, etc.); Distribution dropdown shows raw key `age`.
- **`1280×800` & `1024×768`:** KPI cards, lineage IDs, and Model Arena headers truncate; Sealed Test Audit and Live Inference Feed tables overflow horizontally at `1024×768`.

---

## 3. Target Architecture After Redesign
1. **Unified Semantic Design System:** `src/ui/styles.css` + `src/ui/theme.py` (`TOKENS`), Gold `#D97706`, Silver `#64748B`, Bronze `#9A3412`, Positive Teal `#0F766E`, Negative Crimson `#B91C1C`, `tabular-nums` everywhere, scrollable canvas, auto-collapse sidebar `<= 1120px`.
2. **Modular UI Structure:** `src/ui/components.py`, `src/ui/charts.py`, `src/ui/tabs/analytics.py`, `src/ui/tabs/predictor.py`, `src/ui/tabs/monitoring.py` (with `src/ui/ml_tabs.py` thin compatibility shim).
3. **Inverted-Pyramid Analytics Tabs:** Clean KPI strip (4–5 non-truncated cards) → spacious primary visual pair (with explicit units/benchmarks and clean log ticks) → full-width sticky/pinned drill-through tables.
4. **Consumer-First AI Predictor (`Simple Predict` default + `Analyst Lab` toggle):** Country presets + Quick Scenarios → 3 plain-English result cards + 1-sentence takeaway + Top 3 What Helps / What Hurts → collapsed 3-bucket `Customize Levers (What-If)` accordion → all technical tools tucked cleanly behind `Analyst Lab (Advanced)`.
