"""Deploy a free Hugging Face Static Space wrapping the live Render Gradio app."""

from __future__ import annotations

import argparse
import html
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

GITHUB_REPO_URL = "https://github.com/habdeselam/paris-2024-olympics-analytics-ai"
WANDB_PROJECT_URL = (
    "https://forge.coreweave.com/wandb/"
    "habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/"
    "paris-2024-olympics-analytics-ai"
)
ERROR_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def _build_readme_md(backend_url: str) -> str:
    status_line = (
        f"Live backend embedded from [{backend_url}]({backend_url})."
        if backend_url
        else "Backend URL pending Render connection — re-run `scripts/deploy_hf_static_space.py --backend-url <URL>`."
    )
    return f"""---
title: Paris 2024 Olympics Analytics & AI Studio
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
fullWidth: true
short_description: Paris 2024 analytics, 8-model AI studio & W&B MLOps
pinned: false
---

# Paris 2024 Olympics — Analytics, Multi-Task AI Studio & W&B MLOps

{status_line}

> **Hosting note:** Hugging Face's free `cpu-basic` Gradio Spaces now require a PRO subscription, so this free Static Space embeds the full interactive **Gradio 6** backend running on **Render Free Docker** (scales to sleep after 15 min idle; first wake takes ~45–60s).

- **Source Code:** [GitHub Repository]({GITHUB_REPO_URL})
- **W&B Project:** [paris-2024-olympics-analytics-ai]({WANDB_PROJECT_URL})
"""


def _build_index_html(backend_url: str) -> str:
    if backend_url:
        safe_url = html.escape(backend_url, quote=True)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Paris 2024 Olympics — Analytics &amp; AI Studio</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --ink: #0f172a;
      --muted: #475569;
      --teal: #0f766e;
      --gold: #d97706;
      --border: #e2e8f0;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: var(--bg);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: var(--ink);
    }}
    iframe {{
      border: 0;
      width: 100vw;
      height: 100vh;
      display: block;
      background: var(--bg);
    }}
    .loader {{
      position: fixed;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: linear-gradient(160deg, #f8fafc 0%, #eff6ff 55%, #fefce8 100%);
      padding: 24px;
      text-align: center;
      z-index: 20;
      transition: opacity 0.35s ease, visibility 0.35s ease;
    }}
    .loader.hidden {{
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
    }}
    .rings {{
      display: flex;
      gap: 7px;
      margin-bottom: 18px;
    }}
    .dot {{
      width: 10px;
      height: 10px;
      border-radius: 999px;
      animation: pulse 1.4s ease-in-out infinite;
    }}
    .dot:nth-child(1) {{ background: #0f766e; animation-delay: 0s; }}
    .dot:nth-child(2) {{ background: #d97706; animation-delay: 0.14s; }}
    .dot:nth-child(3) {{ background: #334155; animation-delay: 0.28s; }}
    .dot:nth-child(4) {{ background: #0284c7; animation-delay: 0.42s; }}
    .dot:nth-child(5) {{ background: #9a3412; animation-delay: 0.56s; }}
    @keyframes pulse {{
      0%, 80%, 100% {{ transform: translateY(0) scale(0.9); opacity: 0.55; }}
      40% {{ transform: translateY(-6px) scale(1.1); opacity: 1; }}
    }}
    h1 {{
      margin: 0 0 8px 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    p {{
      margin: 0 0 18px 0;
      max-width: 440px;
      font-size: 13.5px;
      line-height: 1.5;
      color: var(--muted);
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 15px;
      border-radius: 8px;
      background: var(--teal);
      color: #ffffff;
      text-decoration: none;
      font-size: 13px;
      font-weight: 600;
      border: 1px solid var(--teal);
    }}
    .btn:hover {{ opacity: 0.92; }}
    .fab {{
      position: fixed;
      right: 14px;
      bottom: 14px;
      z-index: 15;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 6px 11px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.82);
      color: #ffffff;
      text-decoration: none;
      font-size: 11.5px;
      font-weight: 600;
      backdrop-filter: blur(6px);
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
    }}
    .fab:hover {{ background: rgba(15, 118, 110, 0.95); }}
  </style>
</head>
<body>
  <div id="loader" class="loader">
    <div class="rings" aria-hidden="true">
      <span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="dot"></span>
    </div>
    <h1>Waking up Paris 2024 Analytics &amp; AI Engine&hellip;</h1>
    <p>First cold start after 15 minutes of inactivity on Render Free Docker takes about 45&ndash;60 seconds. Once awake, all 7 pages run interactively right here.</p>
    <a class="btn" href="{safe_url}" target="_blank" rel="noopener noreferrer">Open App Directly &nearr;</a>
  </div>
  <iframe
    id="app-frame"
    src="{safe_url}"
    title="Paris 2024 Olympics Analytics &amp; AI Studio"
    allow="clipboard-read; clipboard-write"
    loading="eager"
  ></iframe>
  <a class="fab" href="{safe_url}" target="_blank" rel="noopener noreferrer">Open Fullscreen &nearr;</a>
  <script>
    const frame = document.getElementById("app-frame");
    const loader = document.getElementById("loader");
    frame.addEventListener("load", () => loader.classList.add("hidden"));
    setTimeout(() => loader.classList.add("hidden"), 25000);
  </script>
</body>
</html>
"""

    safe_gh = html.escape(GITHUB_REPO_URL, quote=True)
    safe_wb = html.escape(WANDB_PROJECT_URL, quote=True)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Paris 2024 Olympics — Analytics &amp; AI Studio</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      min-height: 100%;
      background: linear-gradient(160deg, #f8fafc 0%, #eff6ff 55%, #fefce8 100%);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #0f172a;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .card {{
      width: min(620px, 92vw);
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
    }}
    .rings {{ display: flex; gap: 6px; margin-bottom: 14px; }}
    .dot {{ width: 8px; height: 8px; border-radius: 999px; }}
    .kicker {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #0f766e;
      margin-bottom: 6px;
    }}
    h1 {{ margin: 0 0 10px 0; font-size: 24px; letter-spacing: -0.02em; }}
    p {{ margin: 0 0 14px 0; font-size: 14px; line-height: 1.55; color: #475569; }}
    .status {{
      background: #fffbeb;
      border: 1px solid #fde68a;
      color: #92400e;
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 13px;
      line-height: 1.5;
      margin: 18px 0 22px 0;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      background: #f1f5f9;
      padding: 2px 5px;
      border-radius: 4px;
    }}
    .links {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    a.btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 15px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
      border: 1px solid #cbd5e1;
      color: #0f172a;
      background: #ffffff;
    }}
    a.btn.primary {{
      background: #0f766e;
      border-color: #0f766e;
      color: #ffffff;
    }}
  </style>
</head>
<body>
  <main class="card">
    <div class="rings" aria-hidden="true">
      <span class="dot" style="background:#0f766e"></span>
      <span class="dot" style="background:#d97706"></span>
      <span class="dot" style="background:#334155"></span>
      <span class="dot" style="background:#0284c7"></span>
      <span class="dot" style="background:#9a3412"></span>
    </div>
    <div class="kicker">Paris 2024 Olympic Summer Games</div>
    <h1>Executive Analytics, 8-Model AI Studio &amp; W&amp;B MLOps</h1>
    <p>Interactive 7-page Gradio 6 application covering 11,113 athletes, 206 NOCs, 1,044 medals, 8 zero-leakage ML models, TreeSHAP explanations, and live W&amp;B PSI drift monitoring.</p>
    <div class="status">
      <strong>Live backend URL pending Render connection.</strong><br />
      Hugging Face's free <code>cpu-basic</code> Gradio Spaces now require PRO, so the live Docker backend runs on Render Free tier and embeds right here once connected via
      <code>deploy_hf_static_space.py --backend-url &lt;URL&gt;</code>.
    </div>
    <div class="links">
      <a class="btn primary" href="{safe_gh}" target="_blank" rel="noopener noreferrer">GitHub Repository &nearr;</a>
      <a class="btn" href="{safe_wb}" target="_blank" rel="noopener noreferrer">W&amp;B Project &nearr;</a>
    </div>
  </main>
</body>
</html>
"""


def _poll_runtime(api, repo_id: str, timeout_s: int = 90, interval_s: int = 5) -> int:
    start = time.monotonic()
    last_stage: str | None = None
    while time.monotonic() - start < timeout_s:
        rt = api.get_space_runtime(repo_id=repo_id)
        stage = str(getattr(rt, "stage", "UNKNOWN"))
        if stage != last_stage:
            elapsed = int(time.monotonic() - start)
            print(f"[HF Static Space] {elapsed:>3d}s stage={stage}")
            last_stage = stage
        if stage == "RUNNING":
            print(f"[HF Static Space] Live at https://huggingface.co/spaces/{repo_id}")
            return 0
        if stage in ERROR_STAGES:
            print(f"[HF Static Space] Failed with stage={stage}.")
            return 1
        time.sleep(interval_s)
    print(f"[HF Static Space] Still waiting after {timeout_s}s (last stage={last_stage}).")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy free HF Static Space wrapper for the Render Gradio app.")
    parser.add_argument(
        "--space-name",
        default="paris-2024-olympics-analytics-ai",
        help="Target Space name (default: paris-2024-olympics-analytics-ai).",
    )
    parser.add_argument(
        "--owner",
        default=None,
        help="Hugging Face username or organization (defaults to authenticated user).",
    )
    parser.add_argument(
        "--backend-url",
        default="",
        help="Live Render Gradio backend URL to embed full-screen (e.g. https://...onrender.com).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate files into a temp dir and print summary without calling Hugging Face API.",
    )
    return parser.parse_args()


def main() -> int:
    from urllib.parse import urlparse

    args = parse_args()
    backend_url = args.backend_url.strip().rstrip("/")
    if backend_url:
        if any(ch.isspace() or ord(ch) < 32 for ch in backend_url):
            raise ValueError(f"--backend-url contains invalid control or whitespace characters: {backend_url!r}")
        parsed = urlparse(backend_url)
        is_local_http = parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1")
        if not parsed.netloc or (parsed.scheme != "https" and not is_local_http):
            raise ValueError(
                f"--backend-url must use https:// (or http://localhost / http://127.0.0.1 for local testing), got: {backend_url!r}"
            )

    with tempfile.TemporaryDirectory(prefix="hf_static_space_") as tmp:
        stage_dir = Path(tmp)
        (stage_dir / "README.md").write_text(_build_readme_md(backend_url), encoding="utf-8")
        (stage_dir / "index.html").write_text(_build_index_html(backend_url), encoding="utf-8")
        mode = f"iframe -> {backend_url}" if backend_url else "placeholder (pending --backend-url)"
        print(f"[Staging] README.md + index.html ready ({mode})")

        if args.dry_run:
            print("[Dry Run] No Hugging Face API calls were made.")
            return 0

        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

        api = HfApi()
        try:
            me = api.whoami()
        except (LocalTokenNotFoundError, HfHubHTTPError) as exc:
            print(f"[Auth Error] Not logged in to Hugging Face: {exc}")
            return 2

        owner = args.owner or me["name"]
        repo_id = f"{owner}/{args.space_name}"
        print(f"[HF Static Space] Creating/updating public Static Space: {repo_id}")

        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        commit_msg = (
            f"Embed Render Gradio backend ({backend_url})"
            if backend_url
            else "Initial static Space page (awaiting Render backend URL)"
        )
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message=commit_msg,
        )
        print(f"[HF Static Space] Upload complete: https://huggingface.co/spaces/{repo_id}")
        return _poll_runtime(api, repo_id)


if __name__ == "__main__":
    raise SystemExit(main())
