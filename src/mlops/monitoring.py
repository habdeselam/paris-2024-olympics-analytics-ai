"""Thread-safe dual-sink live inference telemetry, PSI/KS drift engine & W&B monitor."""

import atexit
import csv
import datetime as dt
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import ks_2samp

from src.config import ROOT_DIR, WANDB_ENTITY, WANDB_PROJECT
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

LOGS_DIR = ROOT_DIR / "logs"
INFERENCE_LOG_PATH = LOGS_DIR / "inference_events.jsonl"
FEEDBACK_LOG_PATH = LOGS_DIR / "feedback_events.jsonl"
MAX_JSONL_BYTES = 2 * 1024 * 1024
MAX_JSONL_LINES = 2000
KEEP_JSONL_LINES = 1000
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (CWE-1236) on string cells."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip(" ")
    if stripped.startswith(_CSV_FORMULA_PREFIXES) or value.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value

DRIFT_NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "num_events",
    "noc_delegation_size",
    "entry_podium_exposure",
)
DRIFT_CAT_FEATURES: tuple[str, ...] = (
    "primary_discipline",
    "country_code",
    "gender",
    "continent",
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_numeric_psi_and_ks(
    live_vals: list[float],
    ref: dict[str, float],
    eps: float = 1e-4,
) -> tuple[float, float, float]:
    """Compute PSI across quantile cut-points (p05, p25, p50, p75, p95) and synthetic KS vs ref."""
    if len(live_vals) < 5 or not ref:
        return 0.0, 0.0, 1.0
    arr = np.asarray(live_vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        return 0.0, 0.0, 1.0

    q_pairs = [
        (0.00, float(ref.get("min", 0.0))),
        (0.05, float(ref.get("p05", 1.0))),
        (0.25, float(ref.get("p25", 2.0))),
        (0.50, float(ref.get("p50", 3.0))),
        (0.75, float(ref.get("p75", 4.0))),
        (0.95, float(ref.get("p95", 5.0))),
        (1.00, float(ref.get("max", 6.0))),
    ]
    # Merge tied quantiles preserving exact cumulative probability mass
    edge_mass: dict[float, float] = {}
    for q_cum, val in q_pairs:
        edge_mass[val] = max(edge_mass.get(val, 0.0), q_cum)
    unique_vals = sorted(edge_mass.keys())
    if len(unique_vals) < 2:
        return 0.0, 0.0, 1.0

    # Construct half-open bin edges capturing discrete ties cleanly at right boundaries
    cum_masses = [edge_mass[v] for v in unique_vals]
    # First bin covers (-inf, unique_vals[0]] when tied at min, else (-inf, unique_vals[1])
    if cum_masses[0] > 0.0:
        edges = np.array([-np.inf] + [v + 1e-6 for v in unique_vals[:-1]] + [np.inf], dtype=float)
        ref_shares = np.diff([0.0] + cum_masses)
    else:
        edges = np.array([-np.inf] + unique_vals[1:-1] + [np.inf], dtype=float)
        ref_shares = np.diff(cum_masses)

    ref_shares = np.maximum(ref_shares, 0.0)
    if len(edges) - 1 != len(ref_shares) or ref_shares.sum() <= 0:
        return 0.0, 0.0, 1.0
    ref_shares = ref_shares / ref_shares.sum()

    obs_counts, _ = np.histogram(arr, bins=edges)
    obs_shares = obs_counts.astype(float) / max(float(obs_counts.sum()), 1.0)
    r_c = ref_shares + 0.02
    o_c = obs_shares + 0.02
    r_c /= r_c.sum()
    o_c /= o_c.sum()
    psi = float(np.sum((o_c - r_c) * np.log(o_c / r_c)))

    # Smooth reference sample from saved quantiles for KS context
    q_grid = np.linspace(0.0, 1.0, 100)
    ref_curve = np.interp(
        q_grid,
        [0.0, 0.05, 0.25, 0.50, 0.75, 0.95, 1.0],
        [
            float(ref.get("min", 0.0)),
            float(ref.get("p05", 0.0)),
            float(ref.get("p25", 0.0)),
            float(ref.get("p50", 0.0)),
            float(ref.get("p75", 0.0)),
            float(ref.get("p95", 0.0)),
            float(ref.get("max", 1.0)),
        ],
    )
    ks_res = ks_2samp(arr, ref_curve)
    return round(max(0.0, psi), 4), round(float(ks_res.statistic), 4), round(float(ks_res.pvalue), 4)


def _compute_categorical_psi(
    live_vals: list[str],
    ref_freq: dict[str, float],
    eps: float = 0.02,
    top_k: int = 8,
) -> float:
    """Compute small-sample-safe PSI comparing top-K + OTHER shares with smoothed floors."""
    if len(live_vals) < 10 or not ref_freq:
        return 0.0
    sorted_items = sorted(ref_freq.items(), key=lambda kv: float(kv[1]), reverse=True)
    keys = [k for k, _ in sorted_items[:top_k]]
    key_set = set(keys)
    n = float(len(live_vals))
    obs_counts: dict[str, float] = {k: 0.0 for k in keys}
    obs_other = 0.0
    for v in live_vals:
        sv = str(v)
        if sv in key_set:
            obs_counts[sv] += 1.0
        else:
            obs_other += 1.0

    ref_other = max(0.0, 1.0 - sum(float(ref_freq[k]) for k in keys))
    r_vec = np.array([float(ref_freq[k]) for k in keys] + [ref_other], dtype=float)
    o_vec = np.array([obs_counts[k] / n for k in keys] + [obs_other / n], dtype=float)
    # Jeffreys / Dirichlet smoothing avoids false-alarm explosions on small live batches
    r_c = r_vec + eps
    o_c = o_vec + eps
    r_c /= r_c.sum()
    o_c /= o_c.sum()
    return round(max(0.0, float(np.sum((o_c - r_c) * np.log(o_c / r_c)))), 4)


def _psi_status(psi: float, n_obs: int) -> str:
    if n_obs < 5:
        return "Warmup"
    if psi >= 0.25:
        return "Drift Alert"
    if psi >= 0.10:
        return "Watch"
    return "Stable"


class LiveInferenceMonitor:
    """Dual-sink telemetry logger: instant local JSONL + non-blocking W&B daemon flusher."""

    def __init__(self, max_memory: int = 500, flush_every: int = 10) -> None:
        self._lock = threading.Lock()
        self._max_memory = max_memory
        self._flush_every = flush_every
        self._events: list[dict[str, Any]] = []
        self._feedback: list[dict[str, Any]] = []
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)
        self._wandb_run: Any = None
        self._wandb_url: str | None = None
        self._sync_mode: str = "Ready (Lazy W&B)"
        self._unsynced_count: int = 0
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._step_counter: int = 0
        self._last_alert: dict[str, Any] | None = None
        self._last_alert_ts: float = 0.0

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._load_existing_logs()
        atexit.register(self.shutdown)

    def _load_existing_logs(self) -> None:
        with self._lock:
            if INFERENCE_LOG_PATH.exists():
                try:
                    lines = INFERENCE_LOG_PATH.read_text(encoding="utf-8").splitlines()[-self._max_memory :]
                    self._events = [json.loads(ln) for ln in lines if ln.strip()]
                except Exception:
                    self._events = []
            if FEEDBACK_LOG_PATH.exists():
                try:
                    lines = FEEDBACK_LOG_PATH.read_text(encoding="utf-8").splitlines()[-self._max_memory :]
                    self._feedback = [json.loads(ln) for ln in lines if ln.strip()]
                except Exception:
                    self._feedback = []
            self._step_counter = len(self._events)

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
            should_rotate = path.stat().st_size > MAX_JSONL_BYTES
            if not should_rotate:
                with path.open("rb") as fh:
                    should_rotate = sum(1 for _ in fh) > MAX_JSONL_LINES
            if should_rotate:
                self._rotate_jsonl(path)
        except Exception:
            pass

    def _rotate_jsonl(self, path: Path) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        trimmed = lines[-KEEP_JSONL_LINES:]
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text("\n".join(trimmed) + ("\n" if trimmed else ""), encoding="utf-8")
        os.replace(tmp_path, path)

    def _ensure_wandb_run(self) -> bool:
        if self._wandb_run is not None:
            return True
        if not os.getenv("WANDB_API_KEY"):
            self._sync_mode = "Local Buffer (No WANDB_API_KEY)"
            return False
        try:
            import wandb

            from src.mlops.wandb_registry import (
                PRODUCTION_MODEL_SPECS,
                configure_wandb_metrics,
                resolve_artifact_ref,
            )

            date_str = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            run_name = f"gradio-live-monitor-{date_str}"
            self._wandb_run = wandb.init(
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY.strip() or None,
                name=run_name,
                job_type="live-inference",
                group="step4-live-monitoring",
                tags=["step4", "gradio", "monitoring", "drift", "alerts", "live", "paris-2024"],
                notes="Live Gradio inference telemetry, 8-model lineage, PSI drift checks, wandb.alert & feedback stream.",
                settings=wandb.Settings(init_timeout=20, silent=True),
                reinit="return_previous",
            )
            configure_wandb_metrics(self._wandb_run)
            self._wandb_url = str(self._wandb_run.url)
            # Attach ALL 8 production model artifacts for complete end-to-end lineage
            for spec in PRODUCTION_MODEL_SPECS.values():
                art_ref = f"{spec['artifact_name']}:production"
                try:
                    self._wandb_run.use_artifact(resolve_artifact_ref(art_ref), type="model")
                except Exception:
                    pass
            self._sync_mode = "W&B Online Synced"
            return True
        except Exception as exc:
            self._sync_mode = f"Local Buffer (Offline: {type(exc).__name__})"
            self._wandb_run = None
            return False

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="wandb-monitor-flusher")
        self._worker.start()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.6)
            except queue.Empty:
                continue
            kind = item.get("kind")
            if kind == "flush":
                self._sync_tables_to_wandb(item.get("train_feature_stats"))
                ev_done = item.get("done")
                if ev_done is not None:
                    ev_done.set()
            elif kind == "metric":
                if self._ensure_wandb_run():
                    try:
                        self._wandb_run.log(item["payload"])
                    except Exception:
                        pass

    def log_prediction(
        self,
        task: str,
        profile_summary: str,
        prediction_value: float | str,
        conformal_label: str,
        latency_ms: float,
        features: dict[str, Any] | None = None,
        model_version: str = "ensemble_v2",
        error: str | None = None,
        is_demo: bool = False,
        train_feature_stats: dict[str, Any] | None = None,
    ) -> str:
        """Append one prediction record instantaneously (<1 ms) and enqueue W&B metric."""
        event_id = uuid.uuid4().hex[:8]
        # Retain compact drift-relevant subset of raw features
        compact_feats: dict[str, Any] = {}
        if features:
            for k in (*DRIFT_NUMERIC_FEATURES, *DRIFT_CAT_FEATURES):
                if k in features and features[k] is not None:
                    val = features[k]
                    if isinstance(val, (int, float, np.number)):
                        if np.isfinite(float(val)):
                            compact_feats[k] = round(float(val), 4)
                    else:
                        compact_feats[k] = str(val)

        record: dict[str, Any] = {
            "event_id": event_id,
            "timestamp_utc": _utc_now_iso(),
            "task": task,
            "model_version": model_version,
            "profile_summary": profile_summary,
            "prediction_value": round(float(prediction_value), 5) if isinstance(prediction_value, (int, float, np.number)) else str(prediction_value),
            "conformal_label": conformal_label,
            "latency_ms": round(float(latency_ms), 2),
            "features": compact_feats,
            "error": error or "",
            "is_demo": bool(is_demo),
            "feedback": "",
            "wandb_synced": False,
        }

        with self._lock:
            self._events.append(record)
            if len(self._events) > self._max_memory:
                self._events = self._events[-self._max_memory :]
            self._unsynced_count += 1
            self._step_counter += 1
            step = self._step_counter
            should_flush = self._unsynced_count >= self._flush_every

        self._append_jsonl(INFERENCE_LOG_PATH, record)

        # Push lightweight scalar metric to background daemon
        metric_payload: dict[str, Any] = {
            "inference/step": step,
            "inference/latency_ms": float(latency_ms),
            "inference/error_count": 1 if error else 0,
        }
        if isinstance(prediction_value, (int, float, np.number)) and task == "predictor":
            metric_payload["inference/pred_prob"] = float(prediction_value)
            metric_payload["inference/conformal_uncertain"] = 1 if "uncertain" in conformal_label.lower() else 0

        try:
            self._ensure_worker()
            self._queue.put_nowait({"kind": "metric", "payload": metric_payload})
            if should_flush:
                self._queue.put_nowait({"kind": "flush", "train_feature_stats": train_feature_stats})
        except queue.Full:
            pass
        return event_id

    def log_feedback(self, event_id: str, rating: str, note: str = "") -> dict[str, Any]:
        """Log thumbs-up/down user feedback tied to an inference event_id."""
        fb = {
            "feedback_id": uuid.uuid4().hex[:8],
            "event_id": str(event_id or "manual"),
            "timestamp_utc": _utc_now_iso(),
            "rating": str(rating),
            "note": str(note or "").strip()[:240],
        }
        with self._lock:
            self._feedback.append(fb)
            if len(self._feedback) > self._max_memory:
                self._feedback = self._feedback[-self._max_memory :]
            for ev in reversed(self._events):
                if ev["event_id"] == fb["event_id"]:
                    ev["feedback"] = fb["rating"]
                    break
            total_fb = len(self._feedback)
            pos_fb = sum(1 for f in self._feedback if f["rating"] == "accurate")
            acc_rate = pos_fb / max(total_fb, 1)

        self._append_jsonl(FEEDBACK_LOG_PATH, fb)
        try:
            self._ensure_worker()
            self._queue.put_nowait(
                {"kind": "metric", "payload": {"feedback/approval_rate": acc_rate, "feedback/total_count": total_fb}}
            )
        except queue.Full:
            pass
        return {"total_feedback": total_fb, "approval_rate": round(acc_rate * 100.0, 1), "feedback_id": fb["feedback_id"]}

    def evaluate_and_send_alerts(
        self,
        drift_report: dict[str, Any],
        error_count: int = 0,
        force: bool = False,
        cooldown_seconds: int = 900,
    ) -> dict[str, Any]:
        """Fire a deduplicated W&B alert when live PSI hits Drift Alert (or forced test)."""
        from src.mlops.wandb_registry import send_wandb_alert

        status = str(drift_report.get("overall_status", "Warmup"))
        now = time.monotonic()
        if not force and status != "Drift Alert":
            return {"sent": False, "skipped": True, "reason": f"status_is_{status}", "status": status}
        if not force and self._last_alert_ts > 0.0 and (now - self._last_alert_ts) < cooldown_seconds:
            return {"sent": False, "skipped": True, "reason": "cooldown_active", "status": status}

        top_feats = [
            f"{r['feature']}: PSI={r['psi']:.3f} ({r['status']})"
            for r in (drift_report.get("features") or [])[:3]
        ]
        summary_lines = [
            f"Overall Drift Status: {status} (max PSI={drift_report.get('max_psi', 0):.3f}, n={drift_report.get('n_queries', 0)} queries, errors={error_count})",
            "Top Drifted Features: " + ("; ".join(top_feats) if top_feats else "none"),
            "Recommended Action: run `python scripts/auto_retrain_pipeline.py` to evaluate a fresh challenger.",
        ]
        level = "WARN" if status == "Drift Alert" else "INFO"
        res = send_wandb_alert(
            self._wandb_run,
            title="Paris 2024 Olympics — Live PSI Drift Alert",
            text="\n".join(summary_lines),
            level=level,
            wait_duration_minutes=0 if force else 15,
        )
        res["status"] = status
        res["max_psi"] = drift_report.get("max_psi", 0.0)
        res["top_features"] = top_feats
        self._last_alert = res
        self._last_alert_ts = now
        return res

    def _sync_tables_to_wandb(self, train_feature_stats: dict[str, Any] | None = None) -> bool:
        if not self._ensure_wandb_run():
            return False
        try:
            import wandb

            with self._lock:
                events_snap = list(self._events[-200:])
                fb_snap = list(self._feedback[-200:])
                step_val = self._step_counter
                err_count = sum(1 for e in events_snap if e.get("error"))

            pred_table = wandb.Table(
                columns=["event_id", "timestamp_utc", "task", "model_version", "profile_summary", "prediction", "conformal", "latency_ms", "feedback", "error"]
            )
            for ev in events_snap:
                pred_table.add_data(
                    ev["event_id"],
                    ev["timestamp_utc"],
                    ev["task"],
                    ev["model_version"],
                    ev["profile_summary"],
                    str(ev["prediction_value"]),
                    ev["conformal_label"],
                    float(ev["latency_ms"]),
                    ev.get("feedback", ""),
                    ev.get("error", ""),
                )

            payload: dict[str, Any] = {
                "monitor/step": step_val,
                "monitoring/live_predictions_log": pred_table,
            }

            if fb_snap:
                fb_table = wandb.Table(columns=["feedback_id", "event_id", "timestamp_utc", "rating", "note"])
                for f in fb_snap:
                    fb_table.add_data(f["feedback_id"], f["event_id"], f["timestamp_utc"], f["rating"], f["note"])
                payload["monitoring/user_feedback_log"] = fb_table

            drift: dict[str, Any] | None = None
            if train_feature_stats:
                drift = self.compute_drift_report(train_feature_stats)
                d_table = wandb.Table(columns=["feature", "kind", "n_obs", "psi", "ks_stat", "ks_pvalue", "status"])
                for row in drift["features"]:
                    d_table.add_data(row["feature"], row["kind"], row["n_obs"], row["psi"], row["ks_stat"], row["ks_pvalue"], row["status"])
                payload["monitoring/drift_psi_report"] = d_table
                payload["drift/max_psi"] = drift["max_psi"]
                payload["drift/mean_psi"] = drift["mean_psi"]

            self._wandb_run.log(payload)
            if drift is not None:
                self.evaluate_and_send_alerts(drift, error_count=err_count, force=False)
            with self._lock:
                for ev in self._events:
                    ev["wandb_synced"] = True
                self._unsynced_count = 0
            return True
        except Exception:
            return False

    def flush_now(self, train_feature_stats: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
        """Flush buffered telemetry & drift tables synchronously to W&B."""
        ok = self._sync_tables_to_wandb(train_feature_stats)
        return {"synced": ok, "sync_mode": self._sync_mode, "wandb_url": self._wandb_url}

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish(quiet=True)
            except Exception:
                pass
            self._wandb_run = None

    def get_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def get_feedback(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._feedback)

    def compute_drift_report(self, train_feature_stats: dict[str, Any]) -> dict[str, Any]:
        """Compute live PSI + KS drift report comparing predictor queries vs training stats."""
        events = [e for e in self.get_events() if e.get("task") in ("predictor", "duel") and e.get("features")]
        num_ref = (train_feature_stats or {}).get("numeric", {})
        cat_ref = (train_feature_stats or {}).get("categorical", {})

        rows: list[dict[str, Any]] = []
        for col in DRIFT_NUMERIC_FEATURES:
            vals = [float(e["features"][col]) for e in events if col in e["features"]]
            psi, ks_stat, ks_p = _compute_numeric_psi_and_ks(vals, num_ref.get(col, {}))
            rows.append(
                {
                    "feature": col,
                    "kind": "numeric",
                    "n_obs": len(vals),
                    "psi": psi,
                    "ks_stat": ks_stat,
                    "ks_pvalue": ks_p,
                    "status": _psi_status(psi, len(vals)),
                }
            )

        for col in DRIFT_CAT_FEATURES:
            vals = [str(e["features"][col]) for e in events if col in e["features"]]
            psi = _compute_categorical_psi(vals, cat_ref.get(col, {}))
            rows.append(
                {
                    "feature": col,
                    "kind": "categorical",
                    "n_obs": len(vals),
                    "psi": psi,
                    "ks_stat": None,
                    "ks_pvalue": None,
                    "status": _psi_status(psi, len(vals)) if len(vals) >= 10 else "Warmup",
                }
            )

        rows.sort(key=lambda r: r["psi"], reverse=True)
        active = [r["psi"] for r in rows if r["n_obs"] >= 5]
        max_psi = max(active) if active else 0.0
        mean_psi = float(np.mean(active)) if active else 0.0
        overall = _psi_status(max_psi, len(events))
        return {
            "n_queries": len(events),
            "max_psi": round(float(max_psi), 4),
            "mean_psi": round(float(mean_psi), 4),
            "overall_status": overall,
            "features": rows,
        }

    def get_kpi_summary(self, train_feature_stats: dict[str, Any]) -> dict[str, Any]:
        events = self.get_events()
        fb = self.get_feedback()
        drift = self.compute_drift_report(train_feature_stats)

        lats = [float(e["latency_ms"]) for e in events if isinstance(e.get("latency_ms"), (int, float))]
        p50 = float(np.percentile(lats, 50)) if lats else 0.0
        p95 = float(np.percentile(lats, 95)) if lats else 0.0
        errors = sum(1 for e in events if e.get("error"))
        pos_fb = sum(1 for f in fb if f.get("rating") == "accurate")
        fb_pct = (pos_fb / len(fb) * 100.0) if fb else 0.0

        return {
            "total_queries": len(events),
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
            "error_count": errors,
            "max_psi": drift["max_psi"],
            "drift_status": drift["overall_status"],
            "total_feedback": len(fb),
            "feedback_approval_pct": round(fb_pct, 1),
            "sync_mode": self._sync_mode,
            "wandb_url": self._wandb_url,
            "unsynced_count": self._unsynced_count,
            "last_alert": self._last_alert,
            "drift_report": drift,
        }

    def get_recent_events_df(self, limit: int = 50) -> pd.DataFrame:
        events = list(reversed(self.get_events()[-limit:]))
        if not events:
            return pd.DataFrame(
                columns=["Time (UTC)", "Tool", "Profile", "Output", "Conformal", "Latency (ms)", "Feedback", "Sync"]
            )
        rows = []
        for e in events:
            pred = e["prediction_value"]
            if e["task"] == "predictor" and isinstance(pred, (int, float)):
                pred_str = f"{pred * 100:.1f}%"
            else:
                pred_str = str(pred)
            rows.append(
                {
                    "Time": str(e["timestamp_utc"])[11:19],
                    "Tool": str(e["task"]).title(),
                    "Profile": str(e["profile_summary"])[:38],
                    "Output": pred_str,
                    "Conformal": str(e["conformal_label"])[:22],
                    "ms": f"{float(e['latency_ms']):.0f}",
                    "Vote": str(e.get("feedback") or "—").title(),
                    "Sync": "Synced" if e.get("wandb_synced") else "Buffered",
                }
            )
        return pd.DataFrame(rows)

    def simulate_drift_burst(self, predictor: Any, n: int = 15) -> int:
        """Inject extreme OOD profiles to demonstrate live PSI Drift Alert detection."""
        rng = np.random.default_rng(7)
        for i in range(n):
            profile = {
                "age": float(rng.uniform(46.0, 62.0)),
                "num_events": int(rng.integers(5, 9)),
                "country_code": str(rng.choice(["USA", "CHN", "FRA"])),
                "primary_discipline": str(rng.choice(["Breaking", "Skateboarding", "Surfing"])),
                "gender": "Female",
                "is_team_athlete": True,
                "team_count": 3,
                "num_languages": 5,
                "has_coach": True,
            }
            res = predictor.predict_athlete(profile, include_shap=False)
            self.log_prediction(
                task="predictor",
                profile_summary=f"[Drift Burst #{i+1}] {profile['country_code']} · {profile['primary_discipline']} · {profile['age']:.0f}y",
                prediction_value=res["calibrated_probability"],
                conformal_label=res["conformal"]["label"],
                latency_ms=res["latency_ms"],
                features=res["input_row"],
                model_version="ensemble_v2",
                is_demo=True,
                train_feature_stats=predictor.train_feature_stats,
            )
        return n

    def reset_demo_buffer(self) -> int:
        """Remove synthetic drift-burst events while keeping real/seeded baseline events."""
        with self._lock:
            before = len(self._events)
            self._events = [e for e in self._events if not e.get("is_demo")]
            removed = before - len(self._events)
            try:
                LOGS_DIR.mkdir(parents=True, exist_ok=True)
                INFERENCE_LOG_PATH.write_text(
                    "\n".join(json.dumps(e, default=str) for e in self._events) + ("\n" if self._events else ""),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return removed

    def export_audit_csv(self, output_path: Path | None = None) -> Path:
        path = output_path or (LOGS_DIR / "live_inference_audit.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        events = self.get_events()
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["event_id", "timestamp_utc", "task", "model_version", "profile_summary", "prediction_value", "conformal_label", "latency_ms", "feedback", "error", "wandb_synced"],
            )
            writer.writeheader()
            for e in events:
                writer.writerow({k: _sanitize_csv_cell(e.get(k, "")) for k in writer.fieldnames})
        return path


_MONITOR_SINGLETON: LiveInferenceMonitor | None = None
_MONITOR_LOCK = threading.Lock()


def get_monitor() -> LiveInferenceMonitor:
    global _MONITOR_SINGLETON
    with _MONITOR_LOCK:
        if _MONITOR_SINGLETON is None:
            _MONITOR_SINGLETON = LiveInferenceMonitor()
        return _MONITOR_SINGLETON


# ---------- Editorial Plotly Chart Builders for Page 7 ----------

def _humanize_drift_feature(name: str) -> str:
    return name.replace("_", " ").title().replace("Noc ", "NOC ")


def plot_psi_drift_bar(drift_report: dict[str, Any]) -> go.Figure:
    rows = list(reversed(drift_report.get("features", [])))
    if not rows:
        return apply_editorial_layout(go.Figure(), height=310)
    labels = [_humanize_drift_feature(r["feature"]) for r in rows]
    psis = [float(r["psi"]) for r in rows]
    colors = [
        "#B91C1C" if r["status"] == "Drift Alert" else ("#D97706" if r["status"] == "Watch" else ("#0F766E" if r["status"] == "Stable" else "#94A3B8"))
        for r in rows
    ]
    max_x = max(max(psis), 0.32) * 1.28
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=psis,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.2f} · {r['status'].replace('Drift Alert', 'Alert')}" for v, r in zip(psis, rows)],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color="#0F172A", family=PLOTLY_FONT_FAMILY),
            hovertemplate="<b>%{y}</b><br>PSI: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color="#D97706", line_width=1.2)
    fig.add_vline(x=0.25, line_dash="dash", line_color="#B91C1C", line_width=1.2)
    fig.add_annotation(x=0.10, y=1.05, yref="paper", text="0.10 Watch", showarrow=False, font=dict(size=9.5, color="#92400E"), xanchor="center")
    fig.add_annotation(x=0.25, y=1.05, yref="paper", text="0.25 Alert", showarrow=False, font=dict(size=9.5, color="#B91C1C"), xanchor="left", xshift=4)
    apply_editorial_layout(
        fig,
        height=325,
        margin=dict(l=8, r=78, t=34, b=40),
        xaxis=dict(title="PSI (vs Paris 2024 Train)", range=[0, max_x], gridcolor="#EDF2F7", automargin=True),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=labels, tickfont=dict(size=10, color="#0F172A"), automargin=True),
    )
    return fig


def plot_feature_distribution_overlay(
    feature_name: str,
    live_events: list[dict[str, Any]],
    train_feature_stats: dict[str, Any],
) -> go.Figure:
    pred_evs = [e for e in live_events if e.get("task") in ("predictor", "duel") and feature_name in (e.get("features") or {})]
    fig = go.Figure()

    if feature_name in DRIFT_NUMERIC_FEATURES:
        ref = (train_feature_stats or {}).get("numeric", {}).get(feature_name, {})
        if ref:
            xs = [ref.get("min", 0), ref.get("p05", 1), ref.get("p25", 2), ref.get("p50", 3), ref.get("p75", 4), ref.get("p95", 5), ref.get("max", 6)]
            # Show smooth reference quantile density approximation via bar shares
            mids = [0.5 * (xs[i] + xs[i + 1]) for i in range(6)]
            ref_shares = [5.0, 20.0, 25.0, 25.0, 20.0, 5.0]
            fig.add_trace(
                go.Bar(x=[f"{m:.1f}" for m in mids], y=ref_shares, name="Train Reference (%)", marker=dict(color="rgba(100,116,139,0.35)"))
            )
            vals = [float(e["features"][feature_name]) for e in pred_evs]
            if vals:
                edges = np.array(sorted(set(xs)), dtype=float)
                if len(edges) == 7:
                    e2 = edges.copy()
                    e2[0] = -np.inf
                    e2[-1] = np.inf
                    cnts, _ = np.histogram(vals, bins=e2)
                    obs_pct = (cnts / max(cnts.sum(), 1) * 100.0).tolist()
                    fig.add_trace(
                        go.Bar(x=[f"{m:.1f}" for m in mids], y=obs_pct, name=f"Live Queries (n={len(vals)})", marker=dict(color="#0F766E"))
                    )
        fig.update_layout(barmode="group")
        x_title = f"{_humanize_drift_feature(feature_name)} (Quantile Bin Center)"
    else:
        ref_cat = (train_feature_stats or {}).get("categorical", {}).get(feature_name, {})
        top_keys = list(ref_cat.keys())[:8]
        ref_pct = [round(float(ref_cat[k]) * 100.0, 1) for k in top_keys]
        vals = [str(e["features"][feature_name]) for e in pred_evs]
        obs_pct = [round(sum(1 for v in vals if v == k) / max(len(vals), 1) * 100.0, 1) for k in top_keys]
        fig.add_trace(go.Bar(x=top_keys, y=ref_pct, name="Train Reference (%)", marker=dict(color="rgba(100,116,139,0.38)")))
        fig.add_trace(go.Bar(x=top_keys, y=obs_pct, name=f"Live Queries (n={len(vals)})", marker=dict(color="#0F766E")))
        fig.update_layout(barmode="group")
        x_title = _humanize_drift_feature(feature_name)

    apply_editorial_layout(
        fig,
        height=300,
        margin=dict(l=40, r=18, t=30, b=38),
        xaxis=dict(title=x_title, gridcolor="#EDF2F7"),
        yaxis=dict(title="Share (%)", gridcolor="#EDF2F7"),
        show_top_legend=True,
    )
    return fig


def plot_latency_and_pred_shift(
    live_events: list[dict[str, Any]],
    test_probs_sample: list[float],
) -> go.Figure:
    fig = go.Figure()
    if test_probs_sample:
        fig.add_trace(
            go.Histogram(
                x=test_probs_sample,
                histnorm="probability density",
                nbinsx=20,
                name="Sealed Test P(Medal)",
                marker=dict(color="rgba(100,116,139,0.35)"),
                opacity=0.8,
            )
        )
    live_probs = [
        float(e["prediction_value"])
        for e in live_events
        if e.get("task") == "predictor" and isinstance(e.get("prediction_value"), (int, float))
    ]
    if live_probs:
        fig.add_trace(
            go.Histogram(
                x=live_probs,
                histnorm="probability density",
                nbinsx=16,
                name=f"Live Queries (n={len(live_probs)})",
                marker=dict(color="#C59B27"),
                opacity=0.65,
            )
        )
    apply_editorial_layout(
        fig,
        height=300,
        margin=dict(l=40, r=18, t=30, b=38),
        barmode="overlay",
        xaxis=dict(title="Calibrated P(Medallist)", range=[0, 1], gridcolor="#EDF2F7"),
        yaxis=dict(title="Density", gridcolor="#EDF2F7"),
        show_top_legend=True,
    )
    return fig


def plot_model_arena_comparison(
    baseline_json: dict[str, Any],
    metadata_json: dict[str, Any],
    clustering_json: dict[str, Any],
    delegation_json: dict[str, Any],
    task_view: str = "task1",
    advancement_json: dict[str, Any] | None = None,
    matchup_json: dict[str, Any] | None = None,
    nlp_json: dict[str, Any] | None = None,
    investment_json: dict[str, Any] | None = None,
    career_json: dict[str, Any] | None = None,
) -> go.Figure:
    fig = go.Figure()
    if task_view == "task6":
        nj = nlp_json or {}
        rows = list(nj.get("benchmark_rows", []))
        labels = [r["model_family"].replace("_tfidf", "").replace("_", " ").upper() for r in rows]
        top1 = [float(r["top1_accuracy"]) for r in rows]
        top3 = [float(r["top3_accuracy"]) for r in rows]
        top5 = [float(r["top5_accuracy"]) for r in rows]
        if nj.get("test_metrics"):
            labels.append("Sealed Test")
            top1.append(float(nj["test_metrics"]["top1_accuracy"]))
            top3.append(float(nj["test_metrics"]["top3_accuracy"]))
            top5.append(float(nj["test_metrics"]["top5_accuracy"]))
        if labels:
            fig.add_trace(go.Bar(x=labels, y=top1, name="Top-1 Acc", marker=dict(color="#334155"), text=[f"{v:.2f}" for v in top1], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=top3, name="Top-3 Acc", marker=dict(color="#0F766E"), text=[f"{v:.2f}" for v in top3], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=top5, name="Top-5 Acc", marker=dict(color="#D97706"), text=[f"{v:.2f}" for v in top5], textposition="outside"))
        apply_editorial_layout(fig, height=355, margin=dict(l=54, r=20, t=38, b=58), barmode="group",
            xaxis=dict(title="Task 6 NLP Bio → 45-Sport Family / Sealed Test", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Accuracy", standoff=10), range=[0, 1.09], automargin=True, gridcolor="#EDF2F7"), show_top_legend=True)
        return fig

    if task_view == "task7":
        ij = investment_json or {}
        rows = list(ij.get("benchmark_rows", []))
        labels = [r["model_family"].upper() for r in rows]
        pr_v = [float(r["pr_auc"]) for r in rows]
        roc_v = [float(r["roc_auc"]) for r in rows]
        if ij.get("test_metrics"):
            labels.append("Sealed Test")
            pr_v.append(float(ij["test_metrics"]["pr_auc"]))
            roc_v.append(float(ij["test_metrics"]["roc_auc"]))
        if labels:
            fig.add_trace(go.Bar(x=labels, y=pr_v, name="PR-AUC", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in pr_v], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=roc_v, name="ROC-AUC", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in roc_v], textposition="outside"))
        apply_editorial_layout(fig, height=355, margin=dict(l=54, r=20, t=38, b=58), barmode="group",
            xaxis=dict(title="Task 7 Country Sport Investment Advisor (Country-Grouped CV / Test)", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Metric Score", standoff=10), range=[0, 1.08], automargin=True, gridcolor="#EDF2F7"), show_top_legend=True)
        return fig

    if task_view == "task8":
        cj = career_json or {}
        rows = list(cj.get("benchmark_rows", []))
        labels = [r["model_family"].upper() for r in rows]
        pr_v = [float(r["pr_auc"]) for r in rows]
        roc_v = [float(r["roc_auc"]) for r in rows]
        if cj.get("test_metrics"):
            labels.append("Sealed Test")
            pr_v.append(float(cj["test_metrics"]["pr_auc"]))
            roc_v.append(float(cj["test_metrics"]["roc_auc"]))
        if labels:
            fig.add_trace(go.Bar(x=labels, y=pr_v, name="PR-AUC", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in pr_v], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=roc_v, name="ROC-AUC", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in roc_v], textposition="outside"))
        apply_editorial_layout(fig, height=355, margin=dict(l=54, r=20, t=38, b=58), barmode="group",
            xaxis=dict(title="Task 8 Peak Age Career Trajectory Engine B (5-Fold CV / Test)", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Metric Score", standoff=10), range=[0, 1.08], automargin=True, gridcolor="#EDF2F7"), show_top_legend=True)
        return fig

    if task_view == "task4":
        adv_j = advancement_json or {}
        rows = list(adv_j.get("benchmark_rows", []))
        labels = [r["model_family"].upper() for r in rows]
        pr_vals = [float(r["pr_auc"]) for r in rows]
        roc_vals = [float(r["roc_auc"]) for r in rows]
        if adv_j.get("test_metrics"):
            labels.append("Sealed Test")
            pr_vals.append(float(adv_j["test_metrics"]["pr_auc"]))
            roc_vals.append(float(adv_j["test_metrics"]["roc_auc"]))
        if labels:
            fig.add_trace(go.Bar(x=labels, y=pr_vals, name="PR-AUC (Avg Precision)", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in pr_vals], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=roc_vals, name="ROC-AUC", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in roc_vals], textposition="outside"))
        apply_editorial_layout(
            fig,
            height=355,
            margin=dict(l=54, r=20, t=38, b=58),
            barmode="group",
            xaxis=dict(title="Task 4 Road-to-Final Family / Sealed Test (Event-Grouped)", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Metric Score", standoff=10), range=[0, 1.08], automargin=True, gridcolor="#EDF2F7"),
            show_top_legend=True,
        )
        return fig

    if task_view == "task5":
        mat_j = matchup_json or {}
        rows = list(mat_j.get("benchmark_rows", []))
        labels = [r["model_family"].upper() for r in rows]
        roc_vals = [float(r["roc_auc"]) for r in rows]
        acc_vals = [float(r["accuracy"]) for r in rows]
        if mat_j.get("test_metrics"):
            labels.append("Sealed Test")
            roc_vals.append(float(mat_j["test_metrics"]["roc_auc"]))
            acc_vals.append(float(mat_j["test_metrics"]["accuracy"]))
        if labels:
            fig.add_trace(go.Bar(x=labels, y=roc_vals, name="ROC-AUC", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in roc_vals], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=acc_vals, name="Accuracy", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in acc_vals], textposition="outside"))
        apply_editorial_layout(
            fig,
            height=355,
            margin=dict(l=54, r=20, t=38, b=58),
            barmode="group",
            xaxis=dict(title="Task 5 Match Win (A vs B) Family / Sealed Test (Symmetric)", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Metric Score", standoff=10), range=[0, 1.08], automargin=True, gridcolor="#EDF2F7"),
            show_top_legend=True,
        )
        return fig

    if task_view == "task2":
        rows = clustering_json.get("benchmark_rows", [])
        if rows:
            df = pd.DataFrame(rows)
            for algo, grp in df.groupby("algorithm"):
                g = grp.sort_values("k")
                fig.add_trace(go.Scatter(x=g["k"], y=g["silhouette"], mode="lines+markers", name=algo, line=dict(width=2.2)))
        apply_editorial_layout(
            fig,
            height=345,
            margin=dict(l=62, r=20, t=34, b=48),
            xaxis=dict(title="Number of Sport Archetype Clusters (k)", automargin=True, gridcolor="#EDF2F7"),
            yaxis=dict(title=dict(text="Silhouette Score", standoff=10), automargin=True, gridcolor="#EDF2F7"),
            show_top_legend=True,
        )
        return fig

    if task_view == "task3":
        nice_map = {
            "catboost_log1p": "CatBoost (log)",
            "lgbm_log1p": "LightGBM (log)",
            "rf_log1p": "Random Forest (log)",
            "ridge_log1p": "Ridge (log)",
            "tweedie": "Tweedie GLM",
            "poisson": "Poisson GLM",
        }
        rows = delegation_json.get("benchmark_rows", [])
        if rows:
            labels = [nice_map.get(r["model_family"], r["model_family"].replace("_", " ").title()) for r in rows]
            rmsle = [r["rmsle"] for r in rows]
            rho = [r["spearman_rho"] for r in rows]
            fig.add_trace(go.Bar(x=labels, y=rmsle, name="RMSLE (lower better)", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in rmsle], textposition="outside"))
            fig.add_trace(go.Bar(x=labels, y=rho, name="Spearman ρ (higher better)", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in rho], textposition="outside"))
        apply_editorial_layout(
            fig,
            height=355,
            margin=dict(l=62, r=20, t=38, b=58),
            barmode="group",
            xaxis=dict(title="206-NOC Delegation Regression Family", automargin=True, gridcolor="#EDF2F7", tickangle=-12),
            yaxis=dict(title=dict(text="Score", standoff=10), range=[0, 1.06], automargin=True, gridcolor="#EDF2F7"),
            show_top_legend=True,
        )
        return fig

    # Default: Task 1 Classifier Arena
    short_map = {
        "catboost": "CatBoost",
        "rf": "RF",
        "lgbm": "LightGBM",
        "xgb": "XGBoost",
        "logreg": "LogReg",
    }
    results = list(baseline_json.get("results", []))
    labels = [short_map.get(r["model_family"], r["model_family"].upper()) for r in results]
    pr_vals = [float(r["cv_pr_auc_mean"]) for r in results]
    roc_vals = [float(r["cv_roc_auc_mean"]) for r in results]

    if metadata_json.get("oof_ensemble_metrics"):
        labels.append("Ens. v2 OOF")
        pr_vals.append(float(metadata_json["oof_ensemble_metrics"]["pr_auc"]))
        roc_vals.append(float(metadata_json["oof_ensemble_metrics"]["roc_auc"]))
    if metadata_json.get("test_metrics_calibrated"):
        labels.append("Ens. v2 Test")
        pr_vals.append(float(metadata_json["test_metrics_calibrated"]["pr_auc"]))
        roc_vals.append(float(metadata_json["test_metrics_calibrated"]["roc_auc"]))
    if metadata_json.get("group_stratified_audit"):
        labels.append("Unseen Cohort")
        pr_vals.append(float(metadata_json["group_stratified_audit"]["pr_auc_mean"]))
        roc_vals.append(float(metadata_json["group_stratified_audit"]["roc_auc_mean"]))

    fig.add_trace(go.Bar(x=labels, y=pr_vals, name="PR-AUC (Avg Precision)", marker=dict(color="#0F766E"), text=[f"{v:.3f}" for v in pr_vals], textposition="outside"))
    fig.add_trace(go.Bar(x=labels, y=roc_vals, name="ROC-AUC", marker=dict(color="#D97706"), text=[f"{v:.3f}" for v in roc_vals], textposition="outside"))
    apply_editorial_layout(
        fig,
        height=360,
        margin=dict(l=54, r=20, t=34, b=64),
        barmode="group",
        xaxis=dict(title=dict(text="Task 1 Model / Evaluation Protocol", standoff=10), tickangle=-15, automargin=True, gridcolor="#EDF2F7"),
        yaxis=dict(title=dict(text="Metric Score", standoff=10), range=[0, 1.08], automargin=True, gridcolor="#EDF2F7"),
        show_top_legend=True,
    )
    return fig
