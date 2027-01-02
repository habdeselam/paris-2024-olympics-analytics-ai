"""Task 6: NLP + Profile Sport Classifier ('What Sport Fits This Bio?' — 45 Olympic sports)."""

import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.config import ROOT_DIR
from src.ml.features import load_ml_source_tables
from src.ui.chart_theme import PLOTLY_FONT_FAMILY, apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_NLP_BUNDLE = MODELS_DIR / "nlp_sport_classifier.joblib"

BIO_TEXT_COLS: tuple[str, ...] = (
    "occupation",
    "hobbies",
    "education",
    "reason",
    "hero",
    "philosophy",
    "other_sports",
)

EXCLUDED_NLP_LEAKAGE_COLS: tuple[str, ...] = (
    "primary_discipline",
    "disciplines",
    "events",
    "gold_count",
    "silver_count",
    "bronze_count",
    "total_medals",
    "is_medallist",
    "best_rank",
    "num_result_entries",
    "code",
    "name",
)

NLP_NUMERIC_COLS: list[str] = [
    "age",
    "height_cm",
    "has_height",
    "is_team_athlete",
    "num_languages",
    "bio_char_len",
]

NLP_CAT_COLS: list[str] = ["gender", "continent"]

NLP_FAMILIES: tuple[str, ...] = (
    "logreg_tfidf",
    "sgd_log_tfidf",
    "linearsvc_cal",
    "ridge_cal",
)

NLP_PRESETS: list[dict[str, Any]] = [
    {
        "key": "np_swimmer",
        "label": "Tall Pool Swimmer",
        "bio_text": "University student who loves swimming laps, water, freestyle racing, pool training, listening to music before races, and recovery.",
        "age": 21.0,
        "height_cm": 191.0,
        "gender": "Male",
        "is_team_athlete": False,
        "num_languages": 2,
        "continent": "Europe",
    },
    {
        "key": "np_combat",
        "label": "Combat & Boxing Grit",
        "bio_text": "Determined fighter inspired by Muhammad Ali. Loves sparring, heavy bag boxing gloves, strength workouts, staying disciplined for family and ring discipline.",
        "age": 25.0,
        "height_cm": 178.0,
        "gender": "Female",
        "is_team_athlete": False,
        "num_languages": 2,
        "continent": "Africa",
    },
    {
        "key": "np_sprinter",
        "label": "Track Sprinter",
        "bio_text": "Fast runner since childhood. Loves sprinting on the track, speed drills, Usain Bolt hero, running shoes, stadium crowds and athletics training.",
        "age": 24.0,
        "height_cm": 182.0,
        "gender": "Male",
        "is_team_athlete": False,
        "num_languages": 2,
        "continent": "North America",
    },
    {
        "key": "np_team_ball",
        "label": "Team Ball Athlete",
        "bio_text": "Competitive teammate playing indoor court ball games since high school. Loves passing, shooting hoops, tactical defense, captain leadership and team spirit.",
        "age": 26.0,
        "height_cm": 196.0,
        "gender": "Female",
        "is_team_athlete": True,
        "num_languages": 2,
        "continent": "North America",
    },
    {
        "key": "np_gymnast",
        "label": "Gymnast & Acrobat",
        "bio_text": "Started gymnastics at age four. Loves flexibility, artistic beam routines, balance, acrobatics, dance music and precise tumbling on the mat.",
        "age": 18.0,
        "height_cm": 156.0,
        "gender": "Female",
        "is_team_athlete": False,
        "num_languages": 2,
        "continent": "Africa",
    },
    {
        "key": "np_outdoor",
        "label": "Ocean & Sailing",
        "bio_text": "Loves the ocean, wind, waves, boats, coastal navigation, reading weather forecasts, sailing races and spending mornings outdoors on the sea.",
        "age": 28.0,
        "height_cm": 179.0,
        "gender": "Male",
        "is_team_athlete": False,
        "num_languages": 3,
        "continent": "Oceania",
    },
]

_WS_RE = re.compile(r"\s+")
_QUOTE_META_RE = re.compile(r"\([^)]*\d{4}[^)]*\)")
MAX_BIO_CHARS = 4000


def _clean_bio_text(raw: str) -> str:
    txt = str(raw or "")[:MAX_BIO_CHARS]
    txt = _QUOTE_META_RE.sub(" ", txt)
    txt = txt.replace("\n", " ").replace("\r", " ")
    return _WS_RE.sub(" ", txt).strip()


def build_sport_nlp_dataset(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build strictly pre-Games NLP bio + demographic profile dataset across 45 sports."""
    src = tables if tables is not None else load_ml_source_tables()
    ath = src["athletes"].copy()

    parts = [ath[c].fillna("").astype(str) for c in BIO_TEXT_COLS if c in ath.columns]
    combined = parts[0]
    for p in parts[1:]:
        combined = combined + " " + p
    bio_clean = combined.map(_clean_bio_text)

    ht_raw = pd.to_numeric(ath["height_cm"], errors="coerce")
    X = pd.DataFrame(
        {
            "bio_text": bio_clean,
            "age": pd.to_numeric(ath["age"], errors="coerce"),
            "height_cm": ht_raw,
            "has_height": ht_raw.notna().astype(float),
            "is_team_athlete": ath["is_team_athlete"].fillna(False).astype(bool).astype(float),
            "num_languages": pd.to_numeric(ath["num_languages"], errors="coerce").fillna(1.0),
            "bio_char_len": bio_clean.str.len().astype(float),
            "gender": ath["gender"].fillna("Unknown").astype(str),
            "continent": ath["continent"].fillna("Unknown").astype(str),
        }
    ).reset_index(drop=True)

    overlap = set(X.columns) & set(EXCLUDED_NLP_LEAKAGE_COLS)
    assert not overlap, f"Zero-leakage violation in Task 6: {overlap}"

    y = ath["primary_discipline"].fillna("Unknown").astype(str).reset_index(drop=True)
    classes = sorted(y.unique().tolist())
    return X, y, classes


def default_nlp_params(family: str) -> dict[str, Any]:
    """Return baseline hyperparameters for Task 6 model families."""
    base_tfidf = {"max_features": 3500, "ngram_max": 2, "min_df": 2, "sublinear_tf": True}
    if family == "logreg_tfidf":
        return {**base_tfidf, "C": 3.0, "max_iter": 600}
    if family == "sgd_log_tfidf":
        return {**base_tfidf, "alpha": 1e-4, "max_iter": 1000}
    if family == "linearsvc_cal":
        return {**base_tfidf, "C": 0.8}
    if family == "ridge_cal":
        return {**base_tfidf, "alpha": 1.5}
    raise ValueError(f"Unknown NLP sport classifier family '{family}'.")


def build_nlp_pipeline(
    family: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build sparse-friendly TF-IDF + numeric + OHE pipeline for 45-sport classification."""
    p = {**default_nlp_params(family), **(params or {})}
    tfidf = TfidfVectorizer(
        max_features=int(p.get("max_features", 3500)),
        ngram_range=(1, int(p.get("ngram_max", 2))),
        min_df=int(p.get("min_df", 2)),
        sublinear_tf=bool(p.get("sublinear_tf", True)),
        stop_words="english",
    )
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        [
            ("text", tfidf, "bio_text"),
            ("num", num_pipe, NLP_NUMERIC_COLS),
            ("cat", cat_pipe, NLP_CAT_COLS),
        ],
        remainder="drop",
    )

    if family == "logreg_tfidf":
        clf: Any = LogisticRegression(
            C=float(p.get("C", 3.0)),
            max_iter=int(p.get("max_iter", 600)),
            random_state=random_state,
        )
    elif family == "sgd_log_tfidf":
        clf = SGDClassifier(
            loss="log_loss",
            alpha=float(p.get("alpha", 1e-4)),
            max_iter=int(p.get("max_iter", 1000)),
            random_state=random_state,
        )
    elif family == "linearsvc_cal":
        clf = CalibratedClassifierCV(
            LinearSVC(C=float(p.get("C", 0.8)), random_state=random_state),
            cv=3,
            method="sigmoid",
        )
    elif family == "ridge_cal":
        clf = CalibratedClassifierCV(
            RidgeClassifier(alpha=float(p.get("alpha", 1.5))),
            cv=3,
            method="sigmoid",
        )
    else:
        raise ValueError(f"Unknown NLP sport classifier family '{family}'.")
    return Pipeline([("prep", prep), ("clf", clf)])


def _eval_multiclass(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[str(lbl)] for lbl in y_true], dtype=int)
    pp = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0)
    pp = pp / pp.sum(axis=1, keepdims=True)
    order = np.argsort(-pp, axis=1)

    top1 = float(np.mean(order[:, 0] == y_idx))
    top3 = float(np.mean([y_idx[i] in order[i, :3] for i in range(len(y_idx))]))
    top5 = float(np.mean([y_idx[i] in order[i, :5] for i in range(len(y_idx))]))
    macro_f1 = float(f1_score(y_idx, order[:, 0], average="macro", zero_division=0))
    ll = float(log_loss(y_idx, pp, labels=list(range(len(classes)))))
    return {
        "top1_accuracy": round(top1, 4),
        "top3_accuracy": round(top3, 4),
        "top5_accuracy": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "log_loss": round(ll, 4),
    }


def evaluate_nlp_cv(
    family: str,
    params: dict[str, Any] | None,
    X_tv: pd.DataFrame,
    y_tv: pd.Series,
    classes: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run stratified 5-fold CV over Train+Val returning aligned OOF probabilities."""
    pipe = build_nlp_pipeline(family, params=params, random_state=random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    oof = np.zeros((len(X_tv), len(classes)), dtype=float)
    y_arr = y_tv.to_numpy()
    for tr_i, va_i in skf.split(X_tv, y_arr):
        est = clone(pipe)
        est.fit(X_tv.iloc[tr_i], y_arr[tr_i])
        fold_p = est.predict_proba(X_tv.iloc[va_i])
        fold_cls = list(est.classes_)
        for j, c in enumerate(fold_cls):
            oof[va_i, cls_to_idx[str(c)]] = fold_p[:, j]
    return oof, _eval_multiclass(y_arr, oof, classes)


def fit_sport_nlp_bundle(
    tables: dict[str, pd.DataFrame] | None = None,
    family_params: dict[str, dict[str, Any]] | None = None,
    return_diagnostics: bool = False,
) -> Any:
    """Benchmark 4 sparse NLP+profile classifiers across 45 Olympic sports."""
    X, y, classes = build_sport_nlp_dataset(tables)
    fparams = family_params or {}

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, te_idx = next(sss.split(X, y))
    X_tv, y_tv = X.iloc[tv_idx].reset_index(drop=True), y.iloc[tv_idx].reset_index(drop=True)
    X_te, y_te = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)

    bench_rows: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {}
    for fam in NLP_FAMILIES:
        oof, m = evaluate_nlp_cv(fam, fparams.get(fam), X_tv, y_tv, classes, n_splits=5, random_state=42)
        oof_map[fam] = oof
        bench_rows.append({"model_family": fam, **m})

    bench_rows.sort(key=lambda r: (-r["top3_accuracy"], -r["top1_accuracy"], r["log_loss"]))
    chosen_family = bench_rows[0]["model_family"]
    chosen_cv = bench_rows[0]

    # Evaluate champion on Sealed Test
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    est_tv = build_nlp_pipeline(chosen_family, params=fparams.get(chosen_family), random_state=42)
    est_tv.fit(X_tv, y_tv.to_numpy())
    raw_te_p = est_tv.predict_proba(X_te)
    p_te = np.zeros((len(X_te), len(classes)), dtype=float)
    for j, c in enumerate(est_tv.classes_):
        p_te[:, cls_to_idx[str(c)]] = raw_te_p[:, j]
    test_metrics = _eval_multiclass(y_te.to_numpy(), p_te, classes)

    # Fit production pipeline on 100% of athletes
    prod_model = build_nlp_pipeline(chosen_family, params=fparams.get(chosen_family), random_state=42)
    prod_model.fit(X, y.to_numpy())

    # Extract compact per-sport top indicative TF-IDF terms for keyword explanations
    top_terms_by_sport: dict[str, list[str]] = {}
    try:
        vec = prod_model.named_steps["prep"].named_transformers_["text"]
        vocab = vec.get_feature_names_out()
        n_txt = len(vocab)
        clf_obj = prod_model.named_steps["clf"]
        coef = getattr(clf_obj, "coef_", None)
        if coef is not None and coef.shape[0] == len(prod_model.classes_):
            for i, sp in enumerate(prod_model.classes_):
                w_txt = coef[i, :n_txt]
                top_idx = np.argsort(-w_txt)[:25]
                top_terms_by_sport[str(sp)] = [str(vocab[k]) for k in top_idx if w_txt[k] > 0.0]
    except Exception:
        top_terms_by_sport = {}

    metadata = {
        "chosen_model": chosen_family,
        "tuned_families": sorted(fparams.keys()),
        "cv_strategy": "StratifiedKFold(5-fold over 11,113 athletes, 45 sports; 20% sealed test)",
        "n_rows": int(len(X)),
        "n_train_val": int(len(X_tv)),
        "n_test": int(len(X_te)),
        "n_classes": int(len(classes)),
        "cv_metrics_oof": {k: float(v) for k, v in chosen_cv.items() if isinstance(v, (int, float))},
        "test_metrics": test_metrics,
        "benchmark_rows": bench_rows,
    }

    bundle = {
        "model": prod_model,
        "classes": classes,
        "chosen_family": chosen_family,
        "top_terms_by_sport": top_terms_by_sport,
        "presets": list(NLP_PRESETS),
        "valid_continents": sorted(X["continent"].unique().tolist()),
        "valid_genders": ["Female", "Male"],
        "benchmark_df": pd.DataFrame(bench_rows),
        "metadata": metadata,
    }
    if not return_diagnostics:
        return bundle
    return bundle, {"y_test": y_te.to_numpy(), "p_test": p_te, "classes": classes}


class BioSportClassifier:
    """Consumer-friendly NLP Bio + Profile → Top-5 Olympic Sports classifier."""

    def __init__(self, bundle: dict[str, Any], source_ref: str = "local") -> None:
        self.bundle = bundle
        self.source_ref = source_ref
        self.model: Pipeline = bundle["model"]
        self.classes: list[str] = list(bundle["classes"])
        self.top_terms_by_sport: dict[str, list[str]] = bundle.get("top_terms_by_sport", {})
        self.presets: list[dict[str, Any]] = list(bundle.get("presets", NLP_PRESETS))
        self.valid_continents: list[str] = list(bundle.get("valid_continents", ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]))
        self.valid_genders: list[str] = list(bundle.get("valid_genders", ["Female", "Male"]))
        self.metadata: dict[str, Any] = bundle["metadata"]

    @classmethod
    def from_local(cls, bundle_path: Path = DEFAULT_NLP_BUNDLE) -> "BioSportClassifier":
        return cls(joblib.load(bundle_path), source_ref=str(bundle_path))

    def _extract_matched_clues(self, bio_clean: str, top_sport: str) -> list[str]:
        low = bio_clean.lower()
        tokens = set(re.findall(r"[a-z]{3,}", low))
        hits: list[str] = []
        for term in self.top_terms_by_sport.get(top_sport, []):
            if " " in term:
                if term in low:
                    hits.append(term)
            elif term in tokens:
                hits.append(term)
            if len(hits) >= 5:
                break
        if not hits:
            # Fallback to direct linear contribution check (unwrapping CalibratedClassifierCV if needed)
            try:
                prep = self.model.named_steps["prep"]
                clf = self.model.named_steps["clf"]
                vec = prep.named_transformers_["text"]
                coef_mat = getattr(clf, "coef_", None)
                if coef_mat is None and hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
                    est_inner = getattr(clf.calibrated_classifiers_[0], "estimator", None) or getattr(
                        clf.calibrated_classifiers_[0], "base_estimator", None
                    )
                    if est_inner is not None and hasattr(est_inner, "coef_"):
                        mats = [
                            getattr(getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None), "coef_", None)
                            for cc in clf.calibrated_classifiers_
                        ]
                        valid_mats = [m for m in mats if m is not None]
                        if valid_mats:
                            coef_mat = np.mean(valid_mats, axis=0)
                if coef_mat is not None:
                    cls_list = [str(c) for c in self.model.classes_]
                    ci = cls_list.index(top_sport)
                    x_vec = vec.transform([bio_clean])
                    nz = x_vec.nonzero()[1]
                    vocab = vec.get_feature_names_out()
                    scored = [(float(x_vec[0, j] * coef_mat[ci, j]), str(vocab[j])) for j in nz]
                    scored.sort(reverse=True)
                    hits = [t for sc, t in scored if sc > 0][:5]
            except Exception:
                pass
        return hits

    def predict_sport(
        self,
        bio_text: str,
        age: float = 24.0,
        height_cm: float | None = None,
        gender: str = "Female",
        is_team_athlete: bool = False,
        num_languages: int = 2,
        continent: str = "Africa",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Predict Top-K matching Olympic sports from free-text bio & basic profile."""
        t0 = time.perf_counter()
        bio_clean = _clean_bio_text(bio_text)
        has_h = height_cm is not None and float(height_cm or 0) > 0
        row = pd.DataFrame(
            [
                {
                    "bio_text": bio_clean,
                    "age": float(age),
                    "height_cm": float(height_cm) if has_h else np.nan,
                    "has_height": 1.0 if has_h else 0.0,
                    "is_team_athlete": 1.0 if bool(is_team_athlete) else 0.0,
                    "num_languages": float(num_languages),
                    "bio_char_len": float(len(bio_clean)),
                    "gender": str(gender),
                    "continent": str(continent),
                }
            ]
        )
        probs = np.asarray(self.model.predict_proba(row)[0], dtype=float)
        probs = probs / max(probs.sum(), 1e-9)
        cls_list = [str(c) for c in self.model.classes_]
        order = np.argsort(-probs)[: max(1, int(top_k))]

        top_sports = [
            {
                "rank": idx + 1,
                "sport": cls_list[i],
                "prob": float(probs[i]),
                "pct": round(float(probs[i] * 100.0), 1),
            }
            for idx, i in enumerate(order)
        ]
        top_sport = top_sports[0]["sport"]
        top_pct = top_sports[0]["pct"]
        cum_pct = round(sum(s["pct"] for s in top_sports), 1)
        clues = self._extract_matched_clues(bio_clean, top_sport)

        if top_pct >= 45.0:
            conf_label, conf_tone = "Strong match", ""
            conf_desc = "Clear words and profile traits line up closely with this sport"
        elif top_pct >= 25.0:
            conf_label, conf_tone = "Good fit", ""
            conf_desc = "Solid match, with 1–2 closely related sports in contention"
        else:
            conf_label, conf_tone = "Open field", "gold"
            conf_desc = "Versatile profile that could fit several Olympic sports — add more detail!"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "top_sports": top_sports,
            "top_sport": top_sport,
            "top_pct": top_pct,
            "top5_cumulative_pct": min(100.0, cum_pct),
            "confidence_label": conf_label,
            "confidence_tone": conf_tone,
            "confidence_desc": conf_desc,
            "matched_clues": clues,
            "latency_ms": round(latency_ms, 2),
        }

    def plot_top5_sports(self, result: dict[str, Any], height: int = 255) -> go.Figure:
        """Horizontal bar chart of Top-5 matching Olympic sports."""
        items = list(reversed(result.get("top_sports", [])))
        labels = [it["sport"] for it in items]
        vals = [it["pct"] for it in items]
        colors = ["#0F766E" if i == len(items) - 1 else "#64748B" for i in range(len(items))]
        span = max(vals, default=20.0)

        fig = go.Figure(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color="#0F172A", family=PLOTLY_FONT_FAMILY),
                hovertemplate="<b>%{y}</b><br>Match score: %{x:.1f}%<extra></extra>",
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=12, r=52, t=12, b=34),
            xaxis=dict(
                title=dict(text="Predicted Sport Match (%)", font=dict(size=10.5, color="#475569")),
                range=[0, max(span * 1.28, 25.0)],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=False,
                categoryorder="array",
                categoryarray=labels,
                tickfont=dict(size=10.5, color="#0F172A"),
                automargin=True,
            ),
        )
        return fig
