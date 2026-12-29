"""Actionable counterfactual 'Path to Podium' solver (strictly respecting immutable traits)."""

from typing import Any

import numpy as np

IMMUTABLE_FEATURES: frozenset[str] = frozenset(
    {"country_code", "gender", "continent", "is_host_country"}
)


def _safe_copy_patch(base_inputs: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Copy base profile and apply only mutable levers."""
    out = dict(base_inputs)
    for key, val in patch.items():
        if key in IMMUTABLE_FEATURES:
            raise ValueError(f"Refusing to perturb immutable feature '{key}'.")
        out[key] = val
    return out


def generate_counterfactuals(
    predictor: Any,
    user_inputs: dict[str, Any],
    base_prob: float,
    top_k: int = 3,
) -> dict[str, Any]:
    """Score realistic pre-Games counterfactual perturbations in one vectorized batch."""
    refs = predictor.reference_tables
    sp = str(user_inputs.get("primary_discipline", "Swimming"))
    sp_info = refs.get("sport_lookup", {}).get(sp, {})
    sport_num_events = int(round(float(sp_info.get("sport_num_events", 8.0))))
    sport_team_share = float(sp_info.get("sport_team_athlete_share", 0.0))
    med_field = max(float(sp_info.get("sport_med_event_field_size", 32.0)), 3.0)

    cur_events = int(max(1, round(float(user_inputs.get("num_events", 1) or 1))))
    cur_disc = int(max(1, round(float(user_inputs.get("num_disciplines", 1) or 1))))
    cur_team = bool(user_inputs.get("is_team_athlete", False))
    cur_team_cnt = int(round(float(user_inputs.get("team_count", 0) or 0)))
    cur_coach = str(user_inputs.get("coach_nationality_match", "None"))
    cur_age = float(user_inputs.get("age", 25.0))
    cur_has_rel = bool(user_inputs.get("has_sporting_relatives", False))

    candidates: list[dict[str, Any]] = []

    # 1. Event load (+1 and +2 capped at sport events)
    for delta in (1, 2):
        new_ev = cur_events + delta
        if new_ev <= min(sport_num_events, 8):
            patch = {
                "num_events": new_ev,
                "entry_podium_exposure": new_ev * 3.0 / med_field,
            }
            candidates.append(
                {
                    "id": f"events_plus_{delta}",
                    "title": f"Enter +{delta} Event{'s' if delta > 1 else ''}",
                    "detail": f"Expand entry slate from {cur_events} → {new_ev} events in {sp}.",
                    "category": "Event Strategy",
                    "patch": patch,
                    "inputs": _safe_copy_patch(user_inputs, patch),
                }
            )

    # 2. Team / Relay roster participation
    if sport_team_share > 0.05 and (not cur_team or cur_team_cnt < 2):
        new_tc = max(1, cur_team_cnt + 1)
        patch = {
            "is_team_athlete": True,
            "team_count": min(new_tc, 3),
        }
        candidates.append(
            {
                "id": "join_team_relay",
                "title": "Add Team / Relay Entry",
                "detail": f"Compete on {min(new_tc, 3)} team/relay squad(s) ({sport_team_share*100:.0f}% of {sp} field).",
                "category": "Squad Entry",
                "patch": patch,
                "inputs": _safe_copy_patch(user_inputs, patch),
            }
        )

    # 3. Domestic coaching support
    if cur_coach != "Domestic":
        patch = {"has_coach": True, "coach_nationality_match": "Domestic"}
        candidates.append(
            {
                "id": "domestic_coach",
                "title": "Dedicated Domestic Coach",
                "detail": "Pair athlete with a registered domestic national/personal coach.",
                "category": "Coaching",
                "patch": patch,
                "inputs": _safe_copy_patch(user_inputs, patch),
            }
        )

    # 4. Multi-discipline cross-entry
    if cur_disc == 1:
        patch = {
            "num_disciplines": 2,
            "num_events": min(cur_events + 1, max(sport_num_events, cur_events + 1)),
        }
        patch["entry_podium_exposure"] = patch["num_events"] * 3.0 / med_field
        candidates.append(
            {
                "id": "cross_discipline",
                "title": "Dual-Discipline Crossover",
                "detail": "Add a complementary discipline entry (e.g., Swimming + Marathon Swim).",
                "category": "Cross-Entry",
                "patch": patch,
                "inputs": _safe_copy_patch(user_inputs, patch),
            }
        )

    # 5. Profile completeness / media readiness (for sparse entries)
    if float(user_inputs.get("bio_richness_score", 3.0) or 0.0) < 5.0:
        patch = {"has_bio": True, "bio_richness_score": 6.0}
        candidates.append(
            {
                "id": "profile_depth",
                "title": "Higher Pre-Games Profile Depth",
                "detail": "Historical proxy: athletes with fuller OIS bios tend to have richer international pedigrees.",
                "category": "Context Proxy",
                "patch": patch,
                "inputs": _safe_copy_patch(user_inputs, patch),
            }
        )

    # 6. Age curve scan (9 points across sport p15–p85)
    p15 = max(16.0, float(sp_info.get("sport_age_p15", 20.0)))
    p85 = min(42.0, float(sp_info.get("sport_age_p85", 33.0)))
    if p85 <= p15 + 2.0:
        p15, p85 = 18.0, 34.0
    age_grid = np.round(np.linspace(p15, p85, 9), 1).tolist()
    age_rows = [_safe_copy_patch(user_inputs, {"age": float(a)}) for a in age_grid]

    all_rows = [c["inputs"] for c in candidates] + age_rows
    all_probs = predictor.predict_batch_proba(all_rows)
    n_cand = len(candidates)

    age_probs = all_probs[n_cand:]
    age_curve = [
        {"age": float(a), "probability": round(float(p), 5)}
        for a, p in zip(age_grid, age_probs)
    ]
    best_idx = int(np.argmax(age_probs))
    best_age = float(age_grid[best_idx])
    best_age_prob = float(age_probs[best_idx])

    if abs(best_age - cur_age) >= 1.0:
        candidates.append(
            {
                "id": "peak_age",
                "title": f"Peak Age Window ({best_age:.1f} yrs)",
                "detail": f"Model peak in {sp} sits at {best_age:.1f}y vs current {cur_age:.1f}y.",
                "category": "Timing",
                "patch": {"age": best_age},
                "inputs": age_rows[best_idx],
            }
        )
        cand_probs = list(all_probs[:n_cand]) + [best_age_prob]
    else:
        cand_probs = list(all_probs[:n_cand])

    # Score & rank levers (keep positive lifts first; fallback to smallest negative if already maxed out)
    scored: list[dict[str, Any]] = []
    for c, prob in zip(candidates, cand_probs):
        delta_pp = (float(prob) - float(base_prob)) * 100.0
        scored.append(
            {
                "id": c["id"],
                "title": c["title"],
                "detail": c["detail"],
                "category": c["category"],
                "new_probability": round(float(prob), 5),
                "delta_pp": round(delta_pp, 2),
                "patch": c["patch"],
            }
        )

    scored.sort(key=lambda d: d["delta_pp"], reverse=True)
    positive_levers = [s for s in scored if s["delta_pp"] > 0.05]
    chosen = positive_levers[:top_k] if len(positive_levers) >= top_k else scored[:top_k]

    return {
        "base_probability": round(float(base_prob), 5),
        "levers": chosen,
        "all_candidates": scored,
        "age_curve": age_curve,
        "best_age": best_age,
        "best_age_probability": round(best_age_prob, 5),
        "has_sporting_relatives_locked": cur_has_rel,
        "immutable_features": sorted(IMMUTABLE_FEATURES),
    }
