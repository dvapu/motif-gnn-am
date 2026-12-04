"""Multi-signal risk fusion and decision-support friction tiers."""

from enum import Enum

from motif_gnn_aml.config import (
    HARD_FREEZE_HOURS,
    RISK_THRESHOLD_FREEZE,
    RISK_THRESHOLD_PASS,
    SOFT_DELAY_MINUTES,
    WEIGHT_BEHAVIOR,
    WEIGHT_COMMUNITY,
    WEIGHT_GNN,
    WEIGHT_MOTIF,
)


class Decision(str, Enum):
    PASS = "PASS"
    SOFT_DELAY = "SOFT_DELAY"
    HARD_FREEZE = "HARD_FREEZE"


def calculate_risk_scores(
    motif_scores: dict[str, dict],
    community_results: dict[str, dict],
    behavior_results: dict[str, dict],
    gnn_scores: dict[str, float],
    weights: dict[str, float] | None = None,
) -> dict[str, dict]:
    """Combine Motif, Community, Behavioral, and GNN signals into [0.0, 1.0] risk."""
    if weights is None:
        w_m, w_c, w_b, w_g = WEIGHT_MOTIF, WEIGHT_COMMUNITY, WEIGHT_BEHAVIOR, WEIGHT_GNN
    else:
        w_m = weights.get("motif", WEIGHT_MOTIF)
        w_c = weights.get("community", WEIGHT_COMMUNITY)
        w_b = weights.get("behavior", WEIGHT_BEHAVIOR)
        w_g = weights.get("gnn", WEIGHT_GNN)

    total_weight = w_m + w_c + w_b + w_g
    assert abs(total_weight - 1.0) < 1e-4, f"Weights must sum to 1.0, got {total_weight}"

    all_ids = (
        set(motif_scores.keys())
        | set(community_results.keys())
        | set(behavior_results.keys())
        | set(gnn_scores.keys())
    )

    results = {}
    for acc_id in all_ids:
        s_motif = float(motif_scores.get(acc_id, {}).get("motif_score", 0.0))
        s_comm = float(community_results.get(acc_id, {}).get("community_score", 0.0))
        s_beh = float(behavior_results.get(acc_id, {}).get("behavior_score", 0.0))
        s_gnn = float(gnn_scores.get(acc_id, 0.0))

        raw_score = w_m * s_motif + w_c * s_comm + w_b * s_beh + w_g * s_gnn
        clamped = min(1.0, max(0.0, raw_score))
        results[acc_id] = {
            "risk_score": round(clamped, 4),
            "motif_score": round(s_motif, 4),
            "community_score": round(s_comm, 4),
            "behavior_score": round(s_beh, 4),
            "gnn_score": round(s_gnn, 4),
        }

    return results


def decide_action(risk_score: float) -> tuple[Decision, int, str]:
    """Map continuous risk score to verification friction tier."""
    if risk_score < RISK_THRESHOLD_PASS:
        return (Decision.PASS, 0, "Risk score within normal operating threshold.")
    if risk_score < RISK_THRESHOLD_FREEZE:
        return (
            Decision.SOFT_DELAY,
            SOFT_DELAY_MINUTES,
            "Temporary step-up verification delay due to elevated structural/behavioral risk.",
        )
    return (
        Decision.HARD_FREEZE,
        HARD_FREEZE_HOURS * 60,
        "Extended hold for compliance analyst review due to high multi-signal risk.",
    )


def apply_friction_delay(risk_scores: dict[str, dict]) -> dict[str, dict]:
    """Attach friction policy decisions to per-account risk scores."""
    decisions = {}
    for acc_id, data in risk_scores.items():
        decision, hold_mins, rationale = decide_action(data["risk_score"])
        decisions[acc_id] = {
            **data,
            "decision": decision.value,
            "hold_minutes": hold_mins,
            "action_rationale": rationale,
        }
    return decisions
