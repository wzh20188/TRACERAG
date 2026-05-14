from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RoutingDecision:
    action: str
    reason: str


def infer_failure_mode(features: dict[str, float]) -> str:
    if features.get("contradiction_ratio", 0.0) >= 0.4:
        return "contradictory"
    if features.get("facet_coverage", 1.0) <= 0.2:
        return "insufficient"
    if features.get("tier3_quality_score", 1.0) <= 0.2:
        return "provenance-weak"
    return "none"


def route_query(
    risk_score: float,
    failure_mode: str,
    tau1: float = 0.25,
    tau2: float = 0.5,
    tau3: float = 0.75,
) -> RoutingDecision:
    if risk_score < tau1:
        return RoutingDecision(action="generate", reason="low_risk")
    if risk_score < tau2:
        if failure_mode in {"insufficient", "stale"}:
            return RoutingDecision(action="re_retrieve", reason=failure_mode)
        return RoutingDecision(action="generate_with_warning", reason=failure_mode)
    if risk_score < tau3:
        return RoutingDecision(action="expand_and_verify", reason=failure_mode)
    return RoutingDecision(action="abstain", reason=failure_mode or "critical_risk")
