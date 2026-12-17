"""
Screening Gate — deterministic trust check for stocks the user does NOT own.

Runs after the numeric core (analysis/risk/sector/macro) but BEFORE any
LLM agent. A stock that fails screening exits the pipeline with a REJECT
verdict without burning Gemini quota (3 calls saved per rejected ticker).

Reuses the same hard-gate engine as synthesis, plus screening-only checks
that only make sense for a prospective NEW position:
  - Extreme volatility  (annualised vol ≥ 100% → untradeable noise)
  - Deep freefall       (current drawdown ≤ -50%)
  - Negative networth   (liabilities exceed assets)
"""

from config.gate_engine import evaluate_gates
from core.state import FinancialState

# Screening-only thresholds — stricter defaults than the optional synthesis
# gates because we're considering opening a brand-new position.
_MAX_VOLATILITY_PCT = 100.0   # annualised
_MAX_DRAWDOWN       = -0.50   # decimal


def screening_node(state: FinancialState) -> dict:
    """Deterministic screen. Sets screen_passed=False to short-circuit."""
    ticker = state["ticker"]
    print(f"--- [Screening] Trust check for {ticker} (not owned)... ---")

    # 1. Shared hard gates (pipeline failure, revenue decline, networth, ...)
    gate_result = evaluate_gates(state)
    if gate_result and gate_result.triggered:
        return _reject(f"Hard gate '{gate_result.gate_name}': {gate_result.reason}")

    risk = state.get("risk_metrics", {}) or {}

    # 2. Untradeable volatility
    vol_pct = (risk.get("volatility") or 0) * 100
    if vol_pct >= _MAX_VOLATILITY_PCT:
        return _reject(
            f"Annualised volatility {vol_pct:.0f}% ≥ {_MAX_VOLATILITY_PCT:.0f}% — "
            "too erratic to open a new position."
        )

    # 3. Deep freefall
    drawdown = risk.get("current_drawdown") or 0
    if drawdown <= _MAX_DRAWDOWN:
        return _reject(
            f"Stock is {drawdown:.0%} below its high — falling-knife territory "
            "for a new position."
        )

    print(f"--- [Screening] ✅ {ticker} passed — proceeding to LLM analysis. ---")
    return {"screen_passed": True, "screen_reason": ""}


def _reject(reason: str) -> dict:
    print(f"--- [Screening] ⛔ REJECT: {reason} ---")
    final_report = (
        "**Recommendation:** REJECT\n"
        "**Risk Level:** Extreme\n\n"
        f"**Reasoning:**\nFailed pre-analysis screening: {reason}\n\n"
        "**Key Drivers:**\n- Deterministic screen — no LLM analysis performed."
    )
    return {
        "screen_passed":  False,
        "screen_reason":  reason,
        "recommendation": "REJECT",
        "risk_level":     "Extreme",
        "reasoning":      f"Failed pre-analysis screening: {reason}",
        "key_drivers":    [reason],
        "tree_path":      ["Screening gate: REJECT"],
        "final_report":   final_report,
    }
