"""
Position Sizing Agent — deterministic, no LLM.

Converts an actionable verdict + price levels into a share count using
fixed-fractional risk sizing with hard allocation caps. All parameters
come from the settings table (editable in the UI Settings tab):

  risk_pct_per_trade     — % of total portfolio value risked if stopped out
  max_position_pct       — max % of portfolio value in a single position
  cash_floor_pct         — % of portfolio value always kept as cash
  max_cash_per_trade_pct — max % of available cash spent on one trade

The tightest of the three buy constraints wins:
  1. shares_by_risk  = risk_budget / (entry - stop)
  2. shares_by_alloc = (max_position_$ - existing_position_$) / entry
  3. shares_by_cash  = spendable_cash / entry

For TRIM: sell enough to bring the position back under max_position_pct
(minimum half the excess-driven amount, at least 1 share-equivalent).
For EXIT: sell everything.
"""

from core.state import FinancialState

_DEFAULTS = {
    "risk_pct_per_trade":     1.5,
    "max_position_pct":       20.0,
    "cash_floor_pct":         20.0,
    "max_cash_per_trade_pct": 50.0,
}


def _no_trade(note: str) -> dict:
    return {
        "suggested_shares":     0.0,
        "position_cost":        0.0,
        "pct_of_portfolio":     0.0,
        "cash_remaining_after": 0.0,
        "sizing_note":          note,
    }


def position_sizing_node(state: FinancialState) -> dict:
    rec      = state.get("recommendation", "HOLD")
    ticker   = state["ticker"]
    settings = {**_DEFAULTS, **(state.get("sizing_settings") or {})}

    cash            = state.get("cash_balance",    0.0)
    portfolio_value = state.get("portfolio_value", 0.0) or cash
    technicals      = state.get("technical_indicators", {}) or {}
    current         = technicals.get("current_price", 0.0)

    print(f"--- [Sizing] {ticker} | Rec: {rec} | Cash: ${cash:,.2f} | Portfolio: ${portfolio_value:,.2f} ---")

    # ── SELL side: TRIM / EXIT an owned position ─────────────────────────────
    if rec in ("EXIT", "TRIM"):
        shares_held = state.get("shares_held", 0.0)
        if shares_held <= 0 or current <= 0:
            return _no_trade("No position data available to size the exit.")

        if rec == "EXIT":
            sell_shares = shares_held
        else:
            # TRIM: bring position back under the allocation cap; if it's
            # already under, sell half as a de-risking default.
            position_value = shares_held * current
            max_position   = portfolio_value * settings["max_position_pct"] / 100
            excess_value   = position_value - max_position
            sell_shares    = (
                round(excess_value / current, 4) if excess_value > 0
                else round(shares_held / 2, 4)
            )
            sell_shares = min(sell_shares, shares_held)

        proceeds = round(sell_shares * current, 2)
        action   = "Sell ALL" if rec == "EXIT" else "Trim"
        note = (
            f"{action} {sell_shares:g} of {shares_held:g} shares at market "
            f"(~${current:.2f}) for ~${proceeds:,.2f} proceeds."
        )
        print(f"--- [Sizing] {note} ---")
        return {
            "suggested_shares":     sell_shares,
            "position_cost":        proceeds,
            "pct_of_portfolio":     round(proceeds / portfolio_value * 100, 1) if portfolio_value else 0.0,
            "cash_remaining_after": round(cash + proceeds, 2),
            "sizing_note":          note,
        }

    # ── Non-actionable verdicts ──────────────────────────────────────────────
    if rec not in ("BUY", "ADD"):
        return _no_trade(f"{rec} — no trade to size.")

    # ── BUY / ADD sizing ─────────────────────────────────────────────────────
    entry_low  = state.get("entry_low",  0.0)
    entry_high = state.get("entry_high", 0.0)
    stop       = state.get("stop_loss",  0.0)
    entry      = (entry_low + entry_high) / 2 if entry_low and entry_high else current

    if entry <= 0:
        return _no_trade("No valid entry price available.")
    if stop <= 0 or stop >= entry:
        return _no_trade("No valid stop loss — cannot size the position by risk.")

    risk_per_share = entry - stop

    # Constraint 1 — risk budget
    risk_budget    = portfolio_value * settings["risk_pct_per_trade"] / 100
    shares_by_risk = risk_budget / risk_per_share

    # Constraint 2 — allocation cap (accounts for shares already held on ADD)
    existing_value  = state.get("shares_held", 0.0) * current
    max_position    = portfolio_value * settings["max_position_pct"] / 100
    alloc_headroom  = max_position - existing_value
    shares_by_alloc = max(alloc_headroom, 0.0) / entry

    # Constraint 3 — spendable cash (cash floor + per-trade cash cap)
    cash_floor      = portfolio_value * settings["cash_floor_pct"] / 100
    per_trade_cap   = cash * settings["max_cash_per_trade_pct"] / 100
    spendable       = min(max(cash - cash_floor, 0.0), per_trade_cap)
    shares_by_cash  = spendable / entry

    shares = min(shares_by_risk, shares_by_alloc, shares_by_cash)
    # Whole shares only — fractional trading is broker-dependent
    shares = float(int(shares))

    if shares < 1:
        binding = min(
            ("risk budget",    shares_by_risk),
            ("allocation cap", shares_by_alloc),
            ("available cash", shares_by_cash),
            key=lambda t: t[1],
        )[0]
        return _no_trade(
            f"Position too small to open — {binding} allows less than 1 share "
            f"at ~${entry:.2f}. Deposit funds or adjust settings."
        )

    cost         = round(shares * entry, 2)
    dollars_risk = round(shares * risk_per_share, 2)
    pct_of_port  = round((cost + existing_value) / portfolio_value * 100, 1) if portfolio_value else 0.0
    remaining    = round(cash - cost, 2)

    constraints = {
        "risk budget":    shares_by_risk,
        "allocation cap": shares_by_alloc,
        "available cash": shares_by_cash,
    }
    binding = min(constraints, key=constraints.get)

    note = (
        f"Buy {shares:g} shares (~${cost:,.2f}, {pct_of_port:.1f}% of portfolio). "
        f"Risking ${dollars_risk:,.2f} ({settings['risk_pct_per_trade']:g}% rule) if stopped out at ${stop:.2f}. "
        f"Binding constraint: {binding}. Cash after: ${remaining:,.2f}."
    )
    print(f"--- [Sizing] {note} ---")

    return {
        "suggested_shares":     shares,
        "position_cost":        cost,
        "pct_of_portfolio":     pct_of_port,
        "cash_remaining_after": remaining,
        "sizing_note":          note,
    }
