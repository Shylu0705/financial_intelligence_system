"""
Position Review — deterministic context builder for stocks the user OWNS.

Computes the numbers the synthesis agent needs to reason about an existing
position, instead of a hand-built prompt string:
  - Unrealised P&L (% and dollars)
  - Holding period in calendar days
  - Trailing stop (1.5×ATR below the high since purchase) and whether the
    current price has already breached it
"""

from datetime import datetime

import pandas as pd

from core.state import FinancialState

_TRAIL_ATR_MULT = 1.5


def position_review_node(state: FinancialState) -> dict:
    ticker      = state["ticker"]
    buy_price   = state.get("buy_price",   0.0)
    shares_held = state.get("shares_held", 0.0)
    buy_date    = state.get("buy_date",    "")

    technicals = state.get("technical_indicators", {}) or {}
    current    = technicals.get("current_price", 0.0)
    atr        = technicals.get("atr_14",        0.0)

    print(f"--- [Position Review] {ticker}: {shares_held} shares @ ${buy_price:.2f} ---")

    pnl_pct     = ((current - buy_price) / buy_price * 100) if buy_price else 0.0
    pnl_dollars = round((current - buy_price) * shares_held, 2)

    holding_days = 0
    if buy_date:
        try:
            holding_days = (datetime.now() - datetime.strptime(buy_date, "%Y-%m-%d")).days
        except ValueError:
            pass

    # Trailing stop: 1.5×ATR below the highest close since purchase.
    # Falls back to high-since-buy = current price if history is unavailable.
    high_since_buy = current
    df = state.get("historical_data")
    if df is not None and buy_date:
        try:
            since = df[df.index >= pd.Timestamp(buy_date)]
            if not since.empty:
                high_since_buy = float(since["Close"].max())
        except Exception:
            pass

    trailing_stop = round(high_since_buy - _TRAIL_ATR_MULT * atr, 2)
    stop_breached = bool(current < trailing_stop)

    print(
        f"--- [Position Review] P&L: {pnl_pct:+.1f}% (${pnl_dollars:+,.2f}) | "
        f"Held {holding_days}d | Trail stop ${trailing_stop:.2f} "
        f"{'⚠ BREACHED' if stop_breached else '(intact)'} ---"
    )

    return {
        "pnl_pct":       round(pnl_pct, 2),
        "pnl_dollars":   pnl_dollars,
        "holding_days":  holding_days,
        "trailing_stop": trailing_stop,
        "stop_breached": stop_breached,
        "screen_passed": True,   # owned branch never screens out
        "screen_reason": "",
    }
