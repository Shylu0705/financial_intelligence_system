import os
import sys

# Ensure the project root is on sys.path when Streamlit runs this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# Base URL of the running FastAPI server — override via environment variable
# so this works in local dev (localhost) and deployed environments equally.
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Financial Intelligence System", layout="wide")
st.title("🚀 Multi-Agent Financial Intelligence")


def call_analyze_api(ticker: str, owns_stock: bool = False, buy_price: float = 0.0, shares_held: float = 0.0) -> dict:
    """
    Calls the FastAPI /analyze endpoint and returns the result dict.

    TODO: Implement this function (5-8 lines).

    Things to consider:
    - Use requests.post() to POST to f"{API_BASE_URL}/analyze" with JSON body {"ticker": ticker}
    - Set a timeout — the pipeline can take 10-20 seconds; what's a sensible ceiling?
    - Raise an informative exception on non-200 status codes (use response.raise_for_status()
      or check response.status_code manually for a friendlier message)
    - Return response.json() on success

    Trade-off: raise_for_status() gives a generic HTTPError; checking status_code manually
    lets you show the user the API's own error detail message from response.json()["detail"].
    """
    response = requests.post(
        f"{API_BASE_URL}/analyze",
        json={"ticker": ticker, "owns_stock": owns_stock, "buy_price": buy_price, "shares_held": shares_held},
        timeout=180,
    )

    if response.status_code != 200:
        detail = response.json().get("detail", "Unknown error from API.")
        raise RuntimeError(f"[{response.status_code}] {detail}")

    return response.json()


def api_get(path: str) -> dict:
    resp = requests.get(f"{API_BASE_URL}{path}", timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(resp.json().get("detail", f"GET {path} failed."))
    return resp.json()


def api_send(method: str, path: str, body: dict | None = None) -> dict:
    resp = requests.request(method, f"{API_BASE_URL}{path}", json=body, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(resp.json().get("detail", f"{method} {path} failed."))
    return resp.json()


# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Stock Analysis", "Compare Stocks", "Portfolio", "Backtest", "Settings"]
)

# ── Tab 1: Single ticker analysis ───────────────────────────────────────────
with tab1:
    st.header("Analyze a Ticker")
    ticker = st.text_input("Enter Ticker (e.g., NVDA, AAPL):", key="single").upper()

    st.caption("If this ticker is in your Portfolio tab, position context is loaded automatically.")
    owns_stock = st.toggle("I own this stock (manual override)")
    buy_price   = 0.0
    shares_held = 0.0
    if owns_stock:
        pi1, pi2 = st.columns(2)
        buy_price   = pi1.number_input("My buy price ($ per share)", min_value=0.01, format="%.2f")
        shares_held = pi2.number_input("Shares I hold", min_value=0.01, format="%.4f")

    if st.button("Run Intelligence Pipeline"):
        with st.spinner(f"Agents are analysing {ticker}..."):
            try:
                result = call_analyze_api(ticker, owns_stock, buy_price, shares_held)

                # Screening rejection — short-circuit display
                if result.get("recommendation") == "REJECT":
                    st.error(
                        f"⛔ **REJECTED by pre-analysis screening** — no LLM analysis run.\n\n"
                        f"{result.get('screen_reason', '')}"
                    )

                if result.get("owns_stock"):
                    curr   = result["technical_indicators"]["current_price"]
                    bp     = result.get("buy_price", 0)
                    sh     = result.get("shares_held", 0)
                    source = result.get("portfolio_source", "manual")
                    pnl_pct = result.get("pnl_pct", 0)
                    pnl_val = result.get("pnl_dollars", 0)
                    color   = "green" if pnl_pct >= 0 else "red"
                    label   = "Portfolio position (from Portfolio tab)" if source == "db" else "Portfolio position (manual)"
                    held    = result.get("holding_days", 0)
                    st.info(
                        f"**{label}:** {sh} shares @ ${bp:.2f}  ·  "
                        f"Current: ${curr:.2f}  ·  "
                        f"P&L: :{color}[{pnl_pct:+.1f}% (${pnl_val:+,.0f})]  ·  "
                        f"Held {held} days"
                    )
                    if result.get("stop_breached"):
                        st.warning(
                            f"⚠️ Price is BELOW the trailing stop "
                            f"(${result.get('trailing_stop', 0):.2f}) — position under pressure."
                        )

                col1, col2, col3, col4, col5, col6 = st.columns(6)
                col1.metric("Price",            f"${result['technical_indicators']['current_price']:.2f}")
                col2.metric("Recommendation",   result["recommendation"])
                col3.metric("Risk Level",       result["risk_level"])
                col4.metric("Sentiment",        f"{result['sentiment_label']} ({result['sentiment_score']:+.2f})")
                col5.metric("Chart Bias",       result.get("chart_bias", "N/A"))
                col6.metric("Sector RS",        f"{result.get('sector_label', 'N/A')} ({result.get('relative_strength', 0):+.1f}%)")

                # Macro context
                st.subheader("Macro & Market Context")
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Fed Funds Rate",  f"{result.get('fed_funds_rate', 'N/A')}%")
                mc2.metric("CPI",             f"{result.get('cpi', 'N/A')}")
                mc3.metric("10Y Treasury",    f"{result.get('treasury_10y', 'N/A')}%")

                bm1, bm2 = st.columns(2)
                bm1.metric("vs S&P 500",      f"{result.get('vs_spy_label', 'N/A')} ({result.get('vs_spy', 0):+.1f}%)")
                bm2.metric("vs NASDAQ 100",   f"{result.get('vs_qqq_label', 'N/A')} ({result.get('vs_qqq', 0):+.1f}%)")

                st.caption(result.get("rate_environment", ""))
                st.caption(result.get("inflation_environment", ""))

                st.subheader("News Sentiment")
                st.write(result["sentiment_summary"])

                st.subheader("Chart Pattern Analysis")
                ta = result.get("technical_indicators", {})
                adx_val    = ta.get("adx_14", "N/A")
                adx_regime = ta.get("adx_regime", "N/A")
                plus_di    = ta.get("plus_di", "N/A")
                minus_di   = ta.get("minus_di", "N/A")
                cc1, cc2, cc3 = st.columns(3)
                cc1.metric("Chart Confidence", result.get("chart_confidence", "N/A"))
                cc2.metric("ADX-14", f"{adx_val} ({adx_regime})")
                cc3.metric("+DI / -DI", f"{plus_di} / {minus_di}")

                if result.get("chart_patterns_detected"):
                    st.markdown("**Patterns detected:** " + " · ".join(result["chart_patterns_detected"]))
                st.write(result.get("chart_analysis", ""))

                fib = result.get("fib_levels", {})
                if fib:
                    with st.expander("📐 Fibonacci Retracement Levels (1-Year)", expanded=False):
                        fib_cols = st.columns(len(fib))
                        for col, (label, price) in zip(fib_cols, fib.items()):
                            col.metric(label, f"${price:.2f}")

                # Earnings warning banner
                warning = result.get("earnings_warning", "")
                if "⚠️" in warning:
                    st.warning(warning)
                elif warning:
                    st.info(warning)

                # Quarterly earnings table
                if result.get("earnings_history"):
                    st.subheader("Quarterly Financials")
                    st.dataframe(
                        pd.DataFrame(result["earnings_history"]).rename(columns={
                            "quarter":          "Quarter",
                            "sales":            "Sales",
                            "net_profit":       "Net Profit",
                            "dividend":         "Dividend",
                            "equity":           "Equity",
                            "reserves_surplus": "Reserves & Surplus",
                            "networth":         "Networth",
                            "debt":             "Debt",
                            "share_price":      "Share Price",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )

                # Decision tree path
                if result.get("tree_path"):
                    with st.expander("🌳 Decision Tree Path", expanded=False):
                        for step in result["tree_path"]:
                            st.markdown(f"- {step}")

                # Price recommendation
                st.subheader("Price Levels")
                entry_low  = result.get("entry_low",   0.0)
                entry_high = result.get("entry_high",  0.0)
                stop       = result.get("stop_loss",   0.0)
                t1         = result.get("target_1",    0.0)
                t2         = result.get("target_2",    0.0)
                rr         = result.get("risk_reward", 0.0)
                note       = result.get("price_rec_note", "")

                if entry_low or stop or t1:
                    pr1, pr2, pr3, pr4, pr5 = st.columns(5)
                    pr1.metric("Entry Zone",   f"${entry_low:.2f} – ${entry_high:.2f}" if entry_low else "—")
                    pr2.metric("Stop Loss",    f"${stop:.2f}" if stop else "—")
                    pr3.metric("Target 1",     f"${t1:.2f}"  if t1   else "—")
                    pr4.metric("Target 2",     f"${t2:.2f}"  if t2   else "—")
                    pr5.metric("Risk / Reward",f"{rr:.1f}:1" if rr   else "—")
                if note:
                    st.caption(note)

                # Position sizing
                sizing_note = result.get("sizing_note", "")
                if result.get("suggested_shares", 0) > 0:
                    st.subheader("Position Sizing")
                    sz1, sz2, sz3, sz4 = st.columns(4)
                    sz1.metric("Suggested Shares", f"{result['suggested_shares']:g}")
                    sz2.metric("Trade Value",      f"${result.get('position_cost', 0):,.2f}")
                    sz3.metric("% of Portfolio",   f"{result.get('pct_of_portfolio', 0):.1f}%")
                    sz4.metric("Cash After",       f"${result.get('cash_remaining_after', 0):,.2f}")
                    st.caption(sizing_note)
                elif sizing_note:
                    st.caption(f"Sizing: {sizing_note}")

                st.subheader("AI Reasoning")
                st.write(result["final_report"])
            except Exception as e:
                st.error(f"Analysis failed: {e}")

# ── Tab 2: Side-by-side comparison ──────────────────────────────────────────
with tab2:
    st.header("Comparison Dashboard")
    col_a, col_b = st.columns(2)
    with col_a:
        t1 = st.text_input("Ticker 1", value="MSFT").upper()
    with col_b:
        t2 = st.text_input("Ticker 2", value="GOOGL").upper()

    if st.button("Compare"):
        with st.spinner("Running both pipelines..."):
            try:
                res1 = call_analyze_api(t1)
                res2 = call_analyze_api(t2)

                comparison_df = pd.DataFrame({
                    "Metric": ["Recommendation", "RSI", "Trend", "Sharpe Ratio", "Max Drawdown"],
                    t1: [
                        res1["recommendation"],
                        res1["technical_indicators"]["rsi_14"],
                        res1["technical_indicators"]["trend"],
                        res1["risk_metrics"]["sharpe_ratio"],
                        res1["risk_metrics"]["max_drawdown"],
                    ],
                    t2: [
                        res2["recommendation"],
                        res2["technical_indicators"]["rsi_14"],
                        res2["technical_indicators"]["trend"],
                        res2["risk_metrics"]["sharpe_ratio"],
                        res2["risk_metrics"]["max_drawdown"],
                    ],
                })
                st.table(comparison_df)
            except Exception as e:
                st.error(f"Comparison failed: {e}")

# ── Tab 3: Portfolio manager ─────────────────────────────────────────────────
with tab3:
    st.header("Portfolio Manager")

    # ── Cash account panel ───────────────────────────────────────────────────
    try:
        acct = api_get("/account")
        ac1, ac2 = st.columns(2)
        ac1.metric("💵 Cash Balance",     f"${acct['cash_balance']:,.2f}")
        ac2.metric("📊 Portfolio Value",  f"${acct['portfolio_value']:,.2f}")
    except Exception as e:
        st.error(f"Could not load account: {e}")
        acct = {"cash_balance": 0.0}

    with st.expander("💰 Deposit / Withdraw Cash", expanded=False):
        cash_amount = st.number_input("Amount ($)", min_value=0.01, step=100.0, key="cash_amt")
        cw1, cw2 = st.columns(2)
        if cw1.button("Deposit"):
            try:
                r = api_send("POST", "/account/deposit", {"amount": cash_amount})
                st.success(r["message"])
                st.rerun()
            except Exception as e:
                st.error(str(e))
        if cw2.button("Withdraw"):
            try:
                r = api_send("POST", "/account/withdraw", {"amount": cash_amount})
                st.success(r["message"])
                st.rerun()
            except Exception as e:
                st.error(str(e))

    # ── Add holding ──────────────────────────────────────────────────────────
    with st.expander("➕ Add Shares (deducts from cash)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            new_ticker = st.text_input("Ticker Symbol").upper().strip()
        with col2:
            new_shares = st.number_input("Number of Shares", min_value=0.0, step=0.1)

        col3, col4 = st.columns(2)
        with col3:
            use_manual_price = st.checkbox("I know my buy price")
            manual_price = (
                st.number_input("Buy price ($ per share)", min_value=0.01, format="%.2f")
                if use_manual_price else None
            )
        with col4:
            use_buy_date = st.checkbox("I bought it on a specific date")
            manual_date = (
                str(st.date_input("Buy date", max_value=pd.Timestamp.today()))
                if use_buy_date else None
            )
        st.caption(
            "Leave both unchecked to buy at today's price. Date only → uses the "
            "closing price on that date."
        )

        if st.button("Add to Portfolio"):
            if not new_ticker or new_shares <= 0:
                st.error("Both ticker and number of shares are required.")
            else:
                try:
                    body = {"ticker": new_ticker, "shares": new_shares}
                    if manual_price:
                        body["buy_price"] = manual_price
                    if manual_date:
                        body["buy_date"] = manual_date
                    r = api_send("POST", "/portfolio", body)
                    st.success(f"{r['message']} @ ${r['buy_price']:.2f} — cash: ${r['cash_balance']:,.2f}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error adding stock: {e}")

    # ── Holdings table ───────────────────────────────────────────────────────
    st.subheader("Your Holdings")
    try:
        holdings = api_get("/portfolio")
    except Exception as e:
        holdings = []
        st.error(f"Could not load holdings: {e}")

    if not holdings:
        st.info("Your portfolio is currently empty.")
    else:
        header_cols = st.columns([1, 1, 1, 1, 1, 1, 1])
        for col, label in zip(header_cols, ["Ticker", "Shares", "Buy Date", "Buy Price", "Current", "P&L", "Sell"]):
            col.markdown(f"**{label}**")

        for h in holdings:
            try:
                curr_price = float(yf.Ticker(h["ticker"]).history(period="1d")["Close"].iloc[-1])
            except Exception:
                curr_price = 0.0

            pnl_pct = ((curr_price - h["buy_price"]) / h["buy_price"] * 100) if h["buy_price"] and curr_price else 0.0
            pnl_col = "green" if pnl_pct >= 0 else "red"

            cols = st.columns([1, 1, 1, 1, 1, 1, 1])
            cols[0].write(h["ticker"])
            cols[1].write(h["shares"])
            cols[2].write(h.get("buy_date") or h["date_added"])
            cols[3].write(f"${h['buy_price']:.2f}")
            cols[4].write(f"${curr_price:.2f}")
            cols[5].markdown(f":{pnl_col}[{pnl_pct:+.1f}%]")

            if cols[6].button("💸", key=f"del_{h['ticker']}", help="Sell at market — proceeds go to cash"):
                try:
                    r = api_send("DELETE", f"/portfolio/{h['ticker']}")
                    st.success(r["message"])
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

# ── Tab 4: Backtest ──────────────────────────────────────────────────────────
with tab4:
    st.header("Signal Backtest")
    st.caption(
        "Replays RSI/MACD/MA/ATR signals historically — no LLM calls. "
        "Signals checked weekly; stop loss enforced daily."
    )

    bt1, bt2, bt3 = st.columns(3)
    bt_ticker = bt1.text_input("Ticker", value="NVDA", key="bt_ticker").upper().strip()
    bt_start  = bt2.date_input("Start date", value=pd.to_datetime("2022-01-01"), key="bt_start")
    bt_end    = bt3.date_input("End date",   value=pd.to_datetime("2025-01-01"), key="bt_end")

    with st.expander("Advanced settings", expanded=False):
        adv1, adv2 = st.columns(2)
        max_hold  = adv1.number_input("Max holding period (days, 100000 = no cap)", min_value=10, max_value=100000, value=100000, step=10)
        atr_mult  = adv2.number_input("Stop loss ATR multiplier",  min_value=0.5, max_value=5.0, value=1.5, step=0.5)

    if st.button("Run Backtest"):
        with st.spinner(f"Backtesting {bt_ticker}..."):
            try:
                bt_resp = requests.post(
                    f"{API_BASE_URL}/backtest",
                    json={
                        "ticker":        bt_ticker,
                        "start_date":    str(bt_start),
                        "end_date":      str(bt_end),
                        "max_hold_days": int(max_hold),
                        "atr_mult":      float(atr_mult),
                    },
                    timeout=120,
                )
                if bt_resp.status_code != 200:
                    st.error(bt_resp.json().get("detail", "Backtest failed."))
                else:
                    bt = bt_resp.json()
                    m  = bt["metrics"]

                    # ── Metrics tiles ────────────────────────────────────────
                    st.subheader("Performance Summary")
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Strategy Return",  f"{m.get('total_return_pct', 0):+.1f}%")
                    m2.metric("Buy & Hold",        f"{m.get('buy_hold_return_pct', 0):+.1f}%")
                    m3.metric("Win Rate",          f"{m.get('win_rate_pct', 0):.1f}%")
                    m4.metric("Sharpe Ratio",      f"{m.get('sharpe_ratio', 0):.2f}")
                    m5.metric("Max Drawdown",      f"{m.get('max_drawdown_pct', 0):.1f}%")

                    m6, m7, m8, m9, m10 = st.columns(5)
                    m6.metric("Trades",            m.get("num_trades", 0))
                    m7.metric("Avg Hold (days)",   m.get("avg_hold_days", 0))
                    m8.metric("Avg Win",           f"{m.get('avg_win_pct', 0):+.1f}%")
                    m9.metric("Avg Loss",          f"{m.get('avg_loss_pct', 0):+.1f}%")
                    m10.metric("Profit Factor",    m.get("profit_factor", 0))

                    # ── Equity curve ─────────────────────────────────────────
                    st.subheader("Equity Curve")
                    eq_df = pd.DataFrame({
                        "Strategy":    bt["equity_curve"],
                        "Buy & Hold":  bt["bh_curve"],
                    })
                    eq_df.index = pd.to_datetime(eq_df.index)
                    eq_df = eq_df.sort_index()
                    st.line_chart(eq_df, height=350)

                    # ── Trade log ────────────────────────────────────────────
                    if bt.get("trades"):
                        st.subheader(f"Trade Log ({len(bt['trades'])} trades)")
                        trades_df = pd.DataFrame(bt["trades"]).rename(columns={
                            "entry_date":   "Entry Date",
                            "exit_date":    "Exit Date",
                            "entry_price":  "Entry $",
                            "exit_price":   "Exit $",
                            "exit_reason":  "Exit Reason",
                            "return_pct":   "Return %",
                            "holding_days": "Days Held",
                        })
                        # Colour-code returns
                        st.dataframe(
                            trades_df.style.applymap(
                                lambda v: "color: green" if isinstance(v, float) and v > 0
                                     else ("color: red" if isinstance(v, float) and v < 0 else ""),
                                subset=["Return %"],
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No trades were generated in this period.")

            except Exception as e:
                st.error(f"Backtest error: {e}")

# ── Tab 5: Settings ──────────────────────────────────────────────────────────
with tab5:
    st.header("Position Sizing Settings")
    st.caption(
        "These parameters control how the sizing agent converts a BUY/ADD verdict "
        "into a share count. The tightest constraint always wins."
    )

    try:
        current = api_get("/settings")
    except Exception as e:
        current = {}
        st.error(f"Could not load settings: {e}")

    if current:
        s1, s2 = st.columns(2)
        with s1:
            risk_pct = st.number_input(
                "Risk per trade (% of portfolio)",
                min_value=0.1, max_value=10.0, step=0.1,
                value=float(current.get("risk_pct_per_trade", 1.5)),
                help="Max % of total portfolio value lost if the stop is hit. The classic rule is 1-2%.",
            )
            max_pos = st.number_input(
                "Max position size (% of portfolio)",
                min_value=1.0, max_value=100.0, step=1.0,
                value=float(current.get("max_position_pct", 20.0)),
                help="No single stock may exceed this share of total portfolio value.",
            )
        with s2:
            cash_floor = st.number_input(
                "Cash floor (% of portfolio)",
                min_value=0.0, max_value=90.0, step=1.0,
                value=float(current.get("cash_floor_pct", 20.0)),
                help="Sizing never spends below this reserve — keeps powder dry for other trades.",
            )
            cash_cap = st.number_input(
                "Max cash per trade (%)",
                min_value=1.0, max_value=100.0, step=1.0,
                value=float(current.get("max_cash_per_trade_pct", 50.0)),
                help="A single trade may use at most this % of available cash.",
            )

        if st.button("Save Settings"):
            try:
                api_send("PUT", "/settings", {
                    "risk_pct_per_trade":     risk_pct,
                    "max_position_pct":       max_pos,
                    "cash_floor_pct":         cash_floor,
                    "max_cash_per_trade_pct": cash_cap,
                })
                st.success("Settings saved — they apply to the next analysis run.")
            except Exception as e:
                st.error(str(e))
