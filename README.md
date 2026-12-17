# FinLens: Multi-Agent Financial Intelligence System

## Problem Statement
Traditional retail trading platforms provide raw data but lack **automated synthesis**. Independent traders spend hours manually cross-referencing technical indicators, news sentiment, chart patterns, and macroeconomic context. This manual process is slow and prone to information overload. **FinLens** solves this by automating the analyst role — reducing a 30-minute research session into a structured, evidence-based report with actionable price levels **and an exact position size**.

## Solution Overview
FinLens is a layered AI system built around a **conditional LangGraph pipeline** (13 nodes, 3 routers). A **FastAPI backend** orchestrates the agentic logic and exposes a REST API; a **Streamlit frontend** provides user interaction by calling that API.

- **AI's Core Role:** Gemini Vision reads candlestick charts with Fibonacci overlays as the primary signal; Gemini synthesises all numerical and visual inputs into a structured recommendation via a 5-step decision tree.
- **The AI Advantage:** Unlike a rule-based screener, the hybrid gate + LLM architecture weighs contextual trade-offs, respects hard non-negotiable rules (earnings proximity, revenue decline), and outputs justified recommendations with position sizing — not raw scores.
- **Portfolio-aware by design:** the graph branches on whether you own the stock. Owned positions get ADD / HOLD / TRIM / EXIT verdicts against your real cost basis; new candidates get BUY / WATCH / AVOID. Recommending "SELL" on a stock you don't hold is structurally impossible.

---

## Architecture

```
financial_intelligence_system/
│
├── core/
│   ├── state.py          ← FinancialState TypedDict (shared contract across all agents)
│   ├── workflow.py       ← Conditional LangGraph DAG + run_financial_analysis()
│   ├── llm.py            ← Shared LLM factory with retry logic (429/503 auto-retry)
│   └── backtester.py     ← Deterministic signal backtest engine (no LLM)
│
├── agents/
│   ├── data_agent.py                 ← 5yr OHLCV history via yfinance
│   ├── analysis_agent.py             ← RSI-14, MACD, ADX-14, ATR-14, MAs, 52W range
│   ├── risk_agent.py                 ← Sharpe ratio, max drawdown, volatility
│   ├── sector_agent.py               ← Sector ETF relative strength (63-day)
│   ├── macro_agent.py                ← Fed rate, CPI YoY, 10Y Treasury via FRED; SPY/QQQ RS
│   ├── position_review_agent.py      ← [owned branch] P&L, holding days, trailing stop
│   ├── screening_agent.py            ← [not-owned branch] deterministic trust screen (pre-LLM)
│   ├── sentiment_agent.py            ← Finnhub headlines → Gemini sentiment score
│   ├── chart_vision_agent.py         ← mplfinance charts + Fibonacci → Gemini Vision
│   ├── earnings_agent.py             ← Quarterly financials + next earnings date
│   ├── synthesis_agent.py            ← Hard gates → Gemini 5-step tree (branch vocabulary)
│   ├── price_recommendation_agent.py ← Deterministic entry/stop/target levels
│   └── position_sizing_agent.py      ← Deterministic share count (risk + allocation caps)
│
├── config/
│   ├── gates.py          ← Hard gate switches and thresholds (enable/disable per gate)
│   └── gate_engine.py    ← Gate evaluation engine (pipeline failure, earnings, revenue, etc.)
│
├── api/
│   └── routes.py         ← FastAPI endpoints (/analyze, /backtest, /portfolio, /account, /settings)
│
├── db/
│   ├── database.py       ← SQLAlchemy engine + startup migrations + default seeding
│   ├── models.py         ← Holding, Account (cash), Setting ORM models (SQLite)
│   └── crud.py           ← Holdings CRUD with cash accounting, account + settings CRUD
│
├── ui/
│   └── app.py            ← Streamlit frontend — 5 tabs (talks only to the API)
│
├── main.py               ← Uvicorn entry point
└── test.py               ← CLI runner for quick terminal analysis
```

### Pipeline (Conditional DAG — 13 nodes, 3 routers)
```
data → analysis → risk → sector → macro
                                    │
                      ┌── ownership_router ──┐
                      │                      │
               position_review        screening_gate ──(fail)──▶ REJECT → END
               (owned branch)         (not-owned branch)
                      │                      │ (pass)
                      └────────┬─────────────┘
                               ▼
         sentiment → chart_vision → earnings → synthesis
                                                  │
                                 ┌── verdict_router ──┐
                                 │ (BUY/ADD/TRIM/     │ (WATCH/AVOID)
                                 │  EXIT/HOLD)        ▼
                                 ▼                   END
                      price_rec → position_sizing → END
```

Each agent reads from the shared `FinancialState` TypedDict and writes only its own output fields — no agent can modify another's output. Routers are plain functions on conditional edges, not nodes.

**Verdict vocabulary is branch-specific:**
| Branch | Verdicts |
|---|---|
| Owns the stock | `ADD` · `HOLD` · `TRIM` · `EXIT` |
| Does not own | `BUY` · `WATCH` · `AVOID` (+ `REJECT` from screening) |

The not-owned schema has no SELL equivalent — enforced by prompt *and* post-parse coercion, so the bug class "sell what you don't hold" cannot occur.

### Key Design Decisions
| Decision | Rationale |
|---|---|
| Layered folder structure | Enforces one-way dependency: UI → API → Core → Agents |
| Streamlit calls FastAPI (not Python directly) | Single execution path; UI gets the same error handling as any other client |
| `asyncio.to_thread()` in FastAPI | Pipeline is blocking I/O (yfinance + LLM); offloads to thread pool |
| Conditional edges over prompt framing | Ownership changes the *graph path*, not just prompt text — structurally safer |
| Screening gate before LLM agents | Junk tickers are rejected deterministically, saving 3 Gemini calls per run |
| Shared `core/llm.py` factory | One place to change the model; built-in 429/503 retry with Gemini's suggested delay |
| Hybrid gate + Gemini synthesis | Deterministic gates enforce non-negotiable rules; Gemini handles nuanced judgment |
| Fibonacci on 1-year chart only | Levels anchored to the same window Gemini sees — spatial alignment matters for vision models |
| ADX passed as text context | Non-directional trend strength is exact arithmetic; vision models shouldn't estimate it |
| `PydanticOutputParser` + verdict coercion | Typed schema on every LLM response; drifted verdicts are mapped, never surfaced |
| Price rec + sizing agents are deterministic | Entry/stop/target/share-count are pure arithmetic; no LLM needed post-synthesis |
| DB + account lookups in the API layer | Portfolio and cash context resolved before the pipeline starts; agents see plain values |
| Sizing against live portfolio snapshot | Cash + market value of ALL holdings — sequential analyses can't drain the account |

---

## Agent Details

### Numeric Core (always runs)
- **Analysis:** RSI-14, MACD (12/26/9), ADX-14 with Wilder smoothing (+DI/−DI, regime label), ATR-14, MA9/45/180 dollar values, 52-week range
- **Risk:** Annualised Sharpe, max drawdown, volatility
- **Sector RS:** 63-trading-day return vs sector ETF (XLK, XLV, XLF, ...)
- **Macro:** Fed Funds Rate, CPI YoY (from FRED CPIAUCSL), 10Y Treasury; SPY/QQQ relative performance

### Position Review (owned branch, deterministic)
Unrealised P&L ($ and %), holding period from `buy_date`, and a **trailing stop** at 1.5×ATR below the highest close since purchase — with a breach flag that biases synthesis toward TRIM/EXIT.

### Screening Gate (not-owned branch, deterministic)
Runs the shared hard gates plus screening-only checks (volatility ≥ 100%, drawdown ≤ −50%) **before any LLM call**. A failed screen returns `REJECT` with the reason and ends the pipeline — no Gemini quota burned.

### Sentiment / Chart Vision / Earnings
- **Sentiment:** up to 7 days of Finnhub headlines (15 normally, 30 on major-event keywords) → Gemini score −1.0 → +1.0
- **Chart Vision:** two mplfinance charts — 1-year daily with Fibonacci retracement overlay (0/23.6/38.2/50/61.8/100% anchored to the 252-day swing), and a clean 6-week close-up. Both sent in one Gemini Vision call with the ADX regime as text context.
- **Earnings:** quarterly financials, revenue trend, days to next earnings

### Synthesis (Hybrid)
**Layer 1 — Hard gates** (deterministic, no LLM):
| Gate | Default | Trigger |
|---|---|---|
| Pipeline failure | ON | Any critical data missing |
| Earnings proximity | ON | Earnings ≤ 7 days away |
| Revenue decline | ON | 3 consecutive quarters of declining sales |
| Extreme drawdown | OFF | Current drawdown ≤ -30% |
| Extreme volatility | OFF | Annualised vol ≥ 80% |
| Negative networth | OFF | Latest networth < 0 |
| Extreme macro | OFF | Fed rate ≥ 6% AND P/E ≥ 40 |

All thresholds configurable in `config/gates.py`. Gate verdicts are mapped into the active branch vocabulary.

**Layer 2 — Gemini 5-step decision tree:**
1. Earnings trust (HIGH / MEDIUM / LOW)
2. Macro headwind/tailwind
3. Chart signal (primary, highest weight)
4. Confirmation check (sector RS + sentiment + technicals)
5. Final synthesis → branch-specific verdict. The owned branch must reference cost basis and P&L; a breached trailing stop defaults toward TRIM/EXIT.

### Price Recommendation (deterministic)
| Verdict | Output |
|---|---|
| BUY / ADD | Entry zone anchored to nearest Fib support; stop = tighter of 1.5×ATR or next Fib below (ADD also floors at cost basis − 1×ATR); T1/T2 = next Fib resistances |
| EXIT / TRIM | Exit at market — shows P&L from cost basis |
| HOLD (owned) | Trailing stop suggestion |
| WATCH / AVOID / REJECT | No levels |

### Position Sizing (deterministic)
Fixed-fractional risk sizing with hard caps. For BUY/ADD, the share count is the **tightest** of:
1. **Risk budget** — `(risk_pct_per_trade % of portfolio) / (entry − stop)`
2. **Allocation cap** — position (incl. existing shares) ≤ `max_position_pct` of portfolio
3. **Spendable cash** — respects `cash_floor_pct` reserve and `max_cash_per_trade_pct` per trade

Output includes the binding constraint, dollar risk, % of portfolio, and cash remaining. TRIM sells back under the allocation cap; EXIT sells everything. All four parameters are editable in the UI **Settings** tab (persisted in SQLite).

---

## Funds & Portfolio Accounting
A single-row `account` table tracks your cash balance:
- **Add holding** → cost deducted from cash (rejected if insufficient — deposit first)
- **Sell holding** (💸 in the Portfolio tab) → proceeds at current market price credited back
- **Deposit / Withdraw** → manual adjustments via the Portfolio tab or API
- Holdings store the **actual** buy price and buy date: enter them manually, give just the date (closing price on that date is fetched), or leave blank for today's price.

Sizing always runs against a live snapshot of cash + market value of all holdings, so the allocation cap is relative to your whole portfolio.

---

## Backtest Engine
Deterministic replay of RSI/MACD/MA/ATR signals — no LLM calls.

**Signal rules:**
- BUY: MACD > Signal AND Close > MA180 AND RSI < 70
- SELL: MACD < Signal AND Close < MA180 AND RSI > 30 (long-term trend break)

**Trade management:** Signals checked weekly (Friday). Stop loss (1.5×ATR) enforced daily via `row["Low"]`. No max holding period by default (`max_hold_days=100000`); the cap is configurable via the API or the UI's advanced settings.

**Validated results (2020–2025, 8-stock basket, max-hold off):** mean return 354% vs 367% buy-and-hold (median 163% vs 114%), profit factor 10.9, beats buy-and-hold in 3 of 8 names. Note these parameters were tuned on the same window, so treat them as in-sample until validated out-of-sample.

**Metrics:** Total return vs buy-and-hold, win rate, avg win/loss, profit factor, max drawdown, Sharpe ratio, number of trades, avg holding days.

**Warmup:** Fetches 300 days before `start_date` for indicator warmup (MA180 requires 180 prior days) then trims to the requested range — no look-ahead bias.

---

## Getting Started

### Prerequisites
- Python 3.10+
- A **Google Gemini API key** (free tier: 20 req/day for gemini-2.5-flash; pay-as-you-go for unlimited)
- Optionally: **Finnhub API key** (sentiment degrades gracefully without it) and **FRED API key** (macro data)
- Two terminal windows (API + UI run separately)

### Installation
```bash
git clone https://github.com/Shylu0705/financial_intellligence_system.git
cd financial_intellligence_system

pip install -r requirements.txt

cp .env.example .env
# Fill in your API keys in .env
```

### Running the System

**Terminal 1 — API server:**
```bash
python main.py
# http://127.0.0.1:8000  |  Swagger docs: http://127.0.0.1:8000/docs
# First start runs DB migrations and seeds the account + default settings.
```

**Terminal 2 — Streamlit UI:**
```bash
streamlit run ui/app.py
# http://localhost:8501
```

**First-time setup:** go to the **Portfolio** tab and deposit cash — the sizing agent needs a bankroll, and adding holdings deducts from it.

**CLI (no UI):**
```bash
python test.py
```

### Environment Variables
| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Gemini API key |
| `FINNHUB_API_KEY` | *(optional)* | News headlines for sentiment agent |
| `FRED_API_KEY` | *(optional)* | Fed rate, CPI, Treasury yield |
| `RISK_FREE_RATE` | `0.04` | Annual risk-free rate for Sharpe ratio |
| `API_BASE_URL` | `http://127.0.0.1:8000` | FastAPI base URL (override for deployment) |

### Switching Models
All three LLM agents share a single factory in `core/llm.py`. To change the model:
```python
# core/llm.py
_MODEL = "gemini-2.5-flash"   # or "gemini-2.0-flash" with billing enabled
```

---

## UI — 5 Tabs

| Tab | Description |
|---|---|
| **Stock Analysis** | Full pipeline — verdict, position P&L + trailing stop, chart analysis, Fibonacci levels, ADX regime, price levels, **position sizing** |
| **Compare Stocks** | Side-by-side RSI, trend, Sharpe, max drawdown for two tickers |
| **Portfolio** | Cash balance + portfolio value, deposit/withdraw, add holdings (real buy price/date), P&L per holding, sell at market |
| **Backtest** | Date range picker, equity curve vs buy-and-hold, trade log with colour-coded returns |
| **Settings** | Position sizing parameters (risk %, allocation cap, cash floor, per-trade cash cap) |

Portfolio context is **auto-detected** — if an analysed ticker is in your portfolio, the pipeline takes the owned branch automatically with your stored cost basis and buy date. A manual override toggle also exists.

---

## API Reference

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/analyze` | `{ticker, owns_stock?, buy_price?, shares_held?}` | Full conditional pipeline |
| `POST` | `/backtest` | `{ticker, start_date, end_date, max_hold_days?, atr_mult?}` | Deterministic signal backtest |
| `GET` | `/portfolio` | — | List all holdings |
| `POST` | `/portfolio` | `{ticker, shares, buy_price?, buy_date?}` | Add holding — deducts cash |
| `DELETE` | `/portfolio/{ticker}?sold=true` | — | Sell (credits proceeds) or just remove (`sold=false`) |
| `GET` | `/account` | — | Cash balance + total portfolio value |
| `POST` | `/account/deposit` | `{amount}` | Add cash |
| `POST` | `/account/withdraw` | `{amount}` | Remove cash (rejects overdraft) |
| `GET` | `/settings` | — | Current sizing parameters |
| `PUT` | `/settings` | `{risk_pct_per_trade?, max_position_pct?, ...}` | Update sizing parameters |

Interactive docs at `http://127.0.0.1:8000/docs`.

---

## Error Handling
- Invalid tickers return `404` with a descriptive message
- Insufficient funds on add/withdraw return `400` with the exact shortfall
- LLM parse failures fall back to an `ERROR` recommendation state — pipeline does not crash
- Drifted LLM verdicts are coerced into the active branch vocabulary, never surfaced raw
- 429/503 from Gemini are auto-retried using the API's suggested delay (up to 3 attempts)
- Hard gates and the screening gate short-circuit before LLM calls on non-negotiable conditions
- All API errors surface the `detail` field directly in the Streamlit UI
