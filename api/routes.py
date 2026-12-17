import asyncio
from datetime import datetime

import yfinance as yf
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.backtester import run_backtest
from core.workflow import run_financial_analysis
from db.crud import (
    InsufficientFundsError,
    add_stock,
    adjust_cash,
    delete_stock,
    get_account,
    get_all_holdings,
    get_holding,
    get_settings,
    update_settings,
)
from db.database import get_db, init_db

app = FastAPI(
    title="Financial Intelligence System",
    description="Multi-Agent AI System for Stock Analysis",
    version="3.0",
)


@app.on_event("startup")
def on_startup():
    """Initialise DB tables + migrations when the API server starts."""
    init_db()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TickerRequest(BaseModel):
    ticker:      str
    owns_stock:  bool  = False   # manual override — DB lookup takes priority
    buy_price:   float = 0.0
    shares_held: float = 0.0

class HoldingRequest(BaseModel):
    ticker:    str
    shares:    float
    buy_price: float | None = None   # optional — falls back to price on buy_date / today
    buy_date:  str   | None = None   # "YYYY-MM-DD"

class CashRequest(BaseModel):
    amount: float   # positive number; endpoint decides deposit vs withdraw

class SettingsRequest(BaseModel):
    risk_pct_per_trade:     float | None = None
    max_position_pct:       float | None = None
    cash_floor_pct:         float | None = None
    max_cash_per_trade_pct: float | None = None

class BacktestRequest(BaseModel):
    ticker:        str
    start_date:    str
    end_date:      str
    max_hold_days: int   = 100000
    atr_mult:      float = 1.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _portfolio_snapshot(db: Session) -> tuple[float, float]:
    """
    Returns (cash_balance, total_portfolio_value) where total value is
    cash + current market value of all holdings. Prices are batch-fetched;
    a holding whose price fetch fails falls back to its cost basis.
    """
    account  = get_account(db)
    holdings = get_all_holdings(db)
    total    = account.cash_balance

    if holdings:
        tickers = [h.ticker for h in holdings]
        try:
            data = yf.download(tickers, period="1d", progress=False)["Close"]
            for h in holdings:
                try:
                    price = float(data[h.ticker].iloc[-1]) if len(tickers) > 1 else float(data.iloc[-1])
                except Exception:
                    price = h.buy_price
                total += h.shares * price
        except Exception:
            total += sum(h.shares * h.buy_price for h in holdings)

    return round(account.cash_balance, 2), round(total, 2)


# ---------------------------------------------------------------------------
# Analysis endpoint
# ---------------------------------------------------------------------------

@app.post("/analyze", summary="Run the multi-agent pipeline for a ticker")
async def analyze_stock(request: TickerRequest, db: Session = Depends(get_db)):
    """
    Portfolio context resolution (priority order):
      1. DB lookup — if the ticker is in the portfolio, use stored values.
      2. Manual override — request body with owns_stock=True.
      3. Default — no position context.

    The account snapshot (cash + total portfolio value) and sizing settings
    are always seeded so the position sizing agent can run.
    """
    ticker = request.ticker.upper().strip()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker symbol cannot be empty.")

    holding = get_holding(db, ticker)
    if holding:
        owns_stock  = True
        buy_price   = holding.buy_price
        shares_held = holding.shares
        buy_date    = holding.buy_date.strftime("%Y-%m-%d") if holding.buy_date else ""
        print(f"[API] Portfolio position found for {ticker}: {shares_held} shares @ ${buy_price:.2f}")
    else:
        owns_stock  = request.owns_stock
        buy_price   = request.buy_price
        shares_held = request.shares_held
        buy_date    = ""

    cash_balance, portfolio_value = _portfolio_snapshot(db)
    sizing_settings = get_settings(db)

    try:
        result = await asyncio.to_thread(
            run_financial_analysis,
            ticker,
            owns_stock,
            buy_price,
            shares_held,
            buy_date,
            cash_balance,
            portfolio_value,
            sizing_settings,
        )
        result["portfolio_source"] = "db" if holding else ("manual" if owns_stock else "none")
        result["portfolio_value"]  = portfolio_value

        if result.get("data_range", {}).get("start") is None:
            raise HTTPException(
                status_code=404,
                detail=f"No market data found for ticker '{ticker}'.",
            )

        return result

    except HTTPException:
        raise
    except Exception as e:
        print(f"[API] Unhandled error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Backtest endpoint
# ---------------------------------------------------------------------------

@app.post("/backtest", summary="Run a deterministic backtest for a ticker")
async def backtest_stock(request: BacktestRequest):
    ticker = request.ticker.upper().strip()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker cannot be empty.")

    try:
        result = await asyncio.to_thread(
            run_backtest,
            ticker,
            request.start_date,
            request.end_date,
            request.max_hold_days,
            request.atr_mult,
        )
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Portfolio endpoints
# ---------------------------------------------------------------------------

@app.get("/portfolio", summary="List all holdings")
def list_holdings(db: Session = Depends(get_db)):
    holdings = get_all_holdings(db)
    return [
        {
            "ticker":     h.ticker,
            "shares":     h.shares,
            "buy_price":  h.buy_price,
            "buy_date":   h.buy_date.strftime("%Y-%m-%d") if h.buy_date else None,
            "date_added": h.date_added.strftime("%Y-%m-%d"),
        }
        for h in holdings
    ]


@app.post("/portfolio", summary="Add a holding (deducts cost from cash)")
def add_holding(request: HoldingRequest, db: Session = Depends(get_db)):
    if not request.ticker or request.shares <= 0:
        raise HTTPException(status_code=400, detail="Valid ticker and shares > 0 required.")

    buy_date = None
    if request.buy_date:
        try:
            buy_date = datetime.strptime(request.buy_date, "%Y-%m-%d")
        except ValueError:
            raise HTTPException(status_code=400, detail="buy_date must be YYYY-MM-DD.")

    try:
        holding = add_stock(db, request.ticker, request.shares, request.buy_price, buy_date)
        account = get_account(db)
        return {
            "message":      f"Added {holding.ticker}",
            "buy_price":    holding.buy_price,
            "cash_balance": account.cash_balance,
        }
    except InsufficientFundsError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/portfolio/{ticker}", summary="Remove a holding")
def remove_holding(ticker: str, sold: bool = True, db: Session = Depends(get_db)):
    """sold=true (default) credits proceeds at current market price back to cash."""
    summary = delete_stock(db, ticker, sold=sold)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"'{ticker}' not found in portfolio.")
    account = get_account(db)
    msg = (
        f"Sold {summary['shares']:g} × {summary['ticker']} for ${summary['proceeds']:,.2f}"
        if summary["sold"]
        else f"Removed {summary['ticker']} (no sale recorded)"
    )
    return {"message": msg, "cash_balance": account.cash_balance}


# ---------------------------------------------------------------------------
# Account (cash) endpoints
# ---------------------------------------------------------------------------

@app.get("/account", summary="Cash balance + total portfolio value")
def account_info(db: Session = Depends(get_db)):
    cash, total = _portfolio_snapshot(db)
    return {"cash_balance": cash, "portfolio_value": total}


@app.post("/account/deposit", summary="Add cash to the account")
def deposit(request: CashRequest, db: Session = Depends(get_db)):
    if request.amount <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive.")
    account = adjust_cash(db, request.amount)
    return {"message": f"Deposited ${request.amount:,.2f}", "cash_balance": account.cash_balance}


@app.post("/account/withdraw", summary="Withdraw cash from the account")
def withdraw(request: CashRequest, db: Session = Depends(get_db)):
    if request.amount <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive.")
    try:
        account = adjust_cash(db, -request.amount)
    except InsufficientFundsError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"message": f"Withdrew ${request.amount:,.2f}", "cash_balance": account.cash_balance}


# ---------------------------------------------------------------------------
# Settings endpoints
# ---------------------------------------------------------------------------

@app.get("/settings", summary="Current sizing/risk settings")
def read_settings(db: Session = Depends(get_db)):
    return get_settings(db)


@app.put("/settings", summary="Update sizing/risk settings")
def write_settings(request: SettingsRequest, db: Session = Depends(get_db)):
    updates = {k: v for k, v in request.dict().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No settings provided.")
    for key, value in updates.items():
        if value < 0 or value > 100:
            raise HTTPException(status_code=400, detail=f"{key} must be between 0 and 100.")
    return update_settings(db, updates)
