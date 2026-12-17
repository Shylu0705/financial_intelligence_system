from datetime import datetime, timedelta

import yfinance as yf
from sqlalchemy.orm import Session

from db.models import Account, Holding, Setting


class InsufficientFundsError(Exception):
    """Raised when a purchase would exceed the available cash balance."""


# ── Holdings ─────────────────────────────────────────────────────────────────

def _fetch_price(ticker: str, on_date: datetime | None = None) -> float:
    """
    Current market price, or the closing price on a specific date.
    For historical dates we fetch a small window ending the day after
    `on_date` and take the last available close (handles weekends/holidays).
    """
    if on_date is None:
        price = yf.Ticker(ticker).history(period="1d")["Close"].iloc[-1]
    else:
        start = on_date.strftime("%Y-%m-%d")
        end = (on_date + timedelta(days=5)).strftime("%Y-%m-%d")
        hist = yf.Ticker(ticker).history(start=start, end=end)
        if hist.empty:
            raise ValueError(f"No price data for {ticker} around {start}.")
        price = hist["Close"].iloc[0]
    return round(float(price), 2)


def add_stock(
    db: Session,
    ticker: str,
    shares: float,
    buy_price: float | None = None,
    buy_date:  datetime | None = None,
) -> Holding:
    """
    Persists a holding and deducts its cost from the cash balance.

    Price resolution:
      1. Explicit buy_price → use it as-is.
      2. buy_date only      → closing price on that date.
      3. Neither            → current market price.

    Raises InsufficientFundsError if cash can't cover shares × price.
    """
    ticker = ticker.upper().strip()

    if buy_price is None:
        buy_price = _fetch_price(ticker, buy_date)

    cost = round(shares * buy_price, 2)
    account = get_account(db)
    if account.cash_balance < cost:
        raise InsufficientFundsError(
            f"Buying {shares} × {ticker} @ ${buy_price:.2f} costs ${cost:,.2f} "
            f"but only ${account.cash_balance:,.2f} is available. Deposit funds first."
        )

    holding = Holding(
        ticker=ticker,
        shares=shares,
        buy_price=round(float(buy_price), 2),
        buy_date=buy_date or datetime.now(),
        date_added=datetime.now(),
    )
    try:
        db.add(holding)
        account.cash_balance = round(account.cash_balance - cost, 2)
        account.last_updated = datetime.now()
        db.commit()
        db.refresh(holding)
        return holding
    except Exception:
        db.rollback()
        raise


def get_holding(db: Session, ticker: str) -> Holding | None:
    """Returns the holding for a single ticker, or None if not in portfolio."""
    return db.query(Holding).filter(Holding.ticker == ticker.upper()).first()


def get_all_holdings(db: Session) -> list[Holding]:
    return db.query(Holding).all()


def delete_stock(db: Session, ticker: str, sold: bool = True) -> dict | None:
    """
    Removes a holding. If sold=True (default) the proceeds at the current
    market price are credited back to the cash balance.
    Returns a summary dict, or None if the ticker wasn't found.
    """
    item = db.query(Holding).filter(Holding.ticker == ticker.upper()).first()
    if not item:
        return None

    proceeds = 0.0
    if sold:
        sell_price = _fetch_price(item.ticker)
        proceeds = round(item.shares * sell_price, 2)
        account = get_account(db)
        account.cash_balance = round(account.cash_balance + proceeds, 2)
        account.last_updated = datetime.now()

    summary = {
        "ticker":   item.ticker,
        "shares":   item.shares,
        "sold":     sold,
        "proceeds": proceeds,
    }
    db.delete(item)
    db.commit()
    return summary


# ── Account (cash) ───────────────────────────────────────────────────────────

def get_account(db: Session) -> Account:
    """Returns the single account row (created on startup by init_db)."""
    account = db.query(Account).first()
    if account is None:  # safety net if init_db was skipped
        account = Account(id=1, cash_balance=0.0, last_updated=datetime.now())
        db.add(account)
        db.commit()
        db.refresh(account)
    return account


def adjust_cash(db: Session, amount: float) -> Account:
    """
    Deposits (positive) or withdraws (negative) cash.
    Raises InsufficientFundsError on overdraft.
    """
    account = get_account(db)
    new_balance = round(account.cash_balance + amount, 2)
    if new_balance < 0:
        raise InsufficientFundsError(
            f"Withdrawal of ${abs(amount):,.2f} exceeds balance of ${account.cash_balance:,.2f}."
        )
    account.cash_balance = new_balance
    account.last_updated = datetime.now()
    db.commit()
    db.refresh(account)
    return account


# ── Settings ─────────────────────────────────────────────────────────────────

def get_settings(db: Session) -> dict[str, float]:
    return {s.key: s.value for s in db.query(Setting).all()}


def update_settings(db: Session, updates: dict[str, float]) -> dict[str, float]:
    """Updates existing setting keys only — unknown keys are rejected upstream."""
    for key, value in updates.items():
        setting = db.query(Setting).filter(Setting.key == key).first()
        if setting:
            setting.value = float(value)
    db.commit()
    return get_settings(db)
