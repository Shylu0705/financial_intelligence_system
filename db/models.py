from sqlalchemy import Column, DateTime, Float, Integer, String

from db.database import Base


class Holding(Base):
    __tablename__ = "holdings"

    id         = Column(Integer, primary_key=True, index=True)
    ticker     = Column(String,  unique=True, index=True, nullable=False)
    shares     = Column(Float,   nullable=False)
    buy_price  = Column(Float,   nullable=False)
    buy_date   = Column(DateTime, nullable=True)   # actual purchase date (user-supplied)
    date_added = Column(DateTime, nullable=False)  # when the row was created in the app


class Account(Base):
    """Single-row table holding the user's available cash balance."""
    __tablename__ = "account"

    id           = Column(Integer, primary_key=True)
    cash_balance = Column(Float,   nullable=False, default=0.0)
    last_updated = Column(DateTime, nullable=False)


class Setting(Base):
    """Key-value store for user-configurable sizing/risk parameters."""
    __tablename__ = "settings"

    key   = Column(String, primary_key=True)
    value = Column(Float,  nullable=False)
