from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "sqlite:///portfolio_v2.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """
    FastAPI-compatible dependency that yields a database session and
    guarantees it is closed after the request, even on error.

    Usage in a route:
        @app.get("/...")
        def my_route(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """
    Creates all tables defined under Base and applies lightweight migrations.
    Call once on startup.
    """
    from db import models  # noqa: F401 — import triggers table registration
    Base.metadata.create_all(bind=engine)
    _migrate()
    _seed_defaults()


def _migrate():
    """
    SQLite doesn't add new columns via create_all() on existing tables,
    so we patch the holdings table in place if buy_date is missing.
    Existing rows fall back to date_added as their buy date.
    """
    from sqlalchemy import text

    with engine.connect() as conn:
        cols = [row[1] for row in conn.execute(text("PRAGMA table_info(holdings)"))]
        if "buy_date" not in cols:
            conn.execute(text("ALTER TABLE holdings ADD COLUMN buy_date DATETIME"))
            conn.execute(text("UPDATE holdings SET buy_date = date_added WHERE buy_date IS NULL"))
            conn.commit()
            print("[DB] Migrated: added buy_date column to holdings.")


def _seed_defaults():
    """Creates the account row and default settings if they don't exist yet."""
    from datetime import datetime

    from db.models import Account, Setting

    DEFAULT_SETTINGS = {
        "risk_pct_per_trade":     1.5,   # % of portfolio value risked per trade
        "max_position_pct":       20.0,  # max % of portfolio in a single position
        "cash_floor_pct":         20.0,  # % of portfolio value to always keep as cash
        "max_cash_per_trade_pct": 50.0,  # max % of available cash spent on one trade
    }

    db = SessionLocal()
    try:
        if db.query(Account).first() is None:
            db.add(Account(id=1, cash_balance=0.0, last_updated=datetime.now()))

        existing = {s.key for s in db.query(Setting).all()}
        for key, value in DEFAULT_SETTINGS.items():
            if key not in existing:
                db.add(Setting(key=key, value=value))

        db.commit()
    finally:
        db.close()
