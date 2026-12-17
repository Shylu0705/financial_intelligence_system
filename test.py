"""
CLI runner for a quick terminal analysis — bypasses the API layer.

Note: because this skips the API, there is no DB lookup — portfolio and
account context are entered manually below. Cash defaults to $10,000 so
the position sizing agent has a bankroll to size against.
"""

from core.workflow import run_financial_analysis

if __name__ == "__main__":
    ticker_symbol = input("Enter a NYSE ticker: ").upper().strip()

    owns = input("Do you own this stock? [y/N]: ").strip().lower() == "y"
    buy_price, shares_held, buy_date = 0.0, 0.0, ""
    if owns:
        buy_price   = float(input("  Buy price per share ($): ").strip() or 0)
        shares_held = float(input("  Shares held: ").strip() or 0)
        buy_date    = input("  Buy date (YYYY-MM-DD, blank to skip): ").strip()

    cash = float(input("Cash available for sizing ($, default 10000): ").strip() or 10_000)
    print()

    result = run_financial_analysis(
        ticker_symbol,
        owns_stock=owns,
        buy_price=buy_price,
        shares_held=shares_held,
        buy_date=buy_date,
        cash_balance=cash,
        portfolio_value=cash + buy_price * shares_held,
    )

    print("\n--- EXECUTIVE SUMMARY ---")
    print(result["final_report"])

    if result.get("price_rec_note"):
        print("\n--- PRICE LEVELS ---")
        print(result["price_rec_note"])

    if result.get("sizing_note"):
        print("\n--- POSITION SIZING ---")
        print(result["sizing_note"])
