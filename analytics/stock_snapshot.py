
import pandas as pd
from pathlib import Path


# ============================================================
# 1. CAU HINH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data_processed" / "csv"

REFERENCE_FILE = DATA_DIR / "stock_reference.csv"
TRADE_FILE = DATA_DIR / "realtime_trades.csv"
QUOTE_FILE = DATA_DIR / "realtime_quotes.csv"

OUTPUT_FILE = DATA_DIR / "realtime_stock_snapshot.csv"


# ============================================================
# 2. DOC DU LIEU
# ============================================================

def load_data():

    reference = pd.read_csv(REFERENCE_FILE)
    trades = pd.read_csv(TRADE_FILE)
    quotes = pd.read_csv(QUOTE_FILE)

    for df in [reference, trades, quotes]:
        df["symbol"] = (
            df["symbol"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    trades["trading_time"] = pd.to_datetime(
        trades["trading_time"],
        errors="coerce"
    )

    quotes["trading_time"] = pd.to_datetime(
        quotes["trading_time"],
        errors="coerce"
    )

    return reference, trades, quotes


# ============================================================
# 3. TONG HOP GIAO DICH TRADE
# ============================================================

def summarize_trades(trades):

    if trades.empty:
        return pd.DataFrame(columns=[
            "symbol",
            "last_trade_time",
            "last_trade_price",
            "period_high",
            "period_low",
            "period_volume",
            "period_value",
            "trade_count"
        ])

    trades = trades.dropna(
        subset=["symbol", "trading_time", "price", "quantity"]
    ).copy()

    trades = trades.sort_values("trading_time")

    result = trades.groupby("symbol").agg(
        last_trade_time=("trading_time", "max"),
        last_trade_price=("price", "last"),
        period_high=("price", "max"),
        period_low=("price", "min"),
        period_volume=("quantity", "sum"),
        period_value=("value", "sum"),
        trade_count=("price", "count")
    ).reset_index()

    return result


# ============================================================
# 4. LAY BANG GIA QUOTE MOI NHAT
# ============================================================

def summarize_quotes(quotes):

    if quotes.empty:
        return pd.DataFrame(columns=[
            "symbol",
            "last_quote_time",
            "best_bid_price",
            "best_bid_volume",
            "best_ask_price",
            "best_ask_volume",
            "bid_depth_3",
            "ask_depth_3",
            "order_book_imbalance"
        ])

    quotes = quotes.dropna(
        subset=["symbol", "trading_time"]
    ).copy()

    quotes = quotes.sort_values("trading_time")

    latest = quotes.drop_duplicates(
        subset=["symbol"],
        keep="last"
    ).copy()

    latest = latest.rename(
        columns={"trading_time": "last_quote_time"}
    )

    columns = [
        "symbol",
        "last_quote_time",
        "best_bid_price",
        "best_bid_volume",
        "best_ask_price",
        "best_ask_volume",
        "bid_depth_3",
        "ask_depth_3",
        "order_book_imbalance"
    ]

    return latest[columns]


# ============================================================
# 5. KET HOP DU LIEU
# ============================================================

def build_snapshot(reference, trades, quotes):

    trade_summary = summarize_trades(trades)

    quote_summary = summarize_quotes(quotes)

    snapshot = reference.merge(
        trade_summary,
        on="symbol",
        how="left"
    )

    snapshot = snapshot.merge(
        quote_summary,
        on="symbol",
        how="left"
    )

    # Bien dong gia so voi gia dong cua gan nhat
    snapshot["price_change_pct"] = (
        (
            snapshot["last_trade_price"]
            - snapshot["last_close"]
        )
        / snapshot["last_close"]
    ) * 100

    # Xac dinh ma co nhan duoc ban tin hay khong
    snapshot["has_trade"] = (
        snapshot["trade_count"].notna()
    )

    snapshot["has_quote"] = (
        snapshot["last_quote_time"].notna()
    )

    return snapshot.sort_values(
        ["board", "symbol"]
    )


# ============================================================
# 6. LUU KET QUA
# ============================================================

def main():

    print("===== SMART STOCK ALERT =====")
    print("BUILDING REALTIME STOCK SNAPSHOT")

    reference, trades, quotes = load_data()

    snapshot = build_snapshot(
        reference,
        trades,
        quotes
    )

    snapshot.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== KET QUA =====")

    print("Tong so ma trong danh sach:", len(snapshot))

    print(
        "So ma co ban tin TRADE:",
        int(snapshot["has_trade"].sum())
    )

    print(
        "So ma co ban tin QUOTE:",
        int(snapshot["has_quote"].sum())
    )

    print(
        "So ma co ca TRADE va QUOTE:",
        int(
            (
                snapshot["has_trade"]
                & snapshot["has_quote"]
            ).sum()
        )
    )

    print(
        "So ma co bien dong gia tinh duoc:",
        int(snapshot["price_change_pct"].notna().sum())
    )

    print("\n10 MA CO BIEN DONG GIA LON NHAT:")

    columns = [
        "symbol",
        "board",
        "last_close",
        "last_trade_price",
        "price_change_pct",
        "period_volume",
        "period_value",
        "order_book_imbalance"
    ]

    movers = snapshot.dropna(
        subset=["price_change_pct"]
    ).copy()

    movers = movers.reindex(
        movers["price_change_pct"].abs()
        .sort_values(ascending=False).index
    )

    print(
        movers[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nFILE DA LUU:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
