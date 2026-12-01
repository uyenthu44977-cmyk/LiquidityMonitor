
import pandas as pd

# Doc du lieu
df = pd.read_csv("data_processed/csv/summary.csv")

df["tradingDate"] = pd.to_datetime(df["tradingDate"])

# Cac truong hop can kiem tra
cases = {
    "VGI": "2026-07-28",
    "VNX": "2025-10-27",
}

columns = [
    "symbol",
    "tradingDate",
    "open",
    "high",
    "low",
    "close",
    "priceChange",
    "priceChangePercentage",
    "average",
    "totalMatch",
    "totalMatchValue",
]

# Lay du lieu 10 ngay truoc va sau ngay bat thuong
for symbol, date in cases.items():

    target_date = pd.Timestamp(date)

    result = df[
        (df["symbol"] == symbol)
        & (
            df["tradingDate"].between(
                target_date - pd.Timedelta(days=10),
                target_date + pd.Timedelta(days=10),
            )
        )
    ].sort_values("tradingDate")

    print("\n" + "=" * 70)
    print(f"MA CO PHIEU: {symbol} | NGAY KIEM TRA: {date}")
    print("=" * 70)

    if result.empty:
        print("Khong tim thay du lieu.")
    else:
        print(result[columns].to_string(index=False))
