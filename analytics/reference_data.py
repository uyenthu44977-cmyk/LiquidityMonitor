
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. CAU HINH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data_processed" / "csv"

OHLCV_FILE = DATA_DIR / "ohlcv.csv"
SECURITIES_FILE = DATA_DIR / "securities.csv"

OUTPUT_FILE = DATA_DIR / "stock_reference.csv"

LOOKBACK_SESSIONS = 60


# ============================================================
# 2. DOC DU LIEU
# ============================================================

def load_data():

    ohlcv = pd.read_csv(OHLCV_FILE)
    securities = pd.read_csv(SECURITIES_FILE)

    ohlcv["symbol"] = (
        ohlcv["symbol"].astype(str).str.strip().str.upper()
    )

    securities["symbol"] = (
        securities["symbol"].astype(str).str.strip().str.upper()
    )

    ohlcv["tradingDate"] = pd.to_datetime(
        ohlcv["tradingDate"],
        errors="coerce"
    )

    numeric_cols = ["close", "volume", "value"]

    for col in numeric_cols:
        ohlcv[col] = pd.to_numeric(
            ohlcv[col], errors="coerce"
        )

    # Chi su dung cac ma duoc SSI phan loai la Stock
    valid_symbols = set(
        securities.loc[
            securities["stockType"].eq("Stock"),
            "symbol"
        ]
    )

    ohlcv = ohlcv[
        ohlcv["symbol"].isin(valid_symbols)
    ].copy()

    ohlcv = ohlcv.dropna(
        subset=["symbol", "tradingDate", "close"]
    )

    ohlcv = ohlcv.sort_values(
        ["symbol", "tradingDate"]
    )

    return ohlcv, securities


# ============================================================
# 3. TINH CAC CHI TIEU THAM CHIEU
# ============================================================

def calculate_reference(ohlcv):

    results = []

    for symbol, group in ohlcv.groupby("symbol"):

        group = group.sort_values("tradingDate").copy()

        # Lay toi da 60 phien gan nhat
        recent = group.tail(LOOKBACK_SESSIONS).copy()

        # Loi suat hang ngay
        recent["daily_return_pct"] = (
            recent["close"].pct_change() * 100
        )

        valid_volume = recent["volume"].dropna()
        valid_value = recent["value"].dropna()

        results.append({
            "symbol": symbol,

            "last_date": recent["tradingDate"].max(),

            "last_close": recent["close"].iloc[-1],

            "avg_daily_volume": (
                valid_volume.mean()
                if not valid_volume.empty else np.nan
            ),

            "median_daily_volume": (
                valid_volume.median()
                if not valid_volume.empty else np.nan
            ),

            "avg_daily_value": (
                valid_value.mean()
                if not valid_value.empty else np.nan
            ),

            "median_daily_value": (
                valid_value.median()
                if not valid_value.empty else np.nan
            ),

            "daily_return_std": (
                recent["daily_return_pct"].std()
            ),

            "observations": len(recent)
        })

    return pd.DataFrame(results)


# ============================================================
# 4. BO SUNG THONG TIN CO PHIEU
# ============================================================

def add_stock_info(reference, securities):

    stock_info = securities[
        ["symbol", "board", "symbolNameVi"]
    ].drop_duplicates("symbol")

    reference = reference.merge(
        stock_info,
        on="symbol",
        how="left"
    )

    columns = [
        "board",
        "symbol",
        "symbolNameVi",
        "last_date",
        "last_close",
        "avg_daily_volume",
        "median_daily_volume",
        "avg_daily_value",
        "median_daily_value",
        "daily_return_std",
        "observations"
    ]

    return reference[columns].sort_values(
        ["board", "symbol"]
    )


# ============================================================
# 5. LUU DU LIEU THAM CHIEU
# ============================================================

def main():

    print("===== SMART STOCK ALERT =====")
    print("BUILDING HISTORICAL REFERENCE DATA")

    ohlcv, securities = load_data()

    reference = calculate_reference(ohlcv)

    reference = add_stock_info(
        reference,
        securities
    )

    reference.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== KET QUA =====")

    print("So ma co du lieu tham chieu:", len(reference))

    print("So phien toi da moi ma:", LOOKBACK_SESSIONS)

    print("File da luu:", OUTPUT_FILE)

    print("\n5 DONG DAU TIEN:")

    print(
        reference.head(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
