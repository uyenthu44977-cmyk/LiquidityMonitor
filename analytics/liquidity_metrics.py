
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. CAU HINH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data_processed" / "csv"

OHLCV_FILE = DATA_DIR / "ohlcv.csv"
SUMMARY_FILE = DATA_DIR / "summary.csv"

OUTPUT_FILE = DATA_DIR / "liquidity_metrics.csv"

BOARDS = ["HOSE", "HNX", "UPCOM"]

KEYS = ["board", "symbol", "tradingDate"]


# ============================================================
# 2. DOC DU LIEU
# ============================================================

def load_data():

    if not OHLCV_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay: {OHLCV_FILE}"
        )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay: {SUMMARY_FILE}"
        )

    ohlcv = pd.read_csv(OHLCV_FILE)

    summary = pd.read_csv(SUMMARY_FILE)

    print("OHLCV:", len(ohlcv), "dong")
    print("SUMMARY:", len(summary), "dong")

    required_ohlcv = {
        "board", "symbol", "tradingDate",
        "open", "high", "low", "close",
        "volume", "value"
    }

    missing = required_ohlcv - set(ohlcv.columns)

    if missing:
        raise ValueError(
            f"OHLCV thieu cac cot: {sorted(missing)}"
        )

    required_summary = {
        "board", "symbol", "tradingDate"
    }

    missing = required_summary - set(summary.columns)

    if missing:
        raise ValueError(
            f"Summary thieu cac cot: {sorted(missing)}"
        )

    return ohlcv, summary


# ============================================================
# 3. LAM SACH DU LIEU
# ============================================================

def clean_data(ohlcv, summary):

    ohlcv = ohlcv.copy()
    summary = summary.copy()

    for df in [ohlcv, summary]:

        df["board"] = (
            df["board"].astype(str).str.strip().str.upper()
        )

        df["symbol"] = (
            df["symbol"].astype(str).str.strip().str.upper()
        )

        df["tradingDate"] = pd.to_datetime(
            df["tradingDate"],
            errors="coerce"
        )

        df.dropna(
            subset=["board", "symbol", "tradingDate"],
            inplace=True
        )

        df.drop(
            columns=[
                col for col in ["updated_at"]
                if col in df.columns
            ],
            inplace=True
        )

    ohlcv = ohlcv[
        ohlcv["board"].isin(BOARDS)
    ].copy()

    summary = summary[
        summary["board"].isin(BOARDS)
    ].copy()

    numeric_columns = [
        "open", "high", "low", "close",
        "volume", "value"
    ]

    for col in numeric_columns:
        ohlcv[col] = pd.to_numeric(
            ohlcv[col],
            errors="coerce"
        )

    summary_numeric = [
        "totalMatch",
        "totalMatchValue",
        "totalBuy",
        "totalSell",
        "totalForeignBuy",
        "totalForeignSell"
    ]

    for col in summary_numeric:

        if col in summary.columns:

            summary[col] = pd.to_numeric(
                summary[col],
                errors="coerce"
            )

    before = len(ohlcv)

    ohlcv.drop_duplicates(
        subset=KEYS,
        keep="last",
        inplace=True
    )

    print(
        "OHLCV duplicate removed:",
        before - len(ohlcv)
    )

    ohlcv = ohlcv.dropna(
        subset=["close", "high", "low", "value"]
    )

    ohlcv = ohlcv[
        (ohlcv["close"] > 0)
        & (ohlcv["value"] > 0)
        & (ohlcv["volume"] >= 0)
    ].copy()

    summary.drop_duplicates(
        subset=KEYS,
        keep="last",
        inplace=True
    )

    return ohlcv, summary


# ============================================================
# 4. KET HOP OHLCV VA SUMMARY
# ============================================================

def merge_data(ohlcv, summary):

    summary_columns = [
        col for col in [
            "board",
            "symbol",
            "tradingDate",
            "totalMatch",
            "totalMatchValue"
        ]
        if col in summary.columns
    ]

    summary_part = summary[summary_columns].copy()

    df = ohlcv.merge(
        summary_part,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    return df


# ============================================================
# 5. TINH CAC CHI SO THANH KHOAN
# ============================================================

def calculate_metrics(df):

    df = df.copy()

    df = df.sort_values(
        ["board", "symbol", "tradingDate"]
    ).reset_index(drop=True)

    grouped = df.groupby(
        ["board", "symbol"],
        sort=False
    )

    # --------------------------------------------------------
    # 5.1 LOI SUAT GIA
    # --------------------------------------------------------

    df["daily_return"] = grouped["close"].pct_change(
        fill_method=None
    )

    # --------------------------------------------------------
    # 5.2 BIEN DONG GIA TRONG NGAY
    # --------------------------------------------------------

    df["intraday_range_pct"] = (
        (df["high"] - df["low"])
        / df["close"]
    ) * 100

    # --------------------------------------------------------
    # 5.3 GIA TRI GIAO DICH BINH QUAN 5 QUAN SAT
    # --------------------------------------------------------

    df["avg_value_5obs"] = (
        df.groupby(["board", "symbol"])["value"]
        .transform(
            lambda x: x.rolling(
                window=5,
                min_periods=5
            ).mean()
        )
    )

    # --------------------------------------------------------
    # 5.4 GIA TRI GIAO DICH BINH QUAN 20 QUAN SAT
    # --------------------------------------------------------

    df["avg_value_20obs"] = (
        df.groupby(["board", "symbol"])["value"]
        .transform(
            lambda x: x.rolling(
                window=20,
                min_periods=20
            ).mean()
        )
    )

    # --------------------------------------------------------
    # 5.5 KHOI LUONG SO VOI BINH QUAN 20 QUAN SAT
    # --------------------------------------------------------

    df["avg_volume_20obs"] = (
        df.groupby(["board", "symbol"])["volume"]
        .transform(
            lambda x: x.rolling(
                window=20,
                min_periods=20
            ).mean()
        )
    )

    df["relative_volume_20obs"] = (
        df["volume"] / df["avg_volume_20obs"]
    )

    # --------------------------------------------------------
    # 5.6 BIEN DONG LOI SUAT 20 QUAN SAT
    # --------------------------------------------------------

    df["return_volatility_20obs"] = (
        df.groupby(["board", "symbol"])["daily_return"]
        .transform(
            lambda x: x.rolling(
                window=20,
                min_periods=10
            ).std()
        )
    )

    # --------------------------------------------------------
    # 5.7 AMIHUD ILLIQUIDITY
    # --------------------------------------------------------

    # |Daily return| / Trading value
    # Trading value su dung don vi goc tu SSI.

    df["amihud_illiquidity"] = (
        df["daily_return"].abs() / df["value"]
    )

    df.loc[
        df["value"] <= 0,
        "amihud_illiquidity"
    ] = np.nan

    # --------------------------------------------------------
    # 5.8 TY LE GIA TRI GIAO DICH SO VOI BINH QUAN
    # --------------------------------------------------------

    df["relative_value_20obs"] = (
        df["value"] / df["avg_value_20obs"]
    )

    return df


# ============================================================
# 6. XUAT KET QUA
# ============================================================

def save_results(df):

    columns = [
        "board",
        "symbol",
        "tradingDate",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "value",
        "totalMatch",
        "totalMatchValue",
        "daily_return",
        "intraday_range_pct",
        "avg_value_5obs",
        "avg_value_20obs",
        "avg_volume_20obs",
        "relative_volume_20obs",
        "return_volatility_20obs",
        "amihud_illiquidity",
        "relative_value_20obs"
    ]

    columns = [
        col for col in columns
        if col in df.columns
    ]

    result = df[columns].copy()

    result["tradingDate"] = (
        result["tradingDate"].dt.strftime("%Y-%m-%d")
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDa luu ket qua:")
    print(OUTPUT_FILE)

    print("Tong so dong:", len(result))

    print("\nSo ma theo san:")

    print(
        result.groupby("board")["symbol"].nunique()
    )

    print("\nNam dong du lieu cuoi:")

    print(result.tail(5).to_string(index=False))


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("===== LIQUIDITY METRICS =====")

    ohlcv, summary = load_data()

    ohlcv, summary = clean_data(
        ohlcv,
        summary
    )

    df = merge_data(
        ohlcv,
        summary
    )

    df = calculate_metrics(df)

    save_results(df)

    print("\nHOAN THANH TINH TOAN CHI SO THANH KHOAN.")


if __name__ == "__main__":
    main()
