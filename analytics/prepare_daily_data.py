
from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# SMART STOCK ALERT
# CHUAN HOA DU LIEU LICH SU CO PHIEU
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data_processed" / "csv"

OHLCV_FILE = DATA_DIR / "ohlcv.csv"
SUMMARY_FILE = DATA_DIR / "summary.csv"
SECURITIES_FILE = DATA_DIR / "securities.csv"
RECON_FILE = DATA_DIR / "price_reconciliation.csv"

OUTPUT_FILE = DATA_DIR / "daily_stock_data.csv"
QUALITY_FILE = DATA_DIR / "daily_data_quality_report.csv"


# ------------------------------------------------------------
# 1. DOC DU LIEU VA HAM HO TRO
# ------------------------------------------------------------

def read_csv_required(path, name):
    if not path.exists():
        raise FileNotFoundError(
            f"Khong tim thay file {name}: {path}"
        )

    print(f"Dang doc {name}...")
    return pd.read_csv(path, low_memory=False)


def normalize_keys(df):
    df = df.copy()

    df["symbol"] = (
        df["symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["board"] = (
        df["board"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["tradingDate"] = pd.to_datetime(
        df["tradingDate"],
        format="mixed",
        errors="coerce"
    )

    return df


def check_duplicates(df, name, keys):
    duplicated = df.duplicated(keys, keep=False)
    count = int(duplicated.sum())

    print(
        f"{name}: {count:,} dong nam trong khoa bi trung."
    )

    if count > 0:
        print(
            df.loc[duplicated, keys]
            .head(10)
            .to_string(index=False)
        )

        raise ValueError(
            f"Phat hien khoa trung trong {name}. "
            "Can xu ly truoc khi ghep du lieu."
        )


def to_numeric_columns(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    return df


def to_bool(series):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


# ------------------------------------------------------------
# 2. DOC CAC FILE DAU VAO
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("SMART STOCK ALERT - PREPARE DAILY DATA")
    print("=" * 70)

    ohlcv = read_csv_required(
        OHLCV_FILE,
        "OHLCV"
    )

    summary = read_csv_required(
        SUMMARY_FILE,
        "SUMMARY"
    )

    securities = read_csv_required(
        SECURITIES_FILE,
        "SECURITIES"
    )

    required_ohlcv = {
        "symbol", "tradingDate", "open", "high",
        "low", "close", "volume", "value", "board"
    }

    required_summary = {
        "symbol", "tradingDate",
        "priceChangePercentage",
        "totalMatch", "totalMatchValue", "board"
    }

    required_securities = {
        "symbol", "board", "stockType"
    }

    for col in required_ohlcv:
        if col not in ohlcv.columns:
            raise ValueError(
                f"OHLCV thieu cot: {col}"
            )

    for col in required_summary:
        if col not in summary.columns:
            raise ValueError(
                f"SUMMARY thieu cot: {col}"
            )

    for col in required_securities:
        if col not in securities.columns:
            raise ValueError(
                f"SECURITIES thieu cot: {col}"
            )

    ohlcv = normalize_keys(ohlcv)
    summary = normalize_keys(summary)

    securities = securities.copy()

    securities["symbol"] = (
        securities["symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    securities["board"] = (
        securities["board"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    securities["stockType"] = (
        securities["stockType"]
        .astype("string")
        .str.strip()
    )

    keys = [
        "symbol",
        "tradingDate",
        "board"
    ]


    # --------------------------------------------------------
    # 3. KIEM TRA KHOA VA DU LIEU TRUNG
    # --------------------------------------------------------

    ohlcv = ohlcv.dropna(subset=keys)
    summary = summary.dropna(subset=keys)

    securities = securities.dropna(
        subset=["symbol", "board"]
    )

    check_duplicates(
        ohlcv,
        "OHLCV",
        keys
    )

    check_duplicates(
        summary,
        "SUMMARY",
        keys
    )

    # Chi giu co phieu thuong.
    # securities.csv la nguon danh muc chung khoan.
    securities = securities[
        securities["stockType"]
        .str.lower()
        .eq("stock")
    ].copy()

    securities = securities.drop_duplicates(
        subset=["symbol", "board"]
    )


    # --------------------------------------------------------
    # 4. CHUAN HOA CAC BIEN SO
    # --------------------------------------------------------

    ohlcv_numeric = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "value"
    ]

    summary_numeric = [
        "priceChange",
        "priceChangePercentage",
        "open",
        "high",
        "low",
        "close",
        "average",
        "totalMatch",
        "totalMatchValue",
        "totalForeignBuy",
        "totalForeignBuyValue",
        "totalForeignSell",
        "totalForeignSellValue",
        "remainForeignRoom",
        "totalForeignRoom",
        "totalDeal",
        "totalDealValue"
    ]

    ohlcv = to_numeric_columns(
        ohlcv,
        ohlcv_numeric
    )

    summary = to_numeric_columns(
        summary,
        summary_numeric
    )


    # --------------------------------------------------------
    # 5. GHEP SUMMARY VOI OHLCV
    # SUMMARY LA BANG DU LIEU CHINH
    # --------------------------------------------------------

    print("\nDang ghep SUMMARY va OHLCV...")

    df = summary.merge(
        ohlcv[
            keys + [
                "open",
                "high",
                "low",
                "close",
                "volume",
                "value"
            ]
        ],
        on=keys,
        how="left",
        suffixes=("_summary", "_ohlcv"),
        validate="one_to_one"
    )

    # Chi giu cac ma co trong danh muc co phieu thuong.
    df = df.merge(
        securities[
            ["symbol", "board"]
        ].assign(is_stock=True),
        on=["symbol", "board"],
        how="inner",
        validate="many_to_one"
    )

    print(
        "So dong sau khi ghep va loc co phieu:",
        f"{len(df):,}"
    )


    # --------------------------------------------------------
    # 6. DOI CHIEU totalMatch VA volume
    # --------------------------------------------------------

    print("\nDang doi chieu totalMatch va volume...")

    df["totalMatch"] = pd.to_numeric(
        df["totalMatch"],
        errors="coerce"
    )

    df["volume"] = pd.to_numeric(
        df["volume"],
        errors="coerce"
    )

    both_volume_available = (
        df["totalMatch"].notna()
        & df["volume"].notna()
    )

    # So sanh chinh xac hai gia tri.
    # Khong tu dong thay totalMatch bang volume.
    df["volume_crosscheck_available"] = (
        both_volume_available
    )

    df["volume_matches_totalMatch"] = (
        both_volume_available
        & df["totalMatch"].eq(df["volume"])
    )

    df["volume_crosscheck_difference"] = (
        df["totalMatch"] - df["volume"]
    )

    df["volume_reconciliation_status"] = np.select(
        [
            ~both_volume_available,
            df["volume_matches_totalMatch"]
        ],
        [
            "MISSING",
            "MATCH"
        ],
        default="MISMATCH"
    )

    volume_crosscheck_summary = (
        df.groupby("board", dropna=False)
        .agg(
            total_rows=("symbol", "size"),
            both_available=(
                "volume_crosscheck_available",
                "sum"
            ),
            exact_matches=(
                "volume_matches_totalMatch",
                "sum"
            ),
        )
        .reset_index()
    )

    volume_crosscheck_summary["mismatches"] = (
        volume_crosscheck_summary["both_available"]
        - volume_crosscheck_summary["exact_matches"]
    )

    volume_crosscheck_summary["missing"] = (
        volume_crosscheck_summary["total_rows"]
        - volume_crosscheck_summary["both_available"]
    )

    print("\nKET QUA DOI CHIEU totalMatch VA volume:")

    print(
        volume_crosscheck_summary.to_string(
            index=False
        )
    )

    # Luu y:
    # totalMatch van la nguon khoi luong chinh.
    # volume chi duoc dung de doi chieu chat luong.


    # --------------------------------------------------------
    # 7. GHEP CO VAO KIEM TRA CHAT LUONG GIA
    # --------------------------------------------------------

    recon_columns = [
        "symbol",
        "tradingDate",
        "board",
        "clean_close_return_pct",
        "price_adjustment_suspect",
        "price_scale_suspect",
        "previous_session_scale_suspect",
        "invalid_return_due_scale"
    ]

    if RECON_FILE.exists():

        print(
            "\nDang doc va ghep price_reconciliation.csv..."
        )

        recon = pd.read_csv(
            RECON_FILE,
            usecols=lambda c: c in recon_columns,
            low_memory=False
        )

        recon = normalize_keys(recon)

        available_recon = [
            col for col in recon_columns
            if col in recon.columns
        ]

        recon = recon[available_recon].copy()

        check_duplicates(
            recon,
            "PRICE RECONCILIATION",
            keys
        )

        df = df.merge(
            recon,
            on=keys,
            how="left",
            validate="one_to_one"
        )

    else:

        print(
            "CANH BAO: Khong co price_reconciliation.csv."
        )

        df["clean_close_return_pct"] = np.nan

        for col in [
            "price_adjustment_suspect",
            "price_scale_suspect",
            "previous_session_scale_suspect",
            "invalid_return_due_scale"
        ]:
            df[col] = False


    # --------------------------------------------------------
    # 8. TAO CAC CO CHAT LUONG DU LIEU
    # --------------------------------------------------------

    flag_columns = [
        "price_adjustment_suspect",
        "price_scale_suspect",
        "previous_session_scale_suspect",
        "invalid_return_due_scale"
    ]

    for col in flag_columns:

        if col not in df.columns:
            df[col] = False

        else:
            df[col] = to_bool(
                df[col]
            ).fillna(False)

    # Chi loai tin hieu gia neu co nghi ngo sai thang do.
    # price_adjustment_suspect khong tu dong loai du lieu.
    price_scale_invalid = (
        df["price_scale_suspect"]
        | df["previous_session_scale_suspect"]
        | df["invalid_return_due_scale"]
    )


    # --------------------------------------------------------
    # 9. TINH LOI SUAT CO PHIEU
    # --------------------------------------------------------

    # Nguon loi suat chinh la priceChangePercentage cua SSI.
    # Khong thay the bang close-to-close return.

    official_return = pd.to_numeric(
        df["priceChangePercentage"],
        errors="coerce"
    )

    df["stock_return"] = official_return

    df["stock_return_source"] = np.where(
        official_return.notna(),
        "SSI_priceChangePercentage",
        "missing_official_return"
    )

    # Loai khoi tin hieu gia neu nghi ngo sai thang do.
    df.loc[
        price_scale_invalid,
        "stock_return"
    ] = np.nan

    df.loc[
        price_scale_invalid,
        "stock_return_source"
    ] = "excluded_price_quality"

    # Don vi stock_return: phan tram (%), khong phai so thap phan.


    # --------------------------------------------------------
    # 10. KIEM TRA KHOI LUONG VA GIA TRI GIAO DICH
    # --------------------------------------------------------

    df["totalMatchValue"] = pd.to_numeric(
        df["totalMatchValue"],
        errors="coerce"
    )

    # totalMatch la nguon khoi luong chinh.
    df["volume_valid"] = (
        df["totalMatch"].notna()
        & (df["totalMatch"] >= 0)
    )

    df["value_valid"] = (
        df["totalMatchValue"].notna()
        & (df["totalMatchValue"] >= 0)
    )

    df["price_valid"] = (
        df["stock_return"].notna()
    )

    # Log(1+x) giam anh huong cua cac gia tri qua lon.
    df["log_volume"] = np.where(
        df["volume_valid"],
        np.log1p(
            df["totalMatch"].clip(lower=0)
        ),
        np.nan
    )

    df["log_value"] = np.where(
        df["value_valid"],
        np.log1p(
            df["totalMatchValue"].clip(lower=0)
        ),
        np.nan
    )


    # --------------------------------------------------------
    # 11. TINH LOI SUAT TRUNG VI THI TRUONG
    # --------------------------------------------------------

    print(
        "\nDang tinh loi suat dieu chinh theo thi truong..."
    )

    df["market_median_return"] = (
        df.groupby("tradingDate")["stock_return"]
        .transform("median")
    )

    df["board_median_return"] = (
        df.groupby(
            ["tradingDate", "board"]
        )["stock_return"]
        .transform("median")
    )

    df["adjusted_return"] = (
        df["stock_return"]
        - df["market_median_return"]
    )

    df["board_adjusted_return"] = (
        df["stock_return"]
        - df["board_median_return"]
    )


    # --------------------------------------------------------
    # 12. DEM SO NHOM DU LIEU HOP LE
    # --------------------------------------------------------

    # NHOM 1: TIN HIEU GIA
    # NHOM 2: HOAT DONG GIAO DICH (VOLUME HOAC VALUE)
    #
    # Volume va value khong duoc tinh thanh hai nhom rieng.

    df["activity_valid"] = (
        df["volume_valid"]
        | df["value_valid"]
    )

    df["valid_groups"] = (
        df["price_valid"].astype(int)
        + df["activity_valid"].astype(int)
    )

    df["eligible_for_model"] = (
        df["valid_groups"] >= 2
    )


    # --------------------------------------------------------
    # 13. GAN NHAN CHAT LUONG DU LIEU
    # --------------------------------------------------------

    df["data_quality_flag"] = "OK"

    df.loc[
        df["valid_groups"] < 2,
        "data_quality_flag"
    ] = "INSUFFICIENT_DATA"

    # Day la co can doi chieu loi suat,
    # khong phai ket luan chac chan co dieu chinh gia.
    df.loc[
        df["price_adjustment_suspect"],
        "data_quality_flag"
    ] = "RETURN_RECONCILIATION_REVIEW"

    # Neu co nghi ngo sai thang do thi uu tien nhan nay.
    df.loc[
        price_scale_invalid,
        "data_quality_flag"
    ] = "INVALID_PRICE_SCALE"


    # --------------------------------------------------------
    # 14. SAP XEP VA XUAT DU LIEU
    # --------------------------------------------------------

    df = df.sort_values(
        ["symbol", "tradingDate"]
    ).reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


    # --------------------------------------------------------
    # 15. BAO CAO CHAT LUONG DU LIEU
    # --------------------------------------------------------

    quality = (
        df.groupby("board", dropna=False)
        .agg(
            total_rows=("symbol", "size"),
            unique_symbols=("symbol", "nunique"),

            valid_price=("price_valid", "sum"),
            valid_volume=("volume_valid", "sum"),
            valid_value=("value_valid", "sum"),

            valid_activity=("activity_valid", "sum"),
            valid_groups_2=("eligible_for_model", "sum"),

            volume_crosscheck_available=(
                "volume_crosscheck_available",
                "sum"
            ),

            volume_crosscheck_matches=(
                "volume_matches_totalMatch",
                "sum"
            ),

            volume_crosscheck_mismatches=(
                "volume_reconciliation_status",
                lambda s: int((s == "MISMATCH").sum())
            ),

            volume_crosscheck_missing=(
                "volume_reconciliation_status",
                lambda s: int((s == "MISSING").sum())
            ),

            price_adjustment_suspect=(
                "price_adjustment_suspect",
                "sum"
            ),

            invalid_price_scale=(
                "price_scale_suspect",
                "sum"
            )
        )
        .reset_index()
    )

    quality.to_csv(
        QUALITY_FILE,
        index=False,
        encoding="utf-8-sig"
    )


    # --------------------------------------------------------
    # 16. IN KET QUA
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("KET QUA CHUAN HOA DU LIEU")
    print("=" * 70)

    print(f"Tong so dong: {len(df):,}")

    print(
        f"So ma co phieu: {df['symbol'].nunique():,}"
    )

    if not df.empty:
        print(
            "Thoi gian:",
            df["tradingDate"].min().date(),
            "den",
            df["tradingDate"].max().date()
        )

    print("\nSO DONG HOP LE:")

    print(
        f"Gia: {df['price_valid'].sum():,}"
    )

    print(
        f"Khoi luong totalMatch: "
        f"{df['volume_valid'].sum():,}"
    )

    print(
        f"Gia tri totalMatchValue: "
        f"{df['value_valid'].sum():,}"
    )

    print(
        f"Hoat dong giao dich hop le: "
        f"{df['activity_valid'].sum():,}"
    )

    print(
        f"Du ca 2 nhom: "
        f"{df['eligible_for_model'].sum():,}"
    )

    print("\nDOI CHIEU totalMatch VA volume:")

    print(
        "So dong doi chieu duoc:",
        f"{df['volume_crosscheck_available'].sum():,}"
    )

    print(
        "So dong trung khop:",
        f"{df['volume_matches_totalMatch'].sum():,}"
    )

    print(
        "So dong khac nhau:",
        f"{(df['volume_reconciliation_status'] == 'MISMATCH').sum():,}"
    )

    print(
        "So dong thieu mot trong hai nguon:",
        f"{(df['volume_reconciliation_status'] == 'MISSING').sum():,}"
    )

    print("\nNGUON LOI SUAT:")

    print(
        df["stock_return_source"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nCHAT LUONG TIN HIEU GIA:")

    print(
        "Thieu SSI priceChangePercentage:",
        df["priceChangePercentage"].isna().sum()
    )

    print(
        "Can doi chieu loi suat:",
        df["price_adjustment_suspect"].sum()
    )

    print(
        "Bi loai do nghi ngo sai ty le:",
        price_scale_invalid.sum()
    )

    print("\nPHAN BO THEO SAN:")

    print(
        quality.to_string(index=False)
    )

    print("\nFILE DA TAO:")
    print(OUTPUT_FILE)
    print(QUALITY_FILE)

    print(
        "\nHOAN THANH BUOC CHUAN HOA DU LIEU."
    )


if __name__ == "__main__":
    main()
