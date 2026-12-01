
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SMART STOCK ALERT
# DAILY ANOMALY DETECTOR
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data_processed" / "csv"

INPUT_FILE = DATA_DIR / "daily_stock_data.csv"
OUTPUT_FILE = DATA_DIR / "daily_anomaly_results.csv"
MARKET_OUTPUT_FILE = DATA_DIR / "daily_market_anomaly_summary.csv"


# ============================================================
# 1. THAM SO MO HINH - CO DINH TRUOC KHI BACKTEST
# ============================================================

WINDOW = 60
MIN_HISTORY = 40
MZ_THRESHOLD = 3.5
MZ_CONSTANT = 0.6745

FEATURES = {
    "adjusted_return": "price",
    "log_volume": "volume",
    "log_value": "value"
}

TRAIN_END_DATE = pd.Timestamp("2026-04-08")

MARKET_VOLATILITY_QUANTILE = 0.95


# ============================================================
# 2. DOC VA KIEM TRA DU LIEU
# ============================================================

def read_input():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay file dau vao: {INPUT_FILE}"
        )

    print("Dang doc daily_stock_data.csv...")

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    required_columns = [
        "symbol",
        "board",
        "tradingDate",
        "stock_return",
        "adjusted_return",
        "log_volume",
        "log_value",
        "valid_groups",
        "eligible_for_model"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Thieu cot bat buoc: {missing}"
        )

    # Chuan hoa ma co phieu va san giao dich.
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
        errors="coerce"
    )

    # Chuyen cac cot so ve dang numeric.
    numeric_columns = [
        "stock_return",
        "adjusted_return",
        "log_volume",
        "log_value",
        "valid_groups"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        df[col] = df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Chuan hoa bien eligible_for_model.
    df["eligible_for_model"] = (
        df["eligible_for_model"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )

    # Loai cac dong khong co khoa nhan dien.
    df = df.dropna(
        subset=[
            "symbol",
            "board",
            "tradingDate"
        ]
    ).copy()

    # Kiem tra khoa duy nhat.
    duplicate_count = df.duplicated(
        ["board", "symbol", "tradingDate"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Phat hien {duplicate_count:,} khoa trung "
            "(board, symbol, tradingDate)."
        )

    df = df.sort_values(
        ["board", "symbol", "tradingDate"]
    ).reset_index(drop=True)

    # Kiem tra valid_groups.
    invalid_valid_groups = (
        df["valid_groups"].notna()
        & ~df["valid_groups"].isin([0, 1, 2])
    )

    if invalid_valid_groups.any():
        raise ValueError(
            "valid_groups co gia tri ngoai pham vi 0-2."
        )

    print(f"So dong du lieu: {len(df):,}")
    print(f"So ma co phieu: {df['symbol'].nunique():,}")
    print(f"So san: {df['board'].nunique():,}")

    print("\nPHAN BO VALID_GROUPS:")

    print(
        df["valid_groups"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print(
        "\nSo dong thieu valid_groups:",
        f"{df['valid_groups'].isna().sum():,}"
    )

    print(
        "\nSo dong eligible_for_model:",
        f"{df['eligible_for_model'].sum():,}"
    )

    print(
        "So dong khong eligible_for_model:",
        f"{(~df['eligible_for_model']).sum():,}"
    )

    return df


# ============================================================
# 3. TINH MEDIAN VA MAD TU CAC QUAN SAT TRUOC
# ============================================================

def calculate_rolling_statistics(series):
    """
    Chi su dung toi da 60 quan sat truoc ngay hien tai.

    Khong dua quan sat hien tai vao lich su.

    MIN_HISTORY = 40 quan sat hop le.

    Median va MAD duoc tinh tren cung tap quan sat.
    """

    history = series.shift(1)

    rolling_median = history.rolling(
        window=WINDOW,
        min_periods=MIN_HISTORY
    ).median()

    rolling_mad = history.rolling(
        window=WINDOW,
        min_periods=MIN_HISTORY
    ).apply(
        lambda x: np.nanmedian(
            np.abs(x - np.nanmedian(x))
        ),
        raw=True
    )

    return rolling_median, rolling_mad


def calculate_modified_zscore(df, feature, prefix):

    print(
        f"Dang tinh Modified Z-score: {feature}..."
    )

    median_col = f"{prefix}_rolling_median"
    mad_col = f"{prefix}_rolling_mad"
    mz_col = f"mz_{prefix}"

    grouped = df.groupby(
        ["board", "symbol"],
        sort=False
    )[feature]

    median_statistics = grouped.transform(
        lambda s: calculate_rolling_statistics(s)[0]
    )

    mad_statistics = grouped.transform(
        lambda s: calculate_rolling_statistics(s)[1]
    )

    df[median_col] = median_statistics
    df[mad_col] = mad_statistics

    # Chi tinh MZ khi MAD hop le va lon hon 0.
    valid_scale = (
        df[mad_col].notna()
        & (df[mad_col] > 0)
        & df[feature].notna()
        & df[median_col].notna()
    )

    df[mz_col] = np.nan

    df.loc[valid_scale, mz_col] = (
        MZ_CONSTANT
        * (
            df.loc[valid_scale, feature]
            - df.loc[valid_scale, median_col]
        )
        / df.loc[valid_scale, mad_col]
    )

    # MAD = 0: khong tinh Modified Z-score.
    return df


# ============================================================
# 4. XAC DINH TIN HIEU BAT THUONG
# ============================================================

def detect_anomalies(df):

    # Tao co bat thuong rieng cho tung chi bao.
    for prefix in FEATURES.values():

        mz_col = f"mz_{prefix}"
        anomaly_col = f"{prefix}_anomaly"

        df[anomaly_col] = (
            df[mz_col].abs() >= MZ_THRESHOLD
        ).fillna(False)

    # --------------------------------------------------------
    # NHOM 1: GIA
    # --------------------------------------------------------

    df["price_scorable"] = (
        df["mz_price"].notna()
    )

    df["price_anomaly"] = (
        df["price_scorable"]
        & (df["mz_price"].abs() >= MZ_THRESHOLD)
    )

    # --------------------------------------------------------
    # NHOM 2: HOAT DONG GIAO DICH
    # Volume OR Value
    # --------------------------------------------------------

    df["trading_activity_scorable"] = (
        df["mz_volume"].notna()
        | df["mz_value"].notna()
    )

    df["trading_activity_anomaly"] = (
        df["volume_anomaly"]
        | df["value_anomaly"]
    )

    return df


# ============================================================
# 5. PHAN LOAI MUC DO CANH BAO
# ============================================================

def classify_alert_level(df):

    # Hai nhom tin hieu doc lap:
    # 1. Price
    # 2. Trading activity

    # So nhom thuc su tinh duoc Modified Z-score.
    df["scorable_groups"] = (
        df["price_scorable"].astype(int)
        + df["trading_activity_scorable"].astype(int)
    )

    # So nhom co tin hieu bat thuong.
    df["anomaly_count"] = (
        df["price_anomaly"].astype(int)
        + df["trading_activity_anomaly"].astype(int)
    )

    # Dieu kien du du lieu de phan loai.
    insufficient = (
        df["valid_groups"].isna()
        | (df["valid_groups"] < 2)
        | (df["scorable_groups"] < 2)
        | (~df["eligible_for_model"])
    )

    # Mac dinh la khong co canh bao.
    df["alert_level"] = "KHONG_CO_CANH_BAO"

    # Khong du du lieu: khong duoc ket luan khong co bat thuong.
    df.loc[
        insufficient,
        "alert_level"
    ] = "THIEU_DU_LIEU"

    # Du hai nhom cham diem, co mot nhom bat thuong.
    df.loc[
        (~insufficient)
        & (df["anomaly_count"] == 1),
        "alert_level"
    ] = "THEO_DOI"

    # Du hai nhom cham diem, ca hai nhom bat thuong.
    df.loc[
        (~insufficient)
        & (df["anomaly_count"] == 2),
        "alert_level"
    ] = "CANH_BAO"

    # Kiem tra logic phan loai.
    if df.loc[
        insufficient,
        "alert_level"
    ].ne("THIEU_DU_LIEU").any():

        raise AssertionError(
            "Loi phan loai: dong thieu du lieu "
            "khong duoc gan THIEU_DU_LIEU."
        )

    return df


# ============================================================
# 6. TINH BIEN DONG DIEN RONG CUA THI TRUONG
# ============================================================

def calculate_market_volatility_threshold(df):

    print(
        "\nDang tinh nguong bien dong dien rong "
        "tu tap huan luyen..."
    )

    # Trung vi tri tuyet doi loi suat cac co phieu moi ngay.
    # Day la chi bao proxy, khong phai loi suat VN-Index.

    daily_volatility = (
        df.groupby("tradingDate")["stock_return"]
        .apply(
            lambda x: x.abs().median()
        )
        .rename("market_median_abs_return_pct")
        .reset_index()
    )

    # Chi dung tap huan luyen de xac dinh nguong.
    train_values = daily_volatility.loc[
        daily_volatility["tradingDate"] <= TRAIN_END_DATE,
        "market_median_abs_return_pct"
    ].dropna()

    if len(train_values) == 0:
        raise ValueError(
            "Khong co du lieu bien dong thi truong "
            "trong tap huan luyen."
        )

    threshold = float(
        train_values.quantile(
            MARKET_VOLATILITY_QUANTILE
        )
    )

    print(
        "Ngay ket thuc tap huan luyen:",
        TRAIN_END_DATE.date()
    )

    print(
        "So ngay huan luyen co du lieu:",
        f"{len(train_values):,}"
    )

    print(
        f"Nguong Q{int(MARKET_VOLATILITY_QUANTILE * 100)}:",
        f"{threshold:.6f}%"
    )

    daily_volatility["market_volatility_threshold"] = threshold

    daily_volatility["broad_market_volatility_day"] = (
        daily_volatility["market_median_abs_return_pct"]
        > threshold
    )

    return daily_volatility, threshold


# ============================================================
# 7. THONG KE BAT THUONG TREN TOAN THI TRUONG
# ============================================================

def create_market_summary(df, market_volatility):

    market = (
        df.groupby("tradingDate")
        .agg(
            total_stocks=(
                "symbol",
                "nunique"
            ),

            valid_data_stocks=(
                "eligible_for_model",
                "sum"
            ),

            price_scorable_stocks=(
                "price_scorable",
                "sum"
            ),

            price_anomaly_count=(
                "price_anomaly",
                "sum"
            ),

            activity_scorable_stocks=(
                "trading_activity_scorable",
                "sum"
            ),

            activity_anomaly_count=(
                "trading_activity_anomaly",
                "sum"
            ),

            volume_anomaly_count=(
                "volume_anomaly",
                "sum"
            ),

            value_anomaly_count=(
                "value_anomaly",
                "sum"
            ),

            total_alerts=(
                "alert_level",
                lambda x: x.isin([
                    "THEO_DOI",
                    "CANH_BAO"
                ]).sum()
            ),

            watch_count=(
                "alert_level",
                lambda x: (x == "THEO_DOI").sum()
            ),

            warning_count=(
                "alert_level",
                lambda x: (x == "CANH_BAO").sum()
            ),

            insufficient_data_count=(
                "alert_level",
                lambda x: (x == "THIEU_DU_LIEU").sum()
            ),

            no_alert_count=(
                "alert_level",
                lambda x: (x == "KHONG_CO_CANH_BAO").sum()
            )
        )
        .reset_index()
    )

    # Ty le bat thuong tren so ma thuc su cham diem duoc.
    market["price_anomaly_pct"] = np.where(
        market["price_scorable_stocks"] > 0,
        (
            market["price_anomaly_count"]
            / market["price_scorable_stocks"]
            * 100
        ),
        np.nan
    )

    market["activity_anomaly_pct"] = np.where(
        market["activity_scorable_stocks"] > 0,
        (
            market["activity_anomaly_count"]
            / market["activity_scorable_stocks"]
            * 100
        ),
        np.nan
    )

    market = market.merge(
        market_volatility,
        on="tradingDate",
        how="left",
        validate="one_to_one"
    )

    percentage_columns = [
        "price_anomaly_pct",
        "activity_anomaly_pct",
        "market_median_abs_return_pct",
        "market_volatility_threshold"
    ]

    market[percentage_columns] = (
        market[percentage_columns].round(4)
    )

    return market


# ============================================================
# 8. BAO CAO KIEM TRA TINH NHAT QUAN
# ============================================================

def print_quality_checks(df):

    print("\n" + "=" * 70)
    print("KIEM TRA TINH NHAT QUAN MO HINH")
    print("=" * 70)

    print("\nSO NHOM DU LIEU HOP LE:")

    print(
        df["valid_groups"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nSO NHOM CO THE CHAM DIEM:")

    print(
        df["scorable_groups"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nDOI CHIEU VALID_GROUPS VA SCORABLE_GROUPS:")

    cross_tab = pd.crosstab(
        df["valid_groups"],
        df["scorable_groups"],
        dropna=False,
        margins=True
    )

    print(cross_tab.to_string())

    print("\nKIEM TRA DIEU KIEN CANH BAO:")

    insufficient = (
        df["valid_groups"].isna()
        | (df["valid_groups"] < 2)
        | (df["scorable_groups"] < 2)
        | (~df["eligible_for_model"])
    )

    inconsistent_count = (
        (
            insufficient
            & (df["alert_level"] != "THIEU_DU_LIEU")
        )
        |
        (
            (~insufficient)
            & (df["alert_level"] == "THIEU_DU_LIEU")
        )
    ).sum()

    print(
        "So dong phan loai khong nhat quan:",
        f"{inconsistent_count:,}"
    )

    if inconsistent_count > 0:
        raise AssertionError(
            "Phat hien dong du lieu phan loai canh bao "
            "khong nhat quan."
        )

    print(
        "KET QUA: Logic phan loai nhat quan."
    )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SMART STOCK ALERT - DAILY ANOMALY DETECTOR")
    print("=" * 70)

    print("\nTHAM SO MO HINH:")
    print("WINDOW:", WINDOW)
    print("MIN_HISTORY:", MIN_HISTORY)
    print("MZ_THRESHOLD:", MZ_THRESHOLD)
    print("MZ_CONSTANT:", MZ_CONSTANT)

    # --------------------------------------------------------
    # DOC DU LIEU DA CHUAN BI
    # --------------------------------------------------------

    df = read_input()

    # --------------------------------------------------------
    # TINH MODIFIED Z-SCORE CHO BA CHI BAO
    # --------------------------------------------------------

    for feature, prefix in FEATURES.items():

        df = calculate_modified_zscore(
            df,
            feature,
            prefix
        )

    # --------------------------------------------------------
    # XAC DINH BAT THUONG
    # --------------------------------------------------------

    df = detect_anomalies(df)

    # --------------------------------------------------------
    # PHAN LOAI CANH BAO
    # --------------------------------------------------------

    df = classify_alert_level(df)

    # --------------------------------------------------------
    # TINH BIEN DONG DIEN RONG
    # --------------------------------------------------------

    market_volatility, volatility_threshold = (
        calculate_market_volatility_threshold(df)
    )

    # --------------------------------------------------------
    # TAO THONG KE THI TRUONG
    # --------------------------------------------------------

    market = create_market_summary(
        df,
        market_volatility
    )

    # --------------------------------------------------------
    # THEM THONG KE THI TRUONG VAO TUNG DONG
    # --------------------------------------------------------

    market_columns = [
        "tradingDate",
        "price_anomaly_count",
        "price_scorable_stocks",
        "price_anomaly_pct",
        "activity_anomaly_count",
        "activity_scorable_stocks",
        "activity_anomaly_pct",
        "market_median_abs_return_pct",
        "market_volatility_threshold",
        "broad_market_volatility_day"
    ]

    df = df.merge(
        market[market_columns],
        on="tradingDate",
        how="left",
        validate="many_to_one"
    )

    # --------------------------------------------------------
    # KIEM TRA CHAT LUONG PHAN LOAI
    # --------------------------------------------------------

    print_quality_checks(df)

    # --------------------------------------------------------
    # XUAT KET QUA
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    market.to_csv(
        MARKET_OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # BAO CAO KET QUA
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("KET QUA PHAT HIEN BAT THUONG")
    print("=" * 70)

    print(f"Tong so dong: {len(df):,}")

    print(
        f"So ma co phieu: {df['symbol'].nunique():,}"
    )

    print("\nPHAN BO MUC DO CANH BAO:")

    print(
        df["alert_level"]
        .value_counts()
        .to_string()
    )

    print("\nSO TIN HIEU BAT THUONG THEO CHI BAO:")

    for col in [
        "price_anomaly",
        "volume_anomaly",
        "value_anomaly"
    ]:

        print(
            f"{col}: {df[col].sum():,}"
        )

    print("\nSO NHOM BAT THUONG:")

    print(
        "Price:",
        f"{df['price_anomaly'].sum():,}"
    )

    print(
        "Trading activity:",
        f"{df['trading_activity_anomaly'].sum():,}"
    )

    print("\nBIEN DONG DIEN RONG:")

    print(
        "Nguong Q95 tap huan luyen:",
        f"{volatility_threshold:.6f}%"
    )

    print(
        "So ngay bien dong dien rong:",
        f"{market['broad_market_volatility_day'].sum():,}"
    )

    # --------------------------------------------------------
    # PHAN BO CANH BAO THEO SAN
    # --------------------------------------------------------

    print("\nPHAN BO CANH BAO THEO SAN:")

    board_summary = pd.crosstab(
        df["board"],
        df["alert_level"]
    )

    print(
        board_summary.to_string()
    )

    # --------------------------------------------------------
    # NGAY CO NHIEU BAT THUONG GIA
    # --------------------------------------------------------

    print("\nTHONG KE NGAY CO NHIEU BAT THUONG GIA:")

    print(
        market.sort_values(
            "price_anomaly_pct",
            ascending=False
        ).head(10).to_string(index=False)
    )

    # --------------------------------------------------------
    # CAC NGAY BIEN DONG DIEN RONG
    # --------------------------------------------------------

    print("\nCAC NGAY BIEN DONG DIEN RONG:")

    broad_market_days = market.loc[
        market["broad_market_volatility_day"],
        [
            "tradingDate",
            "market_median_abs_return_pct",
            "market_volatility_threshold",
            "price_anomaly_pct",
            "total_alerts"
        ]
    ]

    if broad_market_days.empty:

        print(
            "Khong co ngay nao vuot nguong Q95."
        )

    else:

        print(
            broad_market_days.to_string(index=False)
        )

    # --------------------------------------------------------
    # FILE DA TAO
    # --------------------------------------------------------

    print("\nFILE DA TAO:")

    print(OUTPUT_FILE)
    print(MARKET_OUTPUT_FILE)

    print("\nHOAN THANH DAILY ANOMALY DETECTOR.")


if __name__ == "__main__":
    main()
