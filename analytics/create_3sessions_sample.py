import pandas as pd
from pathlib import Path

# =========================================================
# 1. PATHS
# =========================================================

BASE = Path("data_processed/csv")

TRADE_INPUT = BASE / "replay_trades.csv"
QUOTE_INPUT = BASE / "replay_quotes.csv"

TRADE_OUTPUT = BASE / "analysis_3sessions_trades.csv"
QUOTE_OUTPUT = BASE / "analysis_3sessions_quotes.csv"

SUMMARY_OUTPUT = BASE / "analysis_3sessions_summary.csv"

# =========================================================
# 2. ANALYSIS WINDOW
# =========================================================

TARGET_DATES = {
    "2026-11-25",
    "2026-11-26",
    "2026-11-27",
}

START_TIME = "09:45:00"
END_TIME = "11:00:00"

# =========================================================
# 3. FILTER FUNCTION
# =========================================================

def filter_analysis_window(input_path, output_path, data_name):

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)

    if "trading_time" not in df.columns:
        raise ValueError(f"{data_name}: thiếu cột trading_time")

    # Parse thời gian
    parsed_time = pd.to_datetime(
        df["trading_time"],
        errors="coerce"
    )

    invalid_time = parsed_time.isna().sum()

    # Lọc ngày và giờ
    date_text = parsed_time.dt.strftime("%Y-%m-%d")
    time_text = parsed_time.dt.strftime("%H:%M:%S")

    mask = (
        date_text.isin(TARGET_DATES)
        & (time_text >= START_TIME)
        & (time_text <= END_TIME)
    )

    result = df.loc[mask].copy()

    # Ghi file riêng, không ghi đè dữ liệu Replay
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n{'=' * 55}")
    print(f"{data_name}")
    print(f"{'=' * 55}")
    print("Tổng số dòng Replay:", len(df))
    print("Thời gian không đọc được:", invalid_time)
    print("Số dòng trong mẫu phân tích:", len(result))
    print("Số mã cổ phiếu:", result["symbol"].nunique())

    if len(result) > 0:
        print("\nSố dòng theo ngày:")
        print(
            result.assign(
                analysis_date=pd.to_datetime(
                    result["trading_time"]
                ).dt.strftime("%Y-%m-%d")
            )
            .groupby("analysis_date")
            .size()
            .to_string()
        )

        print("\nKhoảng thời gian thực tế:")
        print("Bắt đầu:", result["trading_time"].min())
        print("Kết thúc:", result["trading_time"].max())

    print("\nĐã lưu:", output_path)

    return result


# =========================================================
# 4. FILTER TRADE AND QUOTE
# =========================================================

trades = filter_analysis_window(
    TRADE_INPUT,
    TRADE_OUTPUT,
    "TRADE"
)

quotes = filter_analysis_window(
    QUOTE_INPUT,
    QUOTE_OUTPUT,
    "QUOTE"
)

# =========================================================
# 5. CREATE DAILY SUMMARY
# =========================================================

summary_rows = []

for data_name, df in [
    ("TRADE", trades),
    ("QUOTE", quotes),
]:

    if len(df) == 0:
        continue

    temp = df.copy()

    temp["analysis_date"] = pd.to_datetime(
        temp["trading_time"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    daily = (
        temp.groupby("analysis_date")
        .agg(
            message_count=("symbol", "size"),
            symbol_count=("symbol", "nunique"),
        )
        .reset_index()
    )

    daily["data_type"] = data_name

    summary_rows.append(daily)

if summary_rows:
    summary = pd.concat(
        summary_rows,
        ignore_index=True
    )

    summary = summary[
        [
            "analysis_date",
            "data_type",
            "message_count",
            "symbol_count",
        ]
    ]

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("TỔNG HỢP MẪU PHÂN TÍCH")
    print("=" * 55)
    print(summary.to_string(index=False))
    print("\nĐã lưu:", SUMMARY_OUTPUT)

else:
    print("\nKhông có dữ liệu trong khung phân tích.")


