import pandas as pd
from pathlib import Path

INPUT = Path(
    "data_processed/csv/analysis_3sessions_trades.csv"
)

OUTPUT = Path(
    "data_processed/csv/analysis_3sessions_total_volume_diagnostic.csv"
)

df = pd.read_csv(INPUT, low_memory=False)

df["parsed_time"] = pd.to_datetime(
    df["trading_time"], errors="coerce"
)

for col in ["price", "quantity", "total_volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=[
        "symbol", "parsed_time",
        "quantity", "total_volume"
    ]
).copy()

df["analysis_date"] = (
    df["parsed_time"].dt.strftime("%Y-%m-%d")
)

# Giữ thứ tự bản tin ban đầu khi cùng thời điểm
df["_original_order"] = range(len(df))

df = df.sort_values(
    ["analysis_date", "symbol", "parsed_time",
     "_original_order"],
    kind="mergesort"
)

# Chênh lệch Total Volume giữa hai bản tin liên tiếp
grouped = df.groupby(
    ["analysis_date", "symbol"],
    sort=False
)

df["previous_total_volume"] = grouped[
    "total_volume"
].shift(1)

df["volume_change"] = (
    df["total_volume"] - df["previous_total_volume"]
)

df["quantity_difference"] = (
    df["volume_change"] - df["quantity"]
)

df["check_status"] = "MATCH"

df.loc[
    df["previous_total_volume"].isna(),
    "check_status"
] = "FIRST_MESSAGE"

df.loc[
    df["volume_change"] == 0,
    "check_status"
] = "NO_CHANGE"

df.loc[
    df["volume_change"] < 0,
    "check_status"
] = "DECREASE"

df.loc[
    (df["volume_change"] > 0)
    & (df["volume_change"] != df["quantity"]),
    "check_status"
] = "MISMATCH"

# =========================================================
# DAILY SUMMARY
# =========================================================

summary = (
    df[df["check_status"] != "FIRST_MESSAGE"]
    .groupby(["analysis_date", "check_status"])
    .size()
    .unstack(fill_value=0)
)

print("\n===== KIỂM TRA TỪNG BẢN TIN =====")
print(summary.to_string())

print("\n===== TỶ LỆ KHỚP =====")

for date, group in df.groupby("analysis_date"):

    valid = group[
        group["check_status"] != "FIRST_MESSAGE"
    ]

    if len(valid) == 0:
        continue

    match = (valid["check_status"] == "MATCH").sum()

    print(
        date,
        "| Số bản tin kiểm tra:", len(valid),
        "| Khớp:", match,
        "| Tỷ lệ:", round(match / len(valid) * 100, 2), "%"
    )

# =========================================================
# EXAMPLES OF MISMATCHES
# =========================================================

mismatch = df[
    df["check_status"].isin(
        ["NO_CHANGE", "MISMATCH", "DECREASE"]
    )
].copy()

print("\n===== 20 BẢN TIN SAI LỆCH ĐẦU TIÊN =====")

columns = [
    "analysis_date",
    "symbol",
    "trading_time",
    "quantity",
    "previous_total_volume",
    "total_volume",
    "volume_change",
    "quantity_difference",
    "check_status",
]

if len(mismatch) > 0:
    print(
        mismatch[columns]
        .head(20)
        .to_string(index=False)
    )
else:
    print("Không phát hiện sai lệch.")

mismatch[columns].to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu báo cáo:", OUTPUT)

