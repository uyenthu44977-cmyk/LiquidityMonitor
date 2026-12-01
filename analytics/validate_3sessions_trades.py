import pandas as pd
from pathlib import Path

# =========================================================
# 1. INPUT
# =========================================================

INPUT = Path(
    "data_processed/csv/analysis_3sessions_trades.csv"
)

df = pd.read_csv(INPUT, low_memory=False)

KEY = [
    "symbol",
    "trading_time",
    "price",
    "quantity",
    "total_volume",
]

required = KEY + ["side", "board"]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Thiếu cột: {missing}")

# =========================================================
# 2. PARSE AND SORT
# =========================================================

df["parsed_time"] = pd.to_datetime(
    df["trading_time"],
    errors="coerce"
)

df["analysis_date"] = (
    df["parsed_time"].dt.strftime("%Y-%m-%d")
)

for col in ["price", "quantity", "total_volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=["symbol", "parsed_time", "price",
            "quantity", "total_volume"]
)

df = df.sort_values(
    ["symbol", "analysis_date", "parsed_time"],
    kind="mergesort"
)

# =========================================================
# 3. CHECK DUPLICATE TRADE KEYS
# =========================================================

duplicate_mask = df.duplicated(
    subset=KEY,
    keep="first"
)

duplicate_count = int(duplicate_mask.sum())

# Giữ một bản ghi cho mỗi khóa để kiểm tra tiếp.
# Chỉ loại trùng trong bộ nhớ, không ghi đè file.
clean = df.drop_duplicates(
    subset=KEY,
    keep="first"
).copy()

print("\n" + "=" * 60)
print("1. KIỂM TRA TRÙNG LẶP TRADE")
print("=" * 60)

print("Số dòng ban đầu:", len(df))
print("Số khóa Trade trùng:", duplicate_count)
print("Số dòng sau khi loại trùng trong bộ nhớ:", len(clean))

print("\nSố khóa trùng theo ngày:")
print(
    df.loc[duplicate_mask]
    .groupby("analysis_date")
    .size()
    .to_string()
)

# =========================================================
# 4. CHECK TOTAL VOLUME BY SYMBOL AND DAY
# =========================================================

results = []

for (date, symbol), group in clean.groupby(
    ["analysis_date", "symbol"],
    sort=False
):

    group = group.sort_values(
        "parsed_time",
        kind="mergesort"
    )

    if len(group) < 2:
        continue

    first_total = group["total_volume"].iloc[0]
    last_total = group["total_volume"].iloc[-1]

    first_quantity = group["quantity"].iloc[0]
    sum_quantity = group["quantity"].sum()

    expected_volume = (
        last_total - first_total + first_quantity
    )

    difference = sum_quantity - expected_volume

    if abs(expected_volume) > 0:
        difference_pct = (
            abs(difference) / abs(expected_volume) * 100
        )
    else:
        difference_pct = (
            0.0 if sum_quantity == 0 else float("inf")
        )

    decreases = (
        group["total_volume"]
        .diff()
        .lt(0)
        .sum()
    )

    results.append({
        "analysis_date": date,
        "symbol": symbol,
        "messages": len(group),
        "first_total_volume": first_total,
        "last_total_volume": last_total,
        "sum_quantity": sum_quantity,
        "expected_volume": expected_volume,
        "difference": difference,
        "difference_pct": difference_pct,
        "total_volume_decreases": int(decreases),
    })

check = pd.DataFrame(results)

print("\n" + "=" * 60)
print("2. KIỂM TRA TOTAL VOLUME")
print("=" * 60)

if check.empty:
    print("Không đủ dữ liệu để kiểm tra.")
else:
    check["within_1pct"] = (
        check["difference_pct"] <= 1
    )

    daily = (
        check.groupby("analysis_date")
        .agg(
            symbol_days=("symbol", "count"),
            consistent_symbol_days=("within_1pct", "sum"),
            avg_difference_pct=("difference_pct", "mean"),
            median_difference_pct=("difference_pct", "median"),
            max_difference_pct=("difference_pct", "max"),
            total_volume_decreases=("total_volume_decreases", "sum"),
        )
        .reset_index()
    )

    daily["consistent_pct"] = (
        daily["consistent_symbol_days"]
        / daily["symbol_days"] * 100
    )

    print("\nKết quả theo ngày:")
    print(daily.to_string(index=False))

    print("\nTổng hợp toàn bộ mẫu:")
    print("Số nhóm mã-ngày được kiểm tra:", len(check))
    print(
        "Số nhóm sai lệch <= 1%:",
        int(check["within_1pct"].sum())
    )
    print(
        "Tỷ lệ nhóm sai lệch <= 1%:",
        round(check["within_1pct"].mean() * 100, 2),
        "%"
    )
    print(
        "Tổng số lần Total Volume giảm:",
        int(check["total_volume_decreases"].sum())
    )

    # Lưu báo cáo kiểm tra riêng
    output = Path(
        "data_processed/csv/analysis_3sessions_trade_volume_check.csv"
    )

    check.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nĐã lưu báo cáo:", output)

