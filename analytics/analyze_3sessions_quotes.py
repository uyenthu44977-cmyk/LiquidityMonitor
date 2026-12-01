
import pandas as pd
import numpy as np
from pathlib import Path

# =========================================================
# 1. PATH
# =========================================================

BASE = Path("data_processed/csv")

INPUT = BASE / "analysis_3sessions_quotes.csv"

OUTPUT_DETAIL = BASE / "analysis_3sessions_quote_quality.csv"
OUTPUT_DAILY = BASE / "analysis_3sessions_quote_summary.csv"

# =========================================================
# 2. LOAD DATA
# =========================================================

df = pd.read_csv(INPUT, low_memory=False)

print("Tổng số Quote:", len(df))
print("Các cột dữ liệu:")
print(df.columns.tolist())

# =========================================================
# 3. PARSE NUMERIC FIELDS
# =========================================================

price_cols = [
    f"{side}_prices"
    for side in ["bid", "ask"]
]

volume_cols = [
    f"{side}_volumes"
    for side in ["bid", "ask"]
]

def parse_level(value):
    """
    Chuyển dữ liệu level thành danh sách số.
    Hỗ trợ chuỗi JSON, chuỗi phân cách dấu phẩy
    và danh sách Python.
    """
    if isinstance(value, list):
        values = value

    elif isinstance(value, str):
        import json

        try:
            values = json.loads(value)
        except Exception:
            values = value.split(",")

    else:
        return []

    if not isinstance(values, (list, tuple)):
        return []

    result = []

    for item in values:
        try:
            number = float(item)
            result.append(number)
        except (TypeError, ValueError):
            result.append(np.nan)

    return result


for col in price_cols + volume_cols:
    if col not in df.columns:
        raise ValueError(
            f"Thiếu cột bắt buộc: {col}"
        )

    df[col + "_parsed"] = df[col].apply(parse_level)

# =========================================================
# 4. EXTRACT TOP 3 LEVELS
# =========================================================

for side in ["bid", "ask"]:
    for i in range(3):

        df[f"{side}_price_{i+1}"] = (
            df[side + "_prices_parsed"]
            .apply(lambda x: x[i] if len(x) > i else np.nan)
        )

        df[f"{side}_volume_{i+1}"] = (
            df[side + "_volumes_parsed"]
            .apply(lambda x: x[i] if len(x) > i else np.nan)
        )

# =========================================================
# 5. VALIDATE PRICE AND VOLUME LEVELS
# =========================================================

for side in ["bid", "ask"]:
    for i in range(1, 4):

        price_col = f"{side}_price_{i}"
        volume_col = f"{side}_volume_{i}"

        df[price_col] = pd.to_numeric(
            df[price_col], errors="coerce"
        )

        df[volume_col] = pd.to_numeric(
            df[volume_col], errors="coerce"
        )

        # Giá hợp lệ phải > 0
        df[f"{price_col}_valid"] = (
            df[price_col].notna()
            & (df[price_col] > 0)
        )

        # Khối lượng hợp lệ phải >= 0
        df[f"{volume_col}_valid"] = (
            df[volume_col].notna()
            & (df[volume_col] >= 0)
        )

# =========================================================
# 6. BEST BID / ASK
# =========================================================

bid_price_columns = [
    f"bid_price_{i}" for i in range(1, 4)
]

ask_price_columns = [
    f"ask_price_{i}" for i in range(1, 4)
]

df["best_bid"] = df[bid_price_columns].where(
    df[bid_price_columns] > 0
).max(axis=1)

df["best_ask"] = df[ask_price_columns].where(
    df[ask_price_columns] > 0
).min(axis=1)

df["has_bid"] = df["best_bid"].notna()
df["has_ask"] = df["best_ask"].notna()

# =========================================================
# 7. QUOTE QUALITY
# =========================================================

df["quote_quality"] = "EMPTY"

df.loc[
    df["has_bid"] & ~df["has_ask"],
    "quote_quality"
] = "BID_ONLY"

df.loc[
    ~df["has_bid"] & df["has_ask"],
    "quote_quality"
] = "ASK_ONLY"

df.loc[
    df["has_bid"] & df["has_ask"],
    "quote_quality"
] = "BOTH_SIDES"

# =========================================================
# 8. SPREAD AND RELATIVE SPREAD
# =========================================================

df["spread"] = np.nan
df["relative_spread_bps"] = np.nan

valid_two_sides = (
    df["has_bid"]
    & df["has_ask"]
    & (df["best_ask"] >= df["best_bid"])
)

df.loc[valid_two_sides, "spread"] = (
    df.loc[valid_two_sides, "best_ask"]
    - df.loc[valid_two_sides, "best_bid"]
)

mid_price = (
    df["best_ask"] + df["best_bid"]
) / 2

valid_mid = valid_two_sides & (mid_price > 0)

df.loc[valid_mid, "relative_spread_bps"] = (
    df.loc[valid_mid, "spread"]
    / mid_price[valid_mid]
    * 10000
)

# =========================================================
# 9. DEPTH TOP 3
# =========================================================

bid_volume_columns = [
    f"bid_volume_{i}" for i in range(1, 4)
]

ask_volume_columns = [
    f"ask_volume_{i}" for i in range(1, 4)
]

# Chỉ tính depth nếu có giá và khối lượng hợp lệ
for side in ["bid", "ask"]:

    depth_values = []

    for _, row in df.iterrows():

        total = 0
        valid = True

        for i in range(1, 4):

            price = row[f"{side}_price_{i}"]
            volume = row[f"{side}_volume_{i}"]

            if pd.notna(price) and price > 0:

                if pd.isna(volume) or volume < 0:
                    valid = False
                    break

                total += volume

        depth_values.append(
            total if valid else np.nan
        )

    df[f"{side}_depth_3"] = depth_values

# =========================================================
# 10. OBI TOP 3
# =========================================================

denominator = (
    df["bid_depth_3"] + df["ask_depth_3"]
)

valid_obi = (
    df["quote_quality"].eq("BOTH_SIDES")
    & df["bid_depth_3"].notna()
    & df["ask_depth_3"].notna()
    & (denominator > 0)
)

df["obi_3"] = np.nan

df.loc[valid_obi, "obi_3"] = (
    df.loc[valid_obi, "bid_depth_3"]
    - df.loc[valid_obi, "ask_depth_3"]
) / denominator[valid_obi]

# =========================================================
# 11. INVALID PRICE ORDER
# =========================================================

df["crossed_market"] = (
    df["has_bid"]
    & df["has_ask"]
    & (df["best_bid"] > df["best_ask"])
)

# =========================================================
# 12. DAILY SUMMARY
# =========================================================

if "trading_time" not in df.columns:
    raise ValueError("Không tìm thấy cột trading_time")

df["parsed_time"] = pd.to_datetime(
    df["trading_time"],
    errors="coerce"
)

df["analysis_date"] = (
    df["parsed_time"].dt.strftime("%Y-%m-%d")
)

daily = (
    df.groupby("analysis_date")
    .agg(
        total_quotes=("quote_quality", "size"),

        unique_symbols=("symbol", "nunique"),

        both_sides=("quote_quality",
                    lambda x: (x == "BOTH_SIDES").sum()),

        bid_only=("quote_quality",
                  lambda x: (x == "BID_ONLY").sum()),

        ask_only=("quote_quality",
                  lambda x: (x == "ASK_ONLY").sum()),

        empty=("quote_quality",
               lambda x: (x == "EMPTY").sum()),

        crossed_market=("crossed_market", "sum"),

        valid_spread=("relative_spread_bps",
                      lambda x: x.notna().sum()),

        valid_obi=("obi_3",
                   lambda x: x.notna().sum()),

        median_spread_bps=("relative_spread_bps", "median"),

        median_obi_3=("obi_3", "median"),
    )
    .reset_index()
)

daily["both_sides_pct"] = (
    daily["both_sides"] / daily["total_quotes"] * 100
)

# =========================================================
# 13. SAVE
# =========================================================

df.to_csv(
    OUTPUT_DETAIL,
    index=False,
    encoding="utf-8-sig"
)

daily.to_csv(
    OUTPUT_DAILY,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== QUOTE QUALITY SUMMARY ==========")
print(daily.round(4).to_string(index=False))

print("\n========== OVERALL QUALITY ==========")
print(
    df["quote_quality"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n========== OUTPUT ==========")
print(OUTPUT_DETAIL)
print(OUTPUT_DAILY)
