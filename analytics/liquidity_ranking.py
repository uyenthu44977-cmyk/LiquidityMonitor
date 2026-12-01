
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. CAU HINH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "data_processed"
    / "csv"
    / "liquidity_metrics.csv"
)

RANKING_FILE = (
    PROJECT_DIR
    / "data_processed"
    / "csv"
    / "liquidity_ranking.csv"
)

ALERT_FILE = (
    PROJECT_DIR
    / "data_processed"
    / "csv"
    / "liquidity_alerts.csv"
)


# ============================================================
# 2. DOC DU LIEU
# ============================================================

df = pd.read_csv(INPUT_FILE)

df["tradingDate"] = pd.to_datetime(
    df["tradingDate"],
    errors="coerce"
)

numeric_cols = [
    "close",
    "volume",
    "value",
    "daily_return",
    "avg_value_20obs",
    "avg_volume_20obs",
    "relative_volume_20obs",
    "relative_value_20obs",
    "return_volatility_20obs",
    "amihud_illiquidity"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=["board", "symbol", "tradingDate"]
)

df = df.drop_duplicates(
    subset=["board", "symbol", "tradingDate"],
    keep="last"
)

df = df.sort_values(
    ["board", "symbol", "tradingDate"]
).copy()

print("===== LIQUIDITY RANKING & ALERTS =====")
print("So dong du lieu:", len(df))
print("So ma chung khoan:", df["symbol"].nunique())


# ============================================================
# 3. LAY QUAN SAT MOI NHAT CUA TUNG MA
# ============================================================

# Gia tri giao dich binh quan cua 20 quan sat
# TRUOC quan sat hien tai, khong bao gom quan sat hien tai.

df["avg_value_prev20"] = (
    df.groupby(["board", "symbol"])["value"]
    .transform(
        lambda s: s.shift(1).rolling(
            window=20,
            min_periods=20
        ).mean()
    )
)

# Lay quan sat moi nhat cua tung ma.

latest = (
    df.groupby(["board", "symbol"], as_index=False)
    .tail(1)
    .copy()
)

# Ngay quan sat moi nhat tren toan bo du lieu.

market_latest_date = df["tradingDate"].max()

# Lap danh sach cac ngay co du lieu tren thi truong.
# Day la ngay quan sat trong bo du lieu, khong phai
# lich giao dich chinh thuc cua tung san.

market_dates = sorted(
    df["tradingDate"].dropna().unique()
)

session_map = {
    date: i
    for i, date in enumerate(market_dates)
}

latest["sessions_since_observation"] = (
    session_map[market_latest_date]
    - latest["tradingDate"].map(session_map)
)

latest["sessions_since_observation"] = (
    latest["sessions_since_observation"].fillna(0).astype(int)
)

# Phan loai tinh trang quan sat du lieu.

latest["data_status"] = np.select(
    [
        latest["sessions_since_observation"] <= 2,
        latest["sessions_since_observation"] <= 5
    ],
    [
        "Co quan sat gan day",
        "Lau chua co quan sat"
    ],
    default="Rat lau chua co quan sat"
)

# Ty le gia tri giao dich hien tai so voi
# binh quan 20 quan sat truoc do.

latest["relative_value_prev20"] = (
    latest["value"] / latest["avg_value_prev20"]
)


# ============================================================
# 4. XEP HANG THANH KHOAN
# ============================================================

# Xep hang thanh khoan tren toan thi truong.

latest["market_liquidity_rank"] = (
    latest["avg_value_20obs"]
    .rank(
        method="min",
        ascending=False
    )
)

# Xep hang thanh khoan rieng trong tung san.

latest["board_liquidity_rank"] = (
    latest.groupby("board")["avg_value_20obs"]
    .rank(
        method="min",
        ascending=False
    )
)

# Phan vi thanh khoan trong tung san.
# Phan vi cang thap thi thanh khoan cang thap.

latest["board_liquidity_percentile"] = (
    latest.groupby("board")["avg_value_20obs"]
    .rank(
        method="average",
        pct=True
    )
)

latest["market_liquidity_rank"] = (
    latest["market_liquidity_rank"].astype("Int64")
)

latest["board_liquidity_rank"] = (
    latest["board_liquidity_rank"].astype("Int64")
)

# Tao bang xep hang thanh khoan.

ranking = latest.sort_values(
    "avg_value_20obs",
    ascending=False,
    na_position="last"
).copy()


# ============================================================
# 5. PHAT HIEN BAT THUONG
# ============================================================

# 5.1. Gia tri giao dich tang gap 3 lan
# so voi binh quan 20 quan sat truoc.

latest["unusual_turnover_increase"] = (
    latest["relative_value_prev20"] >= 3
)

# 5.2. Gia tri giao dich giam con 1/3
# so voi binh quan 20 quan sat truoc.

latest["unusual_turnover_decrease"] = (
    (
        latest["relative_value_prev20"] <= 1 / 3
    )
    & latest["relative_value_prev20"].notna()
)

# 5.3. Thanh khoan thuoc nhom 10% thap nhat
# trong san giao dich.

latest["low_liquidity"] = (
    latest["board_liquidity_percentile"] <= 0.10
)

# 5.4. Loi suat bat thuong:
# Loi suat tuyet doi vuot 3 lan bien dong chuan 20 quan sat.

latest["price_shock"] = (
    (
        latest["daily_return"].abs()
        > 3 * latest["return_volatility_20obs"]
    )
    & (latest["return_volatility_20obs"] > 0)
)

# 5.5. Khong co quan sat trong hon 5 ngay
# co du lieu tren thi truong.
# Khong dong nghia voi loi thu thap du lieu.

latest["no_recent_observation"] = (
    latest["sessions_since_observation"] > 5
)


# ============================================================
# 6. TAO NOI DUNG CANH BAO
# ============================================================

def create_alert_reason(row):

    reasons = []

    if row["unusual_turnover_increase"]:
        reasons.append(
            "Gia tri giao dich tang dot bien"
        )

    if row["unusual_turnover_decrease"]:
        reasons.append(
            "Gia tri giao dich giam manh"
        )

    if row["low_liquidity"]:
        reasons.append(
            "Thuoc nhom thanh khoan thap"
        )

    if row["price_shock"]:
        reasons.append(
            "Loi suat bat thuong so voi bien dong gan day"
        )

    if row["no_recent_observation"]:
        reasons.append(
            "Khong co quan sat trong hon 5 phien"
        )

    return "; ".join(reasons)


latest["alert_reason"] = latest.apply(
    create_alert_reason,
    axis=1
)

# Chi giu lai cac ma co it nhat mot canh bao.

alerts = latest[
    latest["alert_reason"] != ""
].copy()

alerts = alerts.sort_values(
    [
        "price_shock",
        "unusual_turnover_increase"
    ],
    ascending=False
)


# ============================================================
# 7. LUU KET QUA
# ============================================================

ranking_columns = [
    "board",
    "symbol",
    "tradingDate",
    "close",
    "volume",
    "value",
    "avg_value_20obs",
    "avg_volume_20obs",
    "relative_value_prev20",
    "relative_volume_20obs",
    "return_volatility_20obs",
    "amihud_illiquidity",
    "market_liquidity_rank",
    "board_liquidity_rank",
    "board_liquidity_percentile",
    "sessions_since_observation",
    "data_status"
]

alert_columns = [
    "board",
    "symbol",
    "tradingDate",
    "close",
    "daily_return",
    "avg_value_20obs",
    "relative_value_prev20",
    "return_volatility_20obs",
    "sessions_since_observation",
    "alert_reason"
]

# Luu bang xep hang.

ranking[ranking_columns].to_csv(
    RANKING_FILE,
    index=False,
    encoding="utf-8-sig"
)

# Luu bang canh bao.

alerts[alert_columns].to_csv(
    ALERT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. BAO CAO KET QUA
# ============================================================

print("\n===== KET QUA XEP HANG =====")

print("Tong so ma:", len(ranking))

print(
    "So ma co du lieu binh quan 20 quan sat:",
    ranking["avg_value_20obs"].notna().sum()
)

print("\nSo ma theo san:")

print(
    ranking.groupby("board")["symbol"].nunique()
)

print("\nTOP 20 MA CO THANH KHOAN CAO NHAT:")

print(
    ranking[
        [
            "board",
            "symbol",
            "avg_value_20obs",
            "market_liquidity_rank",
            "board_liquidity_rank"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


print("\n===== KET QUA CANH BAO =====")

print(
    "Tong so ma co canh bao:",
    len(alerts)
)

print("\nThong ke loai canh bao:")

for col, label in [
    (
        "unusual_turnover_increase",
        "Gia tri giao dich tang dot bien"
    ),
    (
        "unusual_turnover_decrease",
        "Gia tri giao dich giam manh"
    ),
    (
        "low_liquidity",
        "Thanh khoan thap"
    ),
    (
        "price_shock",
        "Loi suat bat thuong"
    ),
    (
        "no_recent_observation",
        "Khong co quan sat trong hon 5 phien"
    )
]:

    print(
        label + ":",
        int(latest[col].sum())
    )


print("\nTOP 20 CANH BAO:")

if len(alerts) > 0:

    print(
        alerts[alert_columns]
        .head(20)
        .to_string(index=False)
    )

else:

    print("Khong co canh bao nao.")


print("\nDa luu:")

print(RANKING_FILE)
print(ALERT_FILE)

print("\nHOAN THANH.")
