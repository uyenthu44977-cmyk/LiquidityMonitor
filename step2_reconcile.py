
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CAU HINH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_processed" / "csv"

SUMMARY_FILE = DATA_DIR / "summary.csv"
OUTPUT_FILE = DATA_DIR / "price_reconciliation.csv"

# Nguong chenh lech de danh dau can doi chieu.
# Don vi: diem phan tram.
# Khong phai ket luan dieu chinh gia.
ADJUSTMENT_TOLERANCE = 0.10

# Nguong sang loc lech thang do xap xi 1000 lan.
SCALE_RATIO_MIN = 100
SCALE_RATIO_MAX = 10000


# ============================================================
# 2. HAM HO TRO
# ============================================================

def extreme_scale_ratio(series):
    """
    Phat hien ty le lech thang do rat lon:
    tu 100 den 10.000 lan hoac nguoc lai.

    Day chi la dau hieu sang loc,
    khong phai ket luan loi du lieu.
    """
    return (
        series.between(
            SCALE_RATIO_MIN,
            SCALE_RATIO_MAX
        )
        |
        series.between(
            1 / SCALE_RATIO_MAX,
            1 / SCALE_RATIO_MIN
        )
    ).fillna(False)


def report_flag(label, mask, total):
    count = int(mask.fillna(False).sum())
    pct = count / total * 100 if total else 0

    print(
        f"{label:<48}"
        f"{count:>10,} dong"
        f" ({pct:>7.3f}%)"
    )


# ============================================================
# 3. DOC DU LIEU
# ============================================================

print("=" * 70)
print("SMART STOCK ALERT - PRICE DATA RECONCILIATION")
print("=" * 70)

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay file: {SUMMARY_FILE}"
    )

df = pd.read_csv(
    SUMMARY_FILE,
    low_memory=False
)

print("\nTong so dong ban dau:", len(df))

required_cols = [
    "symbol",
    "board",
    "tradingDate",
    "close",
    "priceChangePercentage",
    "totalMatch",
    "totalMatchValue",
]

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Thieu cot bat buoc: {missing_cols}"
    )


# ============================================================
# 4. CHUAN HOA KHOA VA KIEU DU LIEU
# ============================================================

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

numeric_cols = [
    "close",
    "priceChangePercentage",
    "totalMatch",
    "totalMatchValue",
    "priceChange",
    "average",
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

df = df.dropna(
    subset=["symbol", "board", "tradingDate"]
).copy()

keys = [
    "board",
    "symbol",
    "tradingDate"
]

duplicated = df.duplicated(
    keys,
    keep=False
)

if duplicated.any():
    print("\nCAC KHOA DU LIEU BI TRUNG:")
    print(
        df.loc[duplicated, keys]
        .head(20)
        .to_string(index=False)
    )

    raise ValueError(
        "SUMMARY co khoa (board, symbol, tradingDate) bi trung. "
        "Dung xu ly de tranh tao ket qua sai."
    )

df = df.sort_values(
    ["board", "symbol", "tradingDate"]
).reset_index(drop=True)


# ============================================================
# 5. XAC DINH PHIEN GIAO DICH LIEN KE
# ============================================================

print("\nDang xac dinh lich phien giao dich...")

# Tao lich ngay giao dich rieng cho tung san.
market_calendar = (
    df[["board", "tradingDate"]]
    .drop_duplicates()
    .sort_values(["board", "tradingDate"])
    .copy()
)

market_calendar["expected_previous_date"] = (
    market_calendar
    .groupby("board")["tradingDate"]
    .shift(1)
)

df = df.merge(
    market_calendar,
    on=["board", "tradingDate"],
    how="left",
    validate="many_to_one"
)

# Ngay quan sat truoc do cua cung ma.
df["previous_observed_date"] = (
    df.groupby(["board", "symbol"])["tradingDate"]
    .shift(1)
)

df["previous_observed_close"] = (
    df.groupby(["board", "symbol"])["close"]
    .shift(1)
)

# Chi duoc xem la phien lien ke neu ngay quan sat truoc
# dung bang ngay giao dich truoc cua san.
df["contiguous_previous_session"] = (
    df["previous_observed_date"].notna()
    & df["expected_previous_date"].notna()
    & df["previous_observed_date"].eq(
        df["expected_previous_date"]
    )
)

# Chi su dung gia dong cua phien truoc neu du lieu lien ke.
df["prev_close"] = (
    df["previous_observed_close"].where(
        df["contiguous_previous_session"]
    )
)


# ============================================================
# 6. TINH LOI SUAT CLOSE-TO-CLOSE DE DOI CHIEU
# ============================================================

valid_price = (
    df["close"].gt(0)
    & df["prev_close"].gt(0)
    & df["contiguous_previous_session"]
)

df["close_return_pct"] = np.where(
    valid_price,
    (
        df["close"] / df["prev_close"] - 1
    ) * 100,
    np.nan
)

# Chi so sanh khi co ca hai nguon loi suat.
df["return_comparable"] = (
    df["close_return_pct"].notna()
    & df["priceChangePercentage"].notna()
)

df["return_difference"] = (
    df["close_return_pct"]
    - df["priceChangePercentage"]
).abs()

df.loc[
    ~df["return_comparable"],
    "return_difference"
] = np.nan

# Chi danh dau mismatch, khong ket luan dieu chinh gia.
df["price_adjustment_suspect"] = (
    df["return_comparable"]
    & df["return_difference"].gt(
        ADJUSTMENT_TOLERANCE
    )
)


# ============================================================
# 7. GIA K HOP NGAM DINH
# ============================================================

valid_trade_data = (
    df["totalMatch"].gt(0)
    & df["totalMatchValue"].gt(0)
)

df["implied_avg_price"] = np.where(
    valid_trade_data,
    df["totalMatchValue"] / df["totalMatch"],
    np.nan
)

df["implied_close_ratio"] = (
    df["implied_avg_price"] / df["close"]
)

if "average" in df.columns:
    df["implied_average_ratio"] = (
        df["implied_avg_price"] / df["average"]
    )
else:
    df["implied_average_ratio"] = np.nan


# ============================================================
# 8. NHAN DIEN DAU HIEU LECH THANG DO
# ============================================================

df["implied_price_scale_flag"] = (
    extreme_scale_ratio(
        df["implied_close_ratio"]
    )
)

df["average_scale_flag"] = (
    extreme_scale_ratio(
        df["implied_average_ratio"]
    )
)

# Chi kiem tra ty le close hien tai / close phien truoc
# neu hai quan sat thuoc hai phien lien ke.
df["close_prev_ratio"] = (
    df["close"] / df["prev_close"]
)

df["close_jump_scale_flag"] = (
    extreme_scale_ratio(
        df["close_prev_ratio"]
    )
)

# Giu nguyen nguyen tac sang loc truoc day:
# can co dau hieu lech ty le va bang chung ho tro.
supporting_evidence = (
    df["priceChangePercentage"].isna()
    | df["return_difference"].gt(0.50)
    | df["close_jump_scale_flag"]
)

df["price_scale_suspect"] = (
    (
        df["implied_price_scale_flag"]
        | df["average_scale_flag"]
    )
    & supporting_evidence
)


# ============================================================
# 9. VO HIEU LOI SUAT CUA PHIEN LOI VA PHIEN KE TIEP
# ============================================================

# Chi lan truyen co nghi ngo sang phien tiep theo
# khi quan sat truoc do dung la phien giao dich lien ke.
previous_scale_flag = (
    df.groupby(["board", "symbol"])["price_scale_suspect"]
    .shift(1)
    .fillna(False)
    .astype(bool)
)

df["previous_session_scale_suspect"] = (
    previous_scale_flag
    & df["contiguous_previous_session"]
)

df["invalid_return_due_scale"] = (
    df["price_scale_suspect"]
    | df["previous_session_scale_suspect"]
)

df["clean_close_return_pct"] = (
    df["close_return_pct"].where(
        ~df["invalid_return_due_scale"]
    )
)


# ============================================================
# 10. PHAN LOAI CAC TRUONG HOP THIEU DU LIEU
# ============================================================

df["missing_close"] = (
    df["close"].isna()
    | df["close"].le(0)
)

# Khong co gia dong cua cua phien lien ke
# duoc xem la khong du dieu kien tinh loi suat mot phien.
df["missing_previous_close"] = (
    df["prev_close"].isna()
    | df["prev_close"].le(0)
)

df["missing_price_change_pct"] = (
    df["priceChangePercentage"].isna()
)

df["missing_implied_price"] = (
    df["implied_avg_price"].isna()
)

df["non_contiguous_observation"] = (
    df["previous_observed_date"].notna()
    & ~df["contiguous_previous_session"]
)


# ============================================================
# 11. BAO CAO CHAT LUONG DU LIEU
# ============================================================

total = len(df)

print("\n" + "=" * 70)
print("KET QUA DOI CHIEU")
print("=" * 70)

report_flag(
    "Thieu gia dong cua:",
    df["missing_close"],
    total
)

report_flag(
    "Khong co gia phien truoc lien ke:",
    df["missing_previous_close"],
    total
)

report_flag(
    "Quan sat truoc do bi cach phien:",
    df["non_contiguous_observation"],
    total
)

report_flag(
    "Du dieu kien doi chieu loi suat:",
    df["return_comparable"],
    total
)

report_flag(
    "Thieu priceChangePercentage:",
    df["missing_price_change_pct"],
    total
)

report_flag(
    "Thieu gia khop binh quan ngam dinh:",
    df["missing_implied_price"],
    total
)

report_flag(
    "Chenh lech loi suat can doi chieu:",
    df["price_adjustment_suspect"],
    total
)

report_flag(
    "Ty le gia ngam dinh / close lech thang do:",
    df["implied_price_scale_flag"],
    total
)

report_flag(
    "Ty le gia ngam dinh / average lech thang do:",
    df["average_scale_flag"],
    total
)

report_flag(
    "Nghi ngo gia bi lech thang do:",
    df["price_scale_suspect"],
    total
)

report_flag(
    "Loi suat bi vo hieu do nghi ngo sai thang do:",
    df["invalid_return_due_scale"],
    total
)

report_flag(
    "Loi suat close-to-close hop le sau xu ly:",
    df["clean_close_return_pct"].notna(),
    total
)


# ============================================================
# 12. THONG KE THEO SAN
# ============================================================

print("\n" + "=" * 70)
print("THONG KE THEO SAN")
print("=" * 70)

board_report = (
    df.groupby("board", dropna=False)
    .agg(
        total_rows=("symbol", "size"),
        contiguous_rows=(
            "contiguous_previous_session", "sum"
        ),
        comparable_returns=(
            "return_comparable", "sum"
        ),
        non_contiguous=(
            "non_contiguous_observation", "sum"
        ),
        adjustment_suspect=(
            "price_adjustment_suspect", "sum"
        ),
        scale_suspect=(
            "price_scale_suspect", "sum"
        ),
        invalid_return=(
            "invalid_return_due_scale", "sum"
        ),
    )
)

for col in [
    "contiguous_rows",
    "comparable_returns",
    "non_contiguous",
    "adjustment_suspect",
    "scale_suspect",
    "invalid_return",
]:
    board_report[col + "_pct"] = (
        board_report[col]
        / board_report["total_rows"]
        * 100
    )

print(board_report.to_string())


# ============================================================
# 13. IN CAC TRUONG HOP CAN KIEM TRA
# ============================================================

print("\n" + "=" * 70)
print("15 DONG NGHI NGO LECH THANG DO")
print("=" * 70)

suspect_cols = [
    "symbol",
    "board",
    "tradingDate",
    "previous_observed_date",
    "expected_previous_date",
    "prev_close",
    "close",
    "priceChangePercentage",
    "close_return_pct",
    "return_difference",
    "implied_avg_price",
    "implied_close_ratio",
    "price_adjustment_suspect",
    "price_scale_suspect",
]

suspect_cols = [
    col for col in suspect_cols
    if col in df.columns
]

suspects = df[
    df["price_scale_suspect"]
]

if not suspects.empty:
    print(
        suspects[suspect_cols]
        .head(15)
        .to_string(index=False)
    )
else:
    print(
        "Khong co dong nao bi danh dau lech thang do."
    )


# ============================================================
# 14. LUU KET QUA DOI CHIEU
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("HOAN TAT")
print("=" * 70)

print("File ket qua:", OUTPUT_FILE)
print("Tong so dong:", len(df))
print("So ma:", df["symbol"].nunique())
print("So san:", df["board"].nunique())

print("\nLuu y:")
print("- priceChangePercentage van la nguon loi suat SSI.")
print("- close_return_pct chi dung de doi chieu.")
print("- Khong so sanh loi suat neu thieu phien lien ke.")
print("- price_adjustment_suspect khong dong nghia du lieu sai.")
