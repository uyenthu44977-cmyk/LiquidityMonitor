
from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# SMART STOCK ALERT
# BACKTEST ALERTS - T+1 EVALUATION
# P1/P0, BASELINE, BOOTSTRAP, SIGNAL ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data_processed" / "csv"

INPUT_FILE = DATA_DIR / "daily_anomaly_results.csv"
MARKET_FILE = DATA_DIR / "daily_market_anomaly_summary.csv"

EPISODE_FILE = DATA_DIR / "backtest_alert_episodes.csv"
BOARD_FILE = DATA_DIR / "backtest_board_performance.csv"
MARKET_DAYS_FILE = DATA_DIR / "backtest_market_wide_days.csv"
THRESHOLD_FILE = DATA_DIR / "backtest_thresholds.csv"

CONTROL_FILE = DATA_DIR / "backtest_control_group.csv"
BASELINE_FILE = DATA_DIR / "backtest_baseline_performance.csv"
SIGNAL_FILE = DATA_DIR / "backtest_signal_performance.csv"
MISSING_FILE = DATA_DIR / "backtest_missing_t1.csv"
BOOTSTRAP_FILE = DATA_DIR / "backtest_bootstrap_ci.csv"
QUALITY_FILE = DATA_DIR / "backtest_data_quality.csv"

ALERT_LEVELS = ["THEO_DOI", "CANH_BAO"]

TRAIN_RATIO = 2 / 3
LARGE_MOVE_QUANTILE = 0.95
MARKET_WIDE_QUANTILE = 0.95

BOOTSTRAP_REPEATS = 5000
RANDOM_SEED = 42


# ------------------------------------------------------------
# 1. CAC HAM HO TRO
# ------------------------------------------------------------

def to_bool(series):
    """Chuyen cot bool an toan, ke ca khi doc tu CSV."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False
    }

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(mapping)
        .fillna(False)
        .astype(bool)
    )


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


# ------------------------------------------------------------
# 2. DOC VA KIEM TRA DU LIEU
# ------------------------------------------------------------

def read_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if not MARKET_FILE.exists():
        raise FileNotFoundError(MARKET_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    market = pd.read_csv(
        MARKET_FILE,
        low_memory=False
    )

    required = [
        "symbol",
        "board",
        "tradingDate",
        "adjusted_return",
        "alert_level",
        "price_anomaly",
        "trading_activity_anomaly"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Thieu cot trong daily_anomaly_results: {missing}"
        )

    market_required = [
        "tradingDate",
        "price_anomaly_pct"
    ]

    missing_market = [
        col for col in market_required
        if col not in market.columns
    ]

    if missing_market:
        raise ValueError(
            f"Thieu cot trong daily_market_anomaly_summary: {missing_market}"
        )

    df["tradingDate"] = pd.to_datetime(
        df["tradingDate"],
        errors="coerce"
    )

    market["tradingDate"] = pd.to_datetime(
        market["tradingDate"],
        errors="coerce"
    )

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

    df["alert_level"] = (
        df["alert_level"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["adjusted_return"] = pd.to_numeric(
        df["adjusted_return"],
        errors="coerce"
    )

    df["adjusted_return"] = df[
        "adjusted_return"
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    market["price_anomaly_pct"] = pd.to_numeric(
        market["price_anomaly_pct"],
        errors="coerce"
    )

    df["price_anomaly"] = to_bool(
        df["price_anomaly"]
    )

    df["trading_activity_anomaly"] = to_bool(
        df["trading_activity_anomaly"]
    )

    df["price_adjustment_suspect"] = (
        to_bool(df["price_adjustment_suspect"])
        if "price_adjustment_suspect" in df.columns
        else False
    )

    df = df.dropna(
        subset=[
            "symbol",
            "board",
            "tradingDate"
        ]
    ).copy()

    market = market.dropna(
        subset=["tradingDate"]
    ).copy()

    duplicate_count = df.duplicated(
        ["board", "symbol", "tradingDate"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Co {duplicate_count} khoa board-symbol-tradingDate bi trung."
        )

    if market["tradingDate"].duplicated().any():
        raise ValueError(
            "daily_market_anomaly_summary co ngay giao dich bi trung."
        )

    valid_levels = {
        "KHONG_CO_CANH_BAO",
        "THIEU_DU_LIEU",
        "THEO_DOI",
        "CANH_BAO"
    }

    unexpected = (
        set(df["alert_level"].dropna().unique())
        - valid_levels
    )

    if unexpected:
        raise ValueError(
            f"Alert level khong hop le: {unexpected}"
        )

    df = df.sort_values(
        ["board", "symbol", "tradingDate"]
    ).reset_index(drop=True)

    market = market.sort_values(
        "tradingDate"
    ).reset_index(drop=True)

    print("So dong du lieu:", f"{len(df):,}")
    print("So ma co phieu:", f"{df['symbol'].nunique():,}")
    print("So san:", f"{df['board'].nunique():,}")

    return df, market


# ------------------------------------------------------------
# 3. CHIA TRAIN VA TEST THEO THOI GIAN
# ------------------------------------------------------------

def chronological_split(df):

    dates = np.array(
        sorted(df["tradingDate"].dropna().unique())
    )

    if len(dates) < 3:
        raise ValueError(
            "Khong du ngay giao dich de chia train/test."
        )

    split_index = int(
        len(dates) * TRAIN_RATIO
    )

    split_index = max(
        1,
        min(split_index, len(dates) - 1)
    )

    train_dates = dates[:split_index]
    test_dates = dates[split_index:]

    train_end = pd.Timestamp(train_dates[-1])
    test_start = pd.Timestamp(test_dates[0])

    print("\nTHOI GIAN TRAIN/TEST")
    print("So ngay giao dich:", len(dates))

    print(
        "Train:",
        len(train_dates),
        "|",
        train_dates[0],
        "->",
        train_end
    )

    print(
        "Test :",
        len(test_dates),
        "|",
        test_dates[0],
        "->",
        test_dates[-1]
    )

    return train_dates, test_dates, train_end, test_start


# ------------------------------------------------------------
# 4. NGUONG BIEN DONG LON TU TRAIN
# ------------------------------------------------------------

def calculate_large_move_thresholds(df, train_dates):

    train = df[
        df["tradingDate"].isin(train_dates)
        & df["adjusted_return"].notna()
    ].copy()

    if train.empty:
        raise ValueError(
            "Khong co adjusted_return hop le trong train."
        )

    thresholds = (
        train.groupby("board")["adjusted_return"]
        .apply(
            lambda x: x.abs().quantile(
                LARGE_MOVE_QUANTILE
            )
        )
        .rename("large_move_threshold")
        .reset_index()
    )

    thresholds["quantile"] = LARGE_MOVE_QUANTILE
    thresholds["threshold_source"] = "TRAIN_ONLY"

    return thresholds


# ------------------------------------------------------------
# 5. NGUONG BIEN DONG DIEN RONG
# ------------------------------------------------------------

def calculate_market_wide_thresholds(
    market,
    train_dates
):

    train_market = market[
        market["tradingDate"].isin(train_dates)
        & market["price_anomaly_pct"].notna()
    ].copy()

    if train_market.empty:
        raise ValueError(
            "Khong co price_anomaly_pct hop le trong train."
        )

    return float(
        train_market["price_anomaly_pct"].quantile(
            MARKET_WIDE_QUANTILE
        )
    )


# ------------------------------------------------------------
# 6. GAN KET QUA PHIEN T+1
# ------------------------------------------------------------

def add_next_market_session(df):

    market_dates = sorted(
        df["tradingDate"].unique()
    )

    next_date_map = {
        pd.Timestamp(market_dates[i]):
        pd.Timestamp(market_dates[i + 1])
        for i in range(len(market_dates) - 1)
    }

    result = df.copy()

    result["next_market_date"] = (
        result["tradingDate"].map(next_date_map)
    )

    target = result[
        [
            "board",
            "symbol",
            "tradingDate",
            "adjusted_return"
        ]
    ].copy()

    target = target.rename(
        columns={
            "tradingDate": "next_market_date",
            "adjusted_return": "next_adjusted_return"
        }
    )

    target["next_record_exists"] = True

    result = result.merge(
        target,
        on=[
            "board",
            "symbol",
            "next_market_date"
        ],
        how="left",
        validate="many_to_one"
    )

    result["next_record_exists"] = (
        result["next_record_exists"]
        .fillna(False)
        .astype(bool)
    )

    return result


# ------------------------------------------------------------
# 7. XAC DINH LOAI TIN HIEU
# ------------------------------------------------------------

def add_signal_type(df):

    result = df.copy()

    price = result["price_anomaly"]
    activity = result["trading_activity_anomaly"]

    result["signal_type"] = np.select(
        [
            price & activity,
            price & ~activity,
            ~price & activity
        ],
        [
            "BOTH",
            "PRICE_ONLY",
            "ACTIVITY_ONLY"
        ],
        default="NO_SIGNAL"
    )

    return result


# ------------------------------------------------------------
# 8. TAO CAC DOT CANH BAO
# ------------------------------------------------------------

def identify_alert_episodes(df):

    result = df.copy()

    result["is_alert"] = (
        result["alert_level"].isin(ALERT_LEVELS)
    )

    previous = result[
        [
            "board",
            "symbol",
            "tradingDate",
            "is_alert"
        ]
    ].copy()

    previous = previous.rename(
        columns={
            "tradingDate": "previous_market_date",
            "is_alert": "previous_session_alert"
        }
    )

    market_dates = sorted(
        result["tradingDate"].unique()
    )

    previous_date_map = {
        pd.Timestamp(market_dates[i]):
        pd.Timestamp(market_dates[i - 1])
        for i in range(1, len(market_dates))
    }

    result["previous_market_date"] = (
        result["tradingDate"].map(previous_date_map)
    )

    result = result.merge(
        previous,
        on=[
            "board",
            "symbol",
            "previous_market_date"
        ],
        how="left",
        validate="many_to_one"
    )

    result["previous_session_alert"] = (
        result["previous_session_alert"]
        .fillna(False)
        .astype(bool)
    )

    result["episode_start"] = (
        result["is_alert"]
        & ~result["previous_session_alert"]
    )

    episodes = result[
        result["episode_start"]
    ].copy()

    return result, episodes


# ------------------------------------------------------------
# 9. DANH GIA T+1 CHO CAC DOT CANH BAO
# ------------------------------------------------------------

def evaluate_episodes(
    episodes,
    thresholds,
    test_dates
):

    result = episodes[
        episodes["tradingDate"].isin(test_dates)
    ].copy()

    result = result.merge(
        thresholds[
            [
                "board",
                "large_move_threshold"
            ]
        ],
        on="board",
        how="left",
        validate="many_to_one"
    )

    result["t1_evaluable"] = (
        result["next_market_date"].notna()
        & result["next_record_exists"]
        & result["next_adjusted_return"].notna()
        & result["large_move_threshold"].notna()
    )

    result["large_move_t1"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean"
    )

    valid = result["t1_evaluable"]

    result.loc[valid, "large_move_t1"] = (
        result.loc[
            valid,
            "next_adjusted_return"
        ].abs()
        > result.loc[
            valid,
            "large_move_threshold"
        ]
    )

    result["evaluation_result"] = (
        "KHONG_DU_DU_LIEU_T1"
    )

    result.loc[
        valid & result["large_move_t1"].fillna(False),
        "evaluation_result"
    ] = "DUOC_XAC_NHAN_T1"

    result.loc[
        valid & ~result["large_move_t1"].fillna(False),
        "evaluation_result"
    ] = "KHONG_DUOC_XAC_NHAN_T1"

    return result


# ------------------------------------------------------------
# 10. PHAN LOAI NGUYEN NHAN THIEU T+1
# ------------------------------------------------------------

def summarize_missing_t1(episodes):

    missing = episodes[
        ~episodes["t1_evaluable"]
    ].copy()

    conditions = [
        missing["next_market_date"].isna(),

        (
            missing["next_market_date"].notna()
            & ~missing["next_record_exists"]
        ),

        (
            missing["next_record_exists"]
            & missing["next_adjusted_return"].isna()
        ),

        missing["large_move_threshold"].isna()
    ]

    labels = [
        "NO_NEXT_MARKET_SESSION",
        "NO_STOCK_RECORD_NEXT_SESSION",
        "NEXT_RETURN_MISSING",
        "BOARD_THRESHOLD_MISSING"
    ]

    missing["missing_reason"] = np.select(
        conditions,
        labels,
        default="OTHER"
    )

    summary = (
        missing.groupby(
            ["board", "missing_reason"],
            dropna=False
        )
        .size()
        .rename("missing_episodes")
        .reset_index()
    )

    return missing, summary


# ------------------------------------------------------------
# 11. WILSON INTERVAL 95%
# ------------------------------------------------------------

def wilson_interval(
    successes,
    total,
    z=1.959963984540054
):

    if total == 0:
        return np.nan, np.nan

    p = successes / total

    denominator = (
        1 + z**2 / total
    )

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z
        * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )

    return (
        max(0, center - margin),
        min(1, center + margin)
    )


# ------------------------------------------------------------
# 12. TONG HOP THEO SAN
# ------------------------------------------------------------

def summarize_board_performance(episodes):

    evaluated = episodes[
        episodes["t1_evaluable"]
    ].copy()

    rows = []

    for board, group in evaluated.groupby("board"):

        total = len(group)

        confirmed = int(
            group["large_move_t1"].sum()
        )

        not_confirmed = total - confirmed

        rate = confirmed / total if total else np.nan

        low, high = wilson_interval(
            confirmed,
            total
        )

        rows.append({
            "board": board,
            "evaluated_episodes": total,
            "confirmed_t1": confirmed,
            "not_confirmed_t1": not_confirmed,
            "confirmed_rate_pct": rate * 100,
            "wilson_ci95_low_pct": low * 100,
            "wilson_ci95_high_pct": high * 100
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 13. TONG HOP THEO CAP DO VA LOAI TIN HIEU
# ------------------------------------------------------------

def summarize_signal_performance(episodes):

    evaluated = episodes[
        episodes["t1_evaluable"]
    ].copy()

    rows = []

    group_cols = [
        "board",
        "alert_level",
        "signal_type"
    ]

    for keys, group in evaluated.groupby(
        group_cols,
        dropna=False
    ):

        board, level, signal_type = keys

        total = len(group)

        confirmed = int(
            group["large_move_t1"].sum()
        )

        low, high = wilson_interval(
            confirmed,
            total
        )

        rows.append({
            "board": board,
            "alert_level": level,
            "signal_type": signal_type,
            "evaluated_episodes": total,
            "confirmed_t1": confirmed,
            "not_confirmed_t1": total - confirmed,
            "confirmed_rate_pct": (
                confirmed / total * 100
                if total else np.nan
            ),
            "wilson_ci95_low_pct": low * 100,
            "wilson_ci95_high_pct": high * 100
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 14. P1 / P0 VA BASELINE
# ------------------------------------------------------------

def prepare_test_observations(
    df,
    thresholds,
    test_dates
):

    result = df[
        df["tradingDate"].isin(test_dates)
    ].copy()

    result = result.merge(
        thresholds[
            [
                "board",
                "large_move_threshold"
            ]
        ],
        on="board",
        how="left",
        validate="many_to_one"
    )

    result["t1_evaluable"] = (
        result["next_market_date"].notna()
        & result["next_record_exists"]
        & result["next_adjusted_return"].notna()
        & result["large_move_threshold"].notna()
    )

    result["large_move_t1"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean"
    )

    valid = result["t1_evaluable"]

    result.loc[valid, "large_move_t1"] = (
        result.loc[
            valid,
            "next_adjusted_return"
        ].abs()
        > result.loc[
            valid,
            "large_move_threshold"
        ]
    )

    # P1: chi tinh canh bao dau tien cua moi chuoi.
    # P0: cac quan sat KHONG_CO_CANH_BAO.
    # THIEU_DU_LIEU khong duoc gop vao P0.
    # Canh bao tiep dien khong duoc dem lap lai.

    result["comparison_group"] = np.select(
        [
            result["episode_start"],
            result["alert_level"] == "KHONG_CO_CANH_BAO",
            result["alert_level"] == "THIEU_DU_LIEU"
        ],
        [
            "ALERT",
            "NO_ALERT",
            "INSUFFICIENT_DATA"
        ],
        default="ALERT_CONTINUATION"
    )

    # Baseline doc lap voi nhom P1/P0:
    # Bien dong tuyet doi hien tai so voi nguong Q95 train.
    result["baseline_signal"] = (
        result["adjusted_return"].abs()
        > result["large_move_threshold"]
    )

    return result


# ------------------------------------------------------------
# 14.1. P1/P0 VA BASELINE THEO SAN
# ------------------------------------------------------------

def summarize_control_and_baseline(test_data):

    evaluable = test_data[
        test_data["t1_evaluable"]
    ].copy()

    rows = []

    for board, board_data in evaluable.groupby("board"):

        # P1 / P0 / NHOM THIEU DU LIEU
        for group_name in [
            "ALERT",
            "NO_ALERT",
            "INSUFFICIENT_DATA"
        ]:

            group = board_data[
                board_data["comparison_group"] == group_name
            ]

            total = len(group)

            confirmed = int(
                group["large_move_t1"].sum()
            )

            low, high = wilson_interval(
                confirmed,
                total
            )

            rows.append({
                "analysis": "P1_P0",
                "board": board,
                "group": group_name,
                "observations": total,
                "confirmed_t1": confirmed,
                "not_confirmed_t1": total - confirmed,
                "confirmed_rate_pct": (
                    confirmed / total * 100
                    if total else np.nan
                ),
                "wilson_ci95_low_pct": low * 100,
                "wilson_ci95_high_pct": high * 100
            })

        # BASELINE THEO TUNG SAN
        for signal, group_name in [
            (True, "BASELINE_SIGNAL"),
            (False, "BASELINE_NO_SIGNAL")
        ]:

            group = board_data[
                board_data["baseline_signal"] == signal
            ]

            total = len(group)

            confirmed = int(
                group["large_move_t1"].sum()
            )

            low, high = wilson_interval(
                confirmed,
                total
            )

            rows.append({
                "analysis": "BASELINE",
                "board": board,
                "group": group_name,
                "observations": total,
                "confirmed_t1": confirmed,
                "not_confirmed_t1": total - confirmed,
                "confirmed_rate_pct": (
                    confirmed / total * 100
                    if total else np.nan
                ),
                "wilson_ci95_low_pct": low * 100,
                "wilson_ci95_high_pct": high * 100
            })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 15. BOOTSTRAP THEO NGAY GIAO DICH VA THEO SAN
# ------------------------------------------------------------

def bootstrap_control_metrics(
    test_data,
    repeats=BOOTSTRAP_REPEATS,
    seed=RANDOM_SEED
):

    data = test_data[
        test_data["t1_evaluable"]
        & test_data["comparison_group"].isin(
            ["ALERT", "NO_ALERT"]
        )
    ].copy()

    data["success"] = (
        data["large_move_t1"].astype(int)
    )

    rng = np.random.default_rng(seed)

    rows = []

    # Bootstrap rieng tung san
    for board, board_data in data.groupby("board"):

        daily = (
            board_data.groupby(
                ["tradingDate", "comparison_group"]
            )
            .agg(
                n=("success", "size"),
                success=("success", "sum")
            )
            .reset_index()
        )

        dates = np.array(
            sorted(daily["tradingDate"].unique())
        )

        if len(dates) < 2:
            print(
                f"Khong du ngay bootstrap cho san {board}."
            )
            continue

        daily_wide = daily.pivot(
            index="tradingDate",
            columns="comparison_group",
            values=["n", "success"]
        )

        required_columns = [
            ("n", "ALERT"),
            ("success", "ALERT"),
            ("n", "NO_ALERT"),
            ("success", "NO_ALERT")
        ]

        for col in required_columns:
            if col not in daily_wide.columns:
                daily_wide[col] = 0

        arr = daily_wide[
            required_columns
        ].fillna(0).to_numpy(dtype=float)

        # Uoc luong tren du lieu goc
        totals = arr.sum(axis=0)

        n1, s1, n0, s0 = totals

        if n1 == 0 or n0 == 0:
            print(
                f"Khong du P1/P0 cho san {board}."
            )
            continue

        p1 = s1 / n1
        p0 = s0 / n0

        point = {
            "P1": p1,
            "P0": p0,
            "RISK_RATIO": (
                p1 / p0 if p0 > 0 else np.nan
            ),
            "RISK_DIFFERENCE": p1 - p0
        }

        bootstrap_values = {
            "P1": [],
            "P0": [],
            "RISK_RATIO": [],
            "RISK_DIFFERENCE": []
        }

        for _ in range(repeats):

            sampled_indices = rng.integers(
                0,
                len(arr),
                size=len(arr)
            )

            sampled = arr[
                sampled_indices
            ].sum(axis=0)

            bn1, bs1, bn0, bs0 = sampled

            if bn1 == 0 or bn0 == 0:
                continue

            bp1 = bs1 / bn1
            bp0 = bs0 / bn0

            bootstrap_values["P1"].append(bp1)
            bootstrap_values["P0"].append(bp0)

            bootstrap_values["RISK_DIFFERENCE"].append(
                bp1 - bp0
            )

            # Neu P0 = 0, RR khong xac dinh.
            # Van giu cac chi tieu P1, P0 va Risk Difference.
            if bp0 > 0:
                bootstrap_values["RISK_RATIO"].append(
                    bp1 / bp0
                )

        for metric, estimate in point.items():

            values = bootstrap_values[metric]

            if len(values) > 0:
                low = float(
                    np.quantile(values, 0.025)
                )

                high = float(
                    np.quantile(values, 0.975)
                )
            else:
                low = np.nan
                high = np.nan

            rows.append({
                "board": board,
                "metric": metric,
                "estimate": estimate,
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                "bootstrap_repeats_requested": repeats,
                "bootstrap_repeats_used": len(values),
                "bootstrap_unit": "TRADING_DATE",
                "random_seed": seed
            })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 16. KIEM TRA CHAT LUONG DU LIEU
# ------------------------------------------------------------

def summarize_data_quality(df, episodes):

    rows = []

    # Price adjustment suspect theo san
    if "price_adjustment_suspect" in df.columns:

        for board, group in df.groupby("board"):

            total = len(group)

            suspect = int(
                group["price_adjustment_suspect"].sum()
            )

            rows.append({
                "metric": "PRICE_ADJUSTMENT_SUSPECT",
                "board": board,
                "total_rows": total,
                "flagged_rows": suspect,
                "flagged_pct": (
                    suspect / total * 100
                    if total else np.nan
                )
            })

    # Kiem tra giao nhau giua bat thuong gia va adjustment flag
    if "price_adjustment_suspect" in df.columns:

        anomaly = df["price_anomaly"]

        suspect = df["price_adjustment_suspect"]

        rows.append({
            "metric": "PRICE_ANOMALY_AND_ADJUSTMENT_SUSPECT",
            "board": "ALL",
            "total_rows": len(df),
            "flagged_rows": int((anomaly & suspect).sum()),
            "flagged_pct": (
                (anomaly & suspect).sum()
                / anomaly.sum() * 100
                if anomaly.sum() else np.nan
            )
        })

    # So lieu alert theo alert_level
    for level, group in df.groupby("alert_level"):

        rows.append({
            "metric": f"ALERT_LEVEL_{level}",
            "board": "ALL",
            "total_rows": len(df),
            "flagged_rows": len(group),
            "flagged_pct": (
                len(group) / len(df) * 100
                if len(df) else np.nan
            )
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 17. NGAY BIEN DONG DIEN RONG
# ------------------------------------------------------------

def summarize_market_wide_days(
    market,
    test_dates,
    market_threshold
):

    result = market[
        market["tradingDate"].isin(test_dates)
    ].copy()

    result["market_wide_threshold"] = (
        market_threshold
    )

    result["market_wide_volatility_day"] = (
        result["price_anomaly_pct"]
        > market_threshold
    )

    result["threshold_source"] = "TRAIN_ONLY"

    return result


# ------------------------------------------------------------
# 18. MAIN
# ------------------------------------------------------------

def main():

    print("=" * 75)
    print("SMART STOCK ALERT - BACKTEST T+1")
    print("=" * 75)

    df, market = read_data()

    (
        train_dates,
        test_dates,
        train_end,
        test_start
    ) = chronological_split(df)

    # Nguong chi tinh tu train
    thresholds = calculate_large_move_thresholds(
        df,
        train_dates
    )

    market_threshold = calculate_market_wide_thresholds(
        market,
        train_dates
    )

    # Gan ket qua T+1
    df = add_next_market_session(df)

    # Loai tin hieu
    df = add_signal_type(df)

    # Xac dinh episode
    df, episodes_all = identify_alert_episodes(df)

    # Danh gia cac episode test
    episodes = evaluate_episodes(
        episodes_all,
        thresholds,
        test_dates
    )

    # Phan tich theo san
    board_performance = summarize_board_performance(
        episodes
    )

    # Phan tich theo cap do va loai tin hieu
    signal_performance = summarize_signal_performance(
        episodes
    )

    # Phan loai thieu T+1
    missing_rows, missing_summary = summarize_missing_t1(
        episodes
    )

    # P1/P0 va baseline theo tung san
    test_data = prepare_test_observations(
        df,
        thresholds,
        test_dates
    )

    control_baseline = summarize_control_and_baseline(
        test_data
    )

    # Bootstrap theo ngay giao dich va tung san
    bootstrap_results = bootstrap_control_metrics(
        test_data
    )

    # Kiem tra chat luong du lieu
    quality = summarize_data_quality(
        df,
        episodes
    )

    # Ngay bien dong dien rong
    market_days = summarize_market_wide_days(
        market,
        test_dates,
        market_threshold
    )

    # Them thong tin train/test vao bang nguong
    thresholds["train_end"] = train_end
    thresholds["test_start"] = test_start

    thresholds["large_move_quantile"] = (
        LARGE_MOVE_QUANTILE
    )

    # --------------------------------------------------------
    # 19. LUU FILE
    # --------------------------------------------------------

    # 1. Luu nguong bien dong
    save_csv(thresholds, THRESHOLD_FILE)

    # 2. Luu ket qua cac dot canh bao
    save_csv(episodes, EPISODE_FILE)

    # 3. Luu hieu suat backtest theo san
    save_csv(board_performance, BOARD_FILE)

    # 4. Luu cac ngay bien dong dien rong
    save_csv(market_days, MARKET_DAYS_FILE)

    # 5. Luu ket qua P1/P0 va baseline
    save_csv(control_baseline, CONTROL_FILE)

    # 6. Tach va luu rieng ket qua baseline
    baseline_only = control_baseline[
        control_baseline["analysis"] == "BASELINE"
    ].copy()

    save_csv(baseline_only, BASELINE_FILE)

    # 7. Luu hieu suat theo loai tin hieu
    save_csv(signal_performance, SIGNAL_FILE)

    # 8. Luu thong ke cac truong hop thieu du lieu T+1
    save_csv(missing_summary, MISSING_FILE)

    # 9. Luu khoang tin cay bootstrap
    save_csv(bootstrap_results, BOOTSTRAP_FILE)

    # 10. Luu kiem tra chat luong du lieu
    save_csv(quality, QUALITY_FILE)

    # --------------------------------------------------------
    # 20. IN KET QUA
    # --------------------------------------------------------

    print("\nNGUONG BIEN DONG LON THEO SAN")
    print(
        thresholds.to_string(index=False)
    )

    print("\nNGUONG BIEN DONG DIEN RONG")
    print(
        f"Q95 train: {market_threshold:.4f}%"
    )

    print("\nP1 / P0 VA BASELINE THEO SAN")
    if control_baseline.empty:
        print("Khong co du lieu de tinh P1/P0 va baseline.")
    else:
        print(
            control_baseline.to_string(index=False)
        )

    print("\nBOOTSTRAP THEO NGAY GIAO DICH VA THEO SAN")
    if bootstrap_results.empty:
        print("Khong du du lieu de bootstrap.")
    else:
        print(
            bootstrap_results.to_string(index=False)
        )

    print("\nBACKTEST THEO SAN")
    if board_performance.empty:
        print("Khong co episode du dieu kien.")
    else:
        print(
            board_performance.to_string(index=False)
        )

    print("\nBACKTEST THEO LOAI TIN HIEU")
    if signal_performance.empty:
        print("Khong co episode du dieu kien.")
    else:
        print(
            signal_performance.to_string(index=False)
        )

    print("\nCAC TRUONG HOP THIEU DU LIEU T+1")
    if missing_summary.empty:
        print("Khong co truong hop thieu T+1.")
    else:
        print(
            missing_summary.to_string(index=False)
        )

    print("\nTONG QUAN EPISODE TEST")

    total_episodes = len(episodes)

    evaluable = int(
        episodes["t1_evaluable"].sum()
    )

    unevaluable = (
        total_episodes - evaluable
    )

    confirmed = int(
        episodes.loc[
            episodes["t1_evaluable"],
            "large_move_t1"
        ].sum()
    )

    print("Tong episode:", total_episodes)
    print("Du dieu kien T+1:", evaluable)
    print("Thieu du lieu T+1:", unevaluable)
    print("Duoc xac nhan:", confirmed)
    print("Khong duoc xac nhan:", evaluable - confirmed)

    print("\nSO NGAY BIEN DONG DIEN RONG:")
    print(
        int(
            market_days[
                "market_wide_volatility_day"
            ].sum()
        )
    )

    print("\nCAC FILE DA TAO:")

    output_files = [
        EPISODE_FILE,
        BOARD_FILE,
        MARKET_DAYS_FILE,
        THRESHOLD_FILE,
        CONTROL_FILE,
        BASELINE_FILE,
        SIGNAL_FILE,
        MISSING_FILE,
        BOOTSTRAP_FILE,
        QUALITY_FILE
    ]

    for path in output_files:
        print(path)

    print("\nHOAN THANH BACKTEST.")


if __name__ == "__main__":
    main()
