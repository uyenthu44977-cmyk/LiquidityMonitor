
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# SMART STOCK ALERT - DATA LOADER
#
# 1. Uu tien doc snapshot da cong bo.
# 2. Neu chua co snapshot, doc du lieu trong data_processed/csv.
# 3. Khong tron file giua snapshot va du lieu legacy.
# 4. Cac trang dashboard dung chung mot nguon du lieu.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data_processed"
CSV_DIR = DATA_DIR / "csv"

PUBLISHED_DIR = DATA_DIR / "published"
ACTIVE_DATASET_FILE = PUBLISHED_DIR / "active_dataset.json"

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


# ============================================================
# 1. THAM SO MO HINH
# ============================================================

MODEL_WINDOW = 60
MODEL_MIN_OBSERVATIONS = 40
MODEL_THRESHOLD = 3.5


# ============================================================
# 2. DANH MUC DU LIEU
# ============================================================

DATA_FILES = {
    # Du lieu dau vao va ket qua mo hinh
    "daily": "daily_stock_data.csv",
    "anomaly": "daily_anomaly_results.csv",
    "securities": "securities.csv",

    # Tong hop thi truong va chat luong du lieu
    "market_summary": "daily_market_anomaly_summary.csv",
    "market_days": "backtest_market_wide_days.csv",
    "quality": "daily_data_quality_report.csv",
    "price_reconciliation": "price_reconciliation.csv",

    # Kiem chung mo hinh
    "episodes": "backtest_alert_episodes.csv",
    "baseline_performance": "backtest_baseline_performance.csv",
    "board_performance": "backtest_board_performance.csv",
    "bootstrap_ci": "backtest_bootstrap_ci.csv",
    "control_group": "backtest_control_group.csv",
    "backtest_quality": "backtest_data_quality.csv",
    "missing_t1": "backtest_missing_t1.csv",
    "signal_performance": "backtest_signal_performance.csv",
    "thresholds": "backtest_thresholds.csv",
}


# ============================================================
# 3. SNAPSHOT DANG DUOC CONG BO
# ============================================================

def get_active_manifest():
    """
    Doc active_dataset.json.

    Tra ve None neu:
    - Chua co manifest.
    - Manifest khong hop le.
    - Snapshot duoc khai bao khong ton tai.
    """

    if not ACTIVE_DATASET_FILE.exists():
        return None

    try:
        with open(
            ACTIVE_DATASET_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        snapshot_name = manifest.get("snapshot")

        if not snapshot_name:
            return None

        snapshot_dir = PUBLISHED_DIR / snapshot_name

        if not snapshot_dir.is_dir():
            return None

        return manifest

    except (OSError, json.JSONDecodeError, TypeError):
        return None


def get_active_dataset_dir():
    """
    Tra ve thu muc snapshot dang active.
    """

    manifest = get_active_manifest()

    if manifest is None:
        return None

    return PUBLISHED_DIR / manifest["snapshot"]


def get_dataset_source():
    """
    Xac dinh nguon du lieu.

    published:
        Doc toan bo du lieu tu snapshot active.

    legacy:
        Doc du lieu tu data_processed/csv khi chua co snapshot.
    """

    snapshot_dir = get_active_dataset_dir()

    if snapshot_dir is not None:
        return snapshot_dir, "published"

    return CSV_DIR, "legacy"


def resolve_data_path(filename):
    """
    Xac dinh duong dan CSV.

    Neu snapshot dang active nhung thieu file:
        Bao loi ngay, khong fallback sang CSV cu.

    Neu chua co snapshot:
        Doc tu data_processed/csv.
    """

    dataset_dir, source = get_dataset_source()

    path = dataset_dir / filename

    if not path.exists():

        if source == "published":
            raise FileNotFoundError(
                f"Snapshot dang cong bo bi thieu file: {filename}"
            )

        raise FileNotFoundError(
            f"Khong tim thay file du lieu: {filename}"
        )

    return path


# ============================================================
# 4. DOC CSV CO CACHE
# ============================================================

@st.cache_data(show_spinner=False)
def _read_csv_cached(
    file_path,
    modified_time_ns,
    file_size,
    usecols=None,
):
    """
    Cache CSV theo:
    - Duong dan file.
    - Thoi gian sua file.
    - Kich thuoc file.
    - Danh sach cot can doc.

    Khi file thay doi, cache se tao ket qua moi.
    """

    df = pd.read_csv(
        file_path,
        usecols=usecols,
        low_memory=False,
    )

    if "tradingDate" in df.columns:
        df["tradingDate"] = pd.to_datetime(
            df["tradingDate"],
            errors="coerce",
        )

    return df


def load_csv(filename, usecols=None):
    """
    Doc mot file CSV tu nguon du lieu dang active.
    """

    path = resolve_data_path(filename)

    file_stat = path.stat()

    return _read_csv_cached(
        str(path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
        usecols,
    )


# ============================================================
# 5. LAY DU LIEU THEO KEY
# ============================================================

def get_data(key, usecols=None):
    """
    Lay du lieu bang key trong DATA_FILES.

    Vi du:
        get_data("daily")
        get_data("anomaly")
        get_data("board_performance")
        get_data("bootstrap_ci")
    """

    if key not in DATA_FILES:
        raise ValueError(
            f"Loai du lieu khong hop le: {key}. "
            f"Cac key hien co: {', '.join(DATA_FILES.keys())}"
        )

    return load_csv(
        DATA_FILES[key],
        usecols=usecols,
    )


# ============================================================
# 6. CAC COT CAN THIET CHO TRANG CANH BAO
# ============================================================

ANOMALY_VIEW_COLUMNS = [
    "symbol",
    "tradingDate",
    "board",

    "priceChangePercentage",
    "stock_return",
    "adjusted_return",
    "market_median_return",

    "close_summary",
    "close_ohlcv",

    "totalMatch",
    "totalMatchValue",
    "volume",
    "value",

    "log_volume",
    "log_value",

    "mz_price",
    "mz_volume",
    "mz_value",

    "price_rolling_median",
    "price_rolling_mad",

    "volume_rolling_median",
    "volume_rolling_mad",

    "value_rolling_median",
    "value_rolling_mad",

    "price_anomaly",
    "volume_anomaly",
    "value_anomaly",
    "trading_activity_anomaly",

    "price_scorable",
    "trading_activity_scorable",

    "scorable_groups",
    "anomaly_count",
    "alert_level",

    "eligible_for_model",
    "data_quality_flag",

    "price_adjustment_suspect",
    "stock_return_source",
    "volume_reconciliation_status",

    "market_median_abs_return_pct",
    "market_volatility_threshold",
    "broad_market_volatility_day",
]


ANOMALY_REQUIRED_COLUMNS = [
    "symbol",
    "tradingDate",
    "board",
    "alert_level",
]


ANOMALY_BOOL_COLUMNS = [
    "price_anomaly",
    "volume_anomaly",
    "value_anomaly",
    "trading_activity_anomaly",
    "price_scorable",
    "trading_activity_scorable",
    "eligible_for_model",
    "price_adjustment_suspect",
    "broad_market_volatility_day",
]


ANOMALY_TEXT_COLUMNS = [
    "symbol",
    "tradingDate",
    "board",
    "alert_level",
    "data_quality_flag",
    "stock_return_source",
    "volume_reconciliation_status",
]


ANOMALY_NUMERIC_COLUMNS = [
    col
    for col in ANOMALY_VIEW_COLUMNS
    if col not in ANOMALY_TEXT_COLUMNS
    and col not in ANOMALY_BOOL_COLUMNS
]


LEVELS_WITH_SCORE = (
    "CANH_BAO",
    "THEO_DOI",
    "KHONG_CO_CANH_BAO",
)

LEVELS_WITH_SIGNAL = (
    "CANH_BAO",
    "THEO_DOI",
)


# ============================================================
# 7. HAM CHUAN HOA DU LIEU
# ============================================================

def _to_bool(series):
    """
    Chuyen du lieu boolean tu CSV ve bool.

    Cac gia tri khong nhan dien duoc duoc xem la False.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin([
            "true",
            "1",
            "1.0",
            "yes",
            "y",
        ])
    )


def _multiple_from_log(log_current, log_median):
    """
    Chuyen hai gia tri tren thang ln(1 + x)
    ve don vi goc, sau do tinh so lan so voi trung vi.

    Khong chia truc tiep log_volume cho
    volume_rolling_median.
    """

    current = np.expm1(log_current)
    median = np.expm1(log_median)

    result = current / median.where(median > 0)

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


# ============================================================
# 8. CHUAN HOA KET QUA CANH BAO
# ============================================================

def _prepare_anomaly_view(df):
    """
    Chuan hoa du lieu daily_anomaly_results.csv.

    Luu y:
    - Khong thay doi file CSV goc.
    - Khong xem thieu du lieu la khong co bat thuong.
    - Phan loai nhom tin hieu dua tren hai co nguon.
    - Khong suy dien nhom hoat dong tu rieng mz_volume/mz_value.
    """

    df = df.copy()

    # --------------------------------------------------------
    # 8.1. Kiem tra cot bat buoc
    # --------------------------------------------------------

    missing = [
        col
        for col in ANOMALY_REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "File ket qua canh bao thieu cot bat buoc: "
            + ", ".join(missing)
        )

    # --------------------------------------------------------
    # 8.2. Chuan hoa ngay giao dich
    # --------------------------------------------------------

    df["tradingDate"] = pd.to_datetime(
        df["tradingDate"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # 8.3. Chuan hoa cot text
    # --------------------------------------------------------

    for col, default in [
        ("symbol", ""),
        ("board", "UNKNOWN"),
        ("alert_level", "UNKNOWN"),
    ]:

        df[col] = (
            df[col]
            .fillna(default)
            .astype(str)
            .str.strip()
            .str.upper()
        )

    df = df.dropna(
        subset=["tradingDate"]
    )

    df = df[
        df["symbol"] != ""
    ]

    # Mot ma co phieu tren mot san trong mot phien.
    df = df.drop_duplicates(
        subset=[
            "tradingDate",
            "board",
            "symbol",
        ],
        keep="last",
    )

    # --------------------------------------------------------
    # 8.4. Chuan hoa cot so
    # --------------------------------------------------------

    for col in ANOMALY_NUMERIC_COLUMNS:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    # --------------------------------------------------------
    # 8.5. Chuan hoa cot boolean
    # --------------------------------------------------------

    for col in ANOMALY_BOOL_COLUMNS:

        if col in df.columns:
            df[col] = _to_bool(df[col])

    # --------------------------------------------------------
    # 8.6. Xac dinh co du lieu cham diem
    # --------------------------------------------------------

    if "scorable_groups" in df.columns:

        df["is_scorable"] = (
            pd.to_numeric(
                df["scorable_groups"],
                errors="coerce",
            )
            .fillna(0)
            > 0
        )

    else:

        df["is_scorable"] = df["alert_level"].isin(
            LEVELS_WITH_SCORE
        )

    # Trang thai co tin hieu canh bao.
    df["is_signal"] = df["alert_level"].isin(
        LEVELS_WITH_SIGNAL
    )

    # --------------------------------------------------------
    # 8.7. Phan loai nhom tin hieu
    # --------------------------------------------------------

    required_signal_columns = {
        "price_anomaly",
        "trading_activity_anomaly",
    }

    if required_signal_columns.issubset(df.columns):

        price_flag = df["price_anomaly"].fillna(False)
        activity_flag = df[
            "trading_activity_anomaly"
        ].fillna(False)

        group = np.select(
            [
                price_flag & activity_flag,
                price_flag & ~activity_flag,
                ~price_flag & activity_flag,
            ],
            [
                "Đồng thời cả hai nhóm",
                "Chỉ bất thường giá",
                "Chỉ bất thường hoạt động",
            ],
            default="Không có tín hiệu",
        )

        df["signal_group"] = np.where(
            df["is_scorable"],
            group,
            "Không đủ dữ liệu",
        )

    else:

        df["signal_group"] = np.where(
            df["is_scorable"],
            "Không có tín hiệu",
            "Không đủ dữ liệu",
        )

    # --------------------------------------------------------
    # 8.8. Tinh so lan volume so voi trung vi
    # --------------------------------------------------------

    if {
        "log_volume",
        "volume_rolling_median",
    }.issubset(df.columns):

        df["volume_vs_median"] = _multiple_from_log(
            df["log_volume"],
            df["volume_rolling_median"],
        )

    else:

        df["volume_vs_median"] = np.nan

    # --------------------------------------------------------
    # 8.9. Tinh so lan value so voi trung vi
    # --------------------------------------------------------

    if {
        "log_value",
        "value_rolling_median",
    }.issubset(df.columns):

        df["value_vs_median"] = _multiple_from_log(
            df["log_value"],
            df["value_rolling_median"],
        )

    else:

        df["value_vs_median"] = np.nan

    # --------------------------------------------------------
    # 8.10. Muc do bat thuong gia
    # --------------------------------------------------------

    if "mz_price" in df.columns:

        df["price_abs_mz"] = df["mz_price"].abs()

    else:

        df["price_abs_mz"] = np.nan

    # --------------------------------------------------------
    # 8.11. Muc do bat thuong hoat dong
    # --------------------------------------------------------

    activity_cols = [
        col
        for col in [
            "mz_volume",
            "mz_value",
        ]
        if col in df.columns
    ]

    if activity_cols:

        df["activity_max_mz"] = df[
            activity_cols
        ].max(axis=1)

    else:

        df["activity_max_mz"] = np.nan

    # --------------------------------------------------------
    # 8.12. Diem xep hang tong hop
    # --------------------------------------------------------

    df["rank_mz"] = df[
        [
            "price_abs_mz",
            "activity_max_mz",
        ]
    ].max(axis=1)

    # --------------------------------------------------------
    # 8.13. Sap xep ket qua
    # --------------------------------------------------------

    df = df.sort_values(
        [
            "tradingDate",
            "board",
            "symbol",
        ],
        ascending=[
            True,
            True,
            True,
        ],
    )

    return df.reset_index(drop=True)


# ============================================================
# 9. CACHE KET QUA CANH BAO DA CHUAN HOA
# ============================================================

@st.cache_resource(
    show_spinner="Đang tải kết quả cảnh báo..."
)
def _load_anomaly_view_cached(
    file_path,
    modified_time_ns,
    file_size,
):
    """
    Cache ket qua canh bao da chuan hoa.

    Su dung st.cache_resource de tranh tao nhieu ban sao
    cua DataFrame lon trong bo nho.

    Luu y:
    Khong sua truc tiep DataFrame tra ve.
    Neu can xu ly them, su dung df.copy().
    """

    header = pd.read_csv(
        file_path,
        nrows=0,
    ).columns

    usecols = [
        col
        for col in ANOMALY_VIEW_COLUMNS
        if col in header
    ]

    dtype = {
        col: str
        for col in ANOMALY_TEXT_COLUMNS
        if col in usecols
    }

    df = pd.read_csv(
        file_path,
        usecols=usecols,
        dtype=dtype,
        low_memory=False,
    )

    return _prepare_anomaly_view(df)


def get_anomaly_view():
    """
    Lay ket qua canh bao da chuan hoa.

    Cac trang dashboard dung chung ham nay.

    Neu can loc, them cot hoac thay doi du lieu:
        df = get_anomaly_view().copy()
    """

    path = resolve_data_path(
        DATA_FILES["anomaly"]
    )

    file_stat = path.stat()

    return _load_anomaly_view_cached(
        str(path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )


# ============================================================
# 10. CAC NGAY GIAO DICH CO TRONG DU LIEU
# ============================================================

def get_available_trading_dates():
    """
    Lay danh sach ngay giao dich co trong ket qua canh bao.
    """

    df = get_anomaly_view()

    return pd.DatetimeIndex(
        df["tradingDate"].dropna().unique()
    ).sort_values()


# ============================================================
# 11. NGAY GIAO DICH MOI NHAT
# ============================================================

def get_latest_trading_date():
    """
    Lay ngay giao dich moi nhat trong du lieu anomaly.
    """

    try:

        dates = get_anomaly_view()[
            "tradingDate"
        ].dropna()

    except Exception:

        df = get_data(
            "anomaly",
            usecols=["tradingDate"],
        )

        dates = pd.to_datetime(
            df["tradingDate"],
            errors="coerce",
        ).dropna()

    if dates.empty:
        return None

    return dates.max()


# ============================================================
# 12. THOI GIAN CAP NHAT FILE
# ============================================================

def get_file_update_time(filename):
    """
    Thoi gian sua file theo mui gio Viet Nam.
    """

    path = resolve_data_path(filename)

    return datetime.fromtimestamp(
        path.stat().st_mtime,
        tz=VN_TZ,
    )


# ============================================================
# 13. TRANG THAI TUNG FILE DU LIEU
# ============================================================

def get_file_status(key):
    """
    Kiem tra mot file theo key trong DATA_FILES.
    """

    if key not in DATA_FILES:
        raise ValueError(
            f"Loai du lieu khong hop le: {key}"
        )

    filename = DATA_FILES[key]

    try:

        path = resolve_data_path(filename)

    except FileNotFoundError:

        return {
            "key": key,
            "exists": False,
            "filename": filename,
            "size_mb": None,
            "updated_at": None,
        }

    stat = path.stat()

    return {
        "key": key,
        "exists": True,
        "filename": filename,
        "size_mb": round(
            stat.st_size / (1024 * 1024),
            2,
        ),
        "updated_at": datetime.fromtimestamp(
            stat.st_mtime,
            tz=VN_TZ,
        ),
    }


def get_all_file_status():
    """
    Kiem tra trang thai tat ca file du lieu trong DATA_FILES.

    Ham nay phuc vu:
    - Trang tong quan.
    - Trang phuong phap va gioi han.
    - Kiem tra snapshot.
    """

    results = []

    for key in DATA_FILES:

        status = get_file_status(key)

        results.append(status)

    return pd.DataFrame(results)


# ============================================================
# 14. TRANG THAI SNAPSHOT
# ============================================================

def get_dashboard_dataset_status():
    """
    Thong tin snapshot dang duoc dashboard su dung.
    """

    manifest = get_active_manifest()

    if manifest is not None:

        snapshot_name = manifest.get("snapshot")

        snapshot_dir = PUBLISHED_DIR / snapshot_name

        expected_files = manifest.get(
            "files",
            [],
        )

        missing_files = [
            filename
            for filename in expected_files
            if not (snapshot_dir / filename).exists()
        ]

        return {
            "source": "published",
            "snapshot": snapshot_name,
            "published_at": manifest.get("published_at"),
            "expected_files": len(expected_files),
            "missing_files": missing_files,
            "is_complete": len(missing_files) == 0,
        }

    return {
        "source": "legacy",
        "snapshot": None,
        "published_at": None,
        "expected_files": 0,
        "missing_files": [],
        "is_complete": None,
    }


# ============================================================
# 15. TRANG THAI DASHBOARD
# ============================================================

def get_dashboard_status():
    """
    Tong hop trang thai du lieu cho header/dashboard.

    Khong dong nghia voi viec pipeline dang chay.
    Ham nay chi kiem tra nguon du lieu da cong bo.
    """

    latest_date = None

    try:
        latest_date = get_latest_trading_date()

    except Exception:
        pass

    dataset_status = get_dashboard_dataset_status()

    try:
        anomaly_file_status = get_file_status("anomaly")

    except Exception:
        anomaly_file_status = {
            "key": "anomaly",
            "exists": False,
            "filename": DATA_FILES["anomaly"],
            "size_mb": None,
            "updated_at": None,
        }

    try:
        daily_file_status = get_file_status("daily")

    except Exception:
        daily_file_status = {
            "key": "daily",
            "exists": False,
            "filename": DATA_FILES["daily"],
            "size_mb": None,
            "updated_at": None,
        }

    return {
        "latest_trading_date": latest_date,

        "anomaly_file": anomaly_file_status,
        "daily_file": daily_file_status,

        "window": MODEL_WINDOW,
        "min_observations": MODEL_MIN_OBSERVATIONS,
        "threshold": MODEL_THRESHOLD,

        "timezone": "Asia/Ho_Chi_Minh",

        "dataset_source": dataset_status["source"],
        "snapshot": dataset_status["snapshot"],
        "published_at": dataset_status["published_at"],

        "snapshot_expected_files": dataset_status[
            "expected_files"
        ],

        "snapshot_missing_files": dataset_status[
            "missing_files"
        ],

        "snapshot_complete": dataset_status[
            "is_complete"
        ],
    }
