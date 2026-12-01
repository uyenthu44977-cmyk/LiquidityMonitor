
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from services.data_loader import get_data
from components.charts import render_plotly_chart


# =========================================================
# CONSTANTS
# =========================================================

BOARD_ORDER = ["HOSE", "HNX", "UPCOM"]

BOARD_COLORS = {
    "HOSE": "#2563EB",
    "HNX": "#0D9488",
    "UPCOM": "#D97706",
}

SIGNAL_LABELS = {
    "PRICE_ONLY": "Chỉ bất thường giá",
    "ACTIVITY_ONLY": "Chỉ bất thường hoạt động",
    "BOTH": "Đồng thời cả hai nhóm",
}

ALERT_LABELS = {
    "THEO_DOI": "Theo dõi",
    "CANH_BAO": "Cảnh báo",
}

GROUP_LABELS = {
    "ALERT": "Có cảnh báo",
    "NO_ALERT": "Không cảnh báo",
    "INSUFFICIENT_DATA": "Không đủ dữ liệu",
    "BASELINE_SIGNAL": "Baseline có tín hiệu",
    "BASELINE_NO_SIGNAL": "Baseline không có tín hiệu",
}

METRIC_LABELS = {
    "P1": "P1 - Nhóm cảnh báo",
    "P0": "P0 - Nhóm không cảnh báo",
    "RISK_RATIO": "Risk Ratio",
    "RISK_DIFFERENCE": "Risk Difference",
}


# =========================================================
# BASIC HELPERS
# =========================================================

def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def to_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return numeric(series).fillna(0).astype(bool)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def format_number(value, decimals=0):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_pct(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:.{decimals}f}%"


def format_rate(value, decimals=2):
    """Format a rate stored as a proportion."""
    if pd.isna(value):
        return "N/A"

    return f"{value * 100:.{decimals}f}%"


def format_date(value):
    if pd.isna(value):
        return "N/A"

    return pd.to_datetime(value).strftime("%d/%m/%Y")


def safe_download_csv(df, filename):
    if df is None or df.empty:
        st.info("Không có dữ liệu để tải xuống.")
        return

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Tải dữ liệu CSV",
        data=csv,
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}",
    )


def load_table(key):
    try:
        df = get_data(key)

        if df is None:
            return pd.DataFrame()

        return df.copy()

    except Exception as error:
        st.warning(f"Không thể đọc dữ liệu `{key}`: {error}")
        return pd.DataFrame()


def require_columns(df, columns, table_name):
    missing = [col for col in columns if col not in df.columns]

    if missing:
        st.error(
            f"Bảng `{table_name}` thiếu các cột bắt buộc: "
            + ", ".join(missing)
        )
        return False

    return True


# =========================================================
# PREPARE DATA
# =========================================================

def prepare_episodes(df):
    if df is None or df.empty:
        return pd.DataFrame()

    required = [
        "symbol",
        "tradingDate",
        "board",
        "alert_level",
        "signal_type",
        "is_alert",
        "t1_evaluable",
        "large_move_t1",
    ]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    result = df.copy()

    result["tradingDate"] = pd.to_datetime(
        result["tradingDate"],
        errors="coerce"
    )

    result["board"] = (
        result["board"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    result["symbol"] = (
        result["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    for col in ["is_alert", "t1_evaluable", "large_move_t1"]:
        result[col] = to_bool(result[col])

    for col in [
        "close_summary",
        "close_ohlcv",
        "stock_return",
        "adjusted_return",
        "volume",
        "value",
        "mz_price",
        "mz_volume",
        "mz_value",
        "large_move_threshold",
    ]:
        if col in result.columns:
            result[col] = numeric(result[col])

    result = result.dropna(
        subset=["tradingDate", "symbol", "board"]
    )

    result = result[result["is_alert"]].copy()

    result["signal_label"] = (
        result["signal_type"]
        .map(SIGNAL_LABELS)
        .fillna(result["signal_type"].astype(str))
    )

    result["alert_label"] = (
        result["alert_level"]
        .map(ALERT_LABELS)
        .fillna(result["alert_level"].astype(str))
    )

    result["evaluation_label"] = np.select(
        [
            result["t1_evaluable"] & result["large_move_t1"],
            result["t1_evaluable"] & ~result["large_move_t1"],
            ~result["t1_evaluable"],
        ],
        [
            "Được xác nhận T+1",
            "Không được xác nhận T+1",
            "Không đủ dữ liệu T+1",
        ],
        default="Không xác định",
    )

    result["episode_start"] = (
        to_bool(result["episode_start"])
        if "episode_start" in result.columns
        else True
    )

    return result.sort_values(
        ["tradingDate", "symbol"]
    ).reset_index(drop=True)


def prepare_market_days(df):
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if "tradingDate" not in result.columns:
        return pd.DataFrame()

    result["tradingDate"] = pd.to_datetime(
        result["tradingDate"],
        errors="coerce"
    )

    numeric_columns = [
        "total_stocks",
        "valid_data_stocks",
        "price_scorable_stocks",
        "price_anomaly_count",
        "activity_scorable_stocks",
        "activity_anomaly_count",
        "total_alerts",
        "watch_count",
        "warning_count",
        "insufficient_data_count",
        "no_alert_count",
        "price_anomaly_pct",
        "activity_anomaly_pct",
        "market_median_abs_return_pct",
        "market_volatility_threshold",
        "market_wide_threshold",
    ]

    for col in numeric_columns:
        if col in result.columns:
            result[col] = numeric(result[col])

    for col in [
        "broad_market_volatility_day",
        "market_wide_volatility_day",
    ]:
        if col in result.columns:
            result[col] = to_bool(result[col])

    return result.dropna(
        subset=["tradingDate"]
    ).sort_values("tradingDate")


def prepare_summary_table(df):
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if "board" in result.columns:
        result["board"] = (
            result["board"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    return result


# =========================================================
# FILTER HELPERS
# =========================================================

def filter_by_board(df, selected_board):
    if df is None or df.empty:
        return pd.DataFrame()

    if selected_board == "Tất cả":
        return df.copy()

    if "board" not in df.columns:
        return df.copy()

    return df[df["board"] == selected_board].copy()


def filter_by_date(df, start_date, end_date):
    if df is None or df.empty:
        return pd.DataFrame()

    if "tradingDate" not in df.columns:
        return df.copy()

    dates = pd.to_datetime(df["tradingDate"], errors="coerce")

    mask = (
        (dates >= pd.Timestamp(start_date))
        & (dates <= pd.Timestamp(end_date))
    )

    return df.loc[mask].copy()


# =========================================================
# SUMMARY CALCULATIONS
# =========================================================

def calculate_episode_summary(df):
    if df is None or df.empty:
        return {
            "total": 0,
            "evaluable": 0,
            "confirmed": 0,
            "not_confirmed": 0,
            "missing": 0,
            "confirmation_rate": np.nan,
            "coverage_rate": np.nan,
        }

    total = len(df)

    evaluable = int(df["t1_evaluable"].sum())

    confirmed = int(
        (
            df["t1_evaluable"]
            & df["large_move_t1"]
        ).sum()
    )

    not_confirmed = int(
        (
            df["t1_evaluable"]
            & ~df["large_move_t1"]
        ).sum()
    )

    missing = total - evaluable

    confirmation_rate = (
        confirmed / evaluable
        if evaluable > 0
        else np.nan
    )

    coverage_rate = (
        evaluable / total
        if total > 0
        else np.nan
    )

    return {
        "total": total,
        "evaluable": evaluable,
        "confirmed": confirmed,
        "not_confirmed": not_confirmed,
        "missing": missing,
        "confirmation_rate": confirmation_rate,
        "coverage_rate": coverage_rate,
    }


def build_control_summary(df):
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    required = [
        "board",
        "group",
        "observations",
        "confirmed_t1",
        "not_confirmed_t1",
        "confirmed_rate_pct",
    ]

    if not require_columns(result, required, "control_group"):
        return pd.DataFrame()

    result["observations"] = numeric(result["observations"])
    result["confirmed_t1"] = numeric(result["confirmed_t1"])
    result["not_confirmed_t1"] = numeric(
        result["not_confirmed_t1"]
    )
    result["confirmed_rate_pct"] = numeric(
        result["confirmed_rate_pct"]
    )

    return result


def calculate_risk_ratio(p1, p0):
    if pd.isna(p1) or pd.isna(p0) or p0 == 0:
        return np.nan

    return p1 / p0


# =========================================================
# CHART HELPERS
# =========================================================

def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=25, r=25, t=55, b=30),
        font=dict(
            family="Arial",
            size=12,
            color="#334155"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
    )

    return fig


# =========================================================
# SECTION 1: VALIDATION SETTINGS
# =========================================================

def render_validation_settings(thresholds):
    st.subheader("1. THIẾT LẬP KIỂM CHỨNG")

    if thresholds.empty:
        st.warning("Không có dữ liệu ngưỡng kiểm chứng.")
        return

    first = thresholds.iloc[0]

    train_end = pd.to_datetime(
        first.get("train_end"),
        errors="coerce"
    )

    test_start = pd.to_datetime(
        first.get("test_start"),
        errors="coerce"
    )

    cols = st.columns(4)

    cols[0].metric(
        "Phương pháp",
        "Modified Z-score"
    )

    cols[1].metric(
        "Cửa sổ lịch sử",
        "60 phiên"
    )

    cols[2].metric(
        "Ngưỡng phát hiện",
        "±3,5"
    )

    cols[3].metric(
        "Tối thiểu lịch sử",
        "40 phiên"
    )

    st.markdown("**Phân chia tập dữ liệu**")

    split_cols = st.columns(2)

    split_cols[0].metric(
        "Kết thúc tập huấn luyện",
        format_date(train_end)
    )

    split_cols[1].metric(
        "Bắt đầu tập kiểm chứng",
        format_date(test_start)
    )

    display = thresholds.copy()

    display["large_move_threshold"] = numeric(
        display["large_move_threshold"]
    )

    display = display.rename(
        columns={
            "board": "Sàn",
            "large_move_threshold": "Ngưỡng biến động T+1 (%)",
            "quantile": "Phân vị",
            "threshold_source": "Nguồn ngưỡng",
            "train_end": "Kết thúc train",
            "test_start": "Bắt đầu test",
            "large_move_quantile": "Phân vị biến động",
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Ngưỡng biến động T+1 được xác định theo phân vị 95% "
        "trên tập huấn luyện (TRAIN_ONLY), sau đó áp dụng cho "
        "tập kiểm chứng. Ngưỡng được phân biệt theo từng sàn."
    )


# =========================================================
# SECTION 2: T+1 EVALUATION
# =========================================================

def render_t1_results(episodes):
    st.subheader("2. KẾT QUẢ ĐÁNH GIÁ T+1")

    summary = calculate_episode_summary(episodes)

    cols = st.columns(5)

    cols[0].metric(
        "Tổng đợt cảnh báo",
        format_number(summary["total"])
    )

    cols[1].metric(
        "Đánh giá được T+1",
        format_number(summary["evaluable"])
    )

    cols[2].metric(
        "Được xác nhận T+1",
        format_number(summary["confirmed"])
    )

    cols[3].metric(
        "Thiếu dữ liệu T+1",
        format_number(summary["missing"])
    )

    cols[4].metric(
        "Tỷ lệ xác nhận",
        format_rate(summary["confirmation_rate"])
    )

    if summary["total"] == 0:
        st.info("Không có đợt cảnh báo trong phạm vi lọc.")
        return

    left, right = st.columns(2)

    with left:
        coverage = pd.DataFrame({
            "Trạng thái": [
                "Đánh giá được T+1",
                "Thiếu dữ liệu T+1",
            ],
            "Số lượng": [
                summary["evaluable"],
                summary["missing"],
            ],
        })

        fig = px.pie(
            coverage,
            names="Trạng thái",
            values="Số lượng",
            hole=0.55,
            title="Mức độ bao phủ dữ liệu T+1",
            color="Trạng thái",
            color_discrete_map={
                "Đánh giá được T+1": "#0D9488",
                "Thiếu dữ liệu T+1": "#CBD5E1",
            },
        )

        render_plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:
        outcomes = pd.DataFrame({
            "Kết quả": [
                "Được xác nhận T+1",
                "Không được xác nhận T+1",
                "Không đủ dữ liệu T+1",
            ],
            "Số lượng": [
                summary["confirmed"],
                summary["not_confirmed"],
                summary["missing"],
            ],
        })

        fig = px.bar(
            outcomes,
            x="Kết quả",
            y="Số lượng",
            text="Số lượng",
            title="Phân bố kết quả đánh giá",
            color="Kết quả",
            color_discrete_map={
                "Được xác nhận T+1": "#0D9488",
                "Không được xác nhận T+1": "#D97706",
                "Không đủ dữ liệu T+1": "#CBD5E1",
            },
        )

        fig.update_traces(textposition="outside")

        render_plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.info(
        f"Trong {summary['evaluable']:,} đợt có thể đánh giá T+1, "
        f"{summary['confirmed']:,} đợt được xác nhận "
        f"({format_rate(summary['confirmation_rate'])}). "
        f"Tỷ lệ này chỉ phản ánh mức độ xuất hiện biến động lớn "
        "ở phiên kế tiếp theo tiêu chí kiểm chứng, không phải "
        "độ chính xác dự báo giá hoặc xác suất sinh lời."
    )


# =========================================================
# SECTION 3: P1 / P0
# =========================================================

def render_p1_p0(control, bootstrap, selected_board):
    st.subheader("3. SO SÁNH NHÓM CẢNH BÁO VÀ NHÓM KHÔNG CẢNH BÁO")

    if control.empty:
        st.warning("Không có bảng đối chứng P1/P0.")
        return

    data = control[
        control["analysis"] == "P1_P0"
    ].copy()

    data = filter_by_board(data, selected_board)

    if data.empty:
        st.info("Không có dữ liệu P1/P0 theo bộ lọc.")
        return

    alert = data[data["group"] == "ALERT"].copy()
    no_alert = data[data["group"] == "NO_ALERT"].copy()

    merged = alert.merge(
        no_alert,
        on="board",
        suffixes=("_alert", "_no_alert")
    )

    if merged.empty:
        st.info("Không đủ dữ liệu để so sánh hai nhóm.")
        return

    merged["P1"] = (
        merged["confirmed_t1_alert"]
        / merged["observations_alert"]
    )

    merged["P0"] = (
        merged["confirmed_t1_no_alert"]
        / merged["observations_no_alert"]
    )

    merged["Risk Ratio"] = merged.apply(
        lambda row: calculate_risk_ratio(
            row["P1"],
            row["P0"]
        ),
        axis=1
    )

    merged["Risk Difference"] = (
        merged["P1"] - merged["P0"]
    )

    cols = st.columns(3)

    if len(merged) == 1:
        row = merged.iloc[0]

        cols[0].metric(
            "P1 - Nhóm cảnh báo",
            format_rate(row["P1"])
        )

        cols[1].metric(
            "P0 - Nhóm không cảnh báo",
            format_rate(row["P0"])
        )

        cols[2].metric(
            "Risk Ratio",
            format_number(row["Risk Ratio"], 2)
        )
    else:
        overall_alert = alert["confirmed_t1"].sum() / alert["observations"].sum()
        overall_no_alert = (
            no_alert["confirmed_t1"].sum()
            / no_alert["observations"].sum()
        )

        cols[0].metric(
            "P1 - Nhóm cảnh báo",
            format_rate(overall_alert)
        )

        cols[1].metric(
            "P0 - Nhóm không cảnh báo",
            format_rate(overall_no_alert)
        )

        cols[2].metric(
            "Risk Ratio tổng hợp",
            format_number(
                calculate_risk_ratio(
                    overall_alert,
                    overall_no_alert
                ),
                2
            )
        )

    chart_data = merged.melt(
        id_vars=["board"],
        value_vars=["P1", "P0"],
        var_name="Nhóm",
        value_name="Tỷ lệ"
    )

    chart_data["Tỷ lệ (%)"] = chart_data["Tỷ lệ"] * 100

    fig = px.bar(
        chart_data,
        x="board",
        y="Tỷ lệ (%)",
        color="Nhóm",
        barmode="group",
        text=chart_data["Tỷ lệ (%)"].map(
            lambda x: f"{x:.2f}%"
        ),
        title="Tỷ lệ xác nhận T+1: nhóm cảnh báo và nhóm không cảnh báo",
        color_discrete_map={
            "P1": "#D97706",
            "P0": "#0D9488",
        },
    )

    fig.update_traces(textposition="outside")

    render_plotly_chart(
        chart_layout(fig),
        use_container_width=True
    )

    display = merged[
        [
            "board",
            "observations_alert",
            "confirmed_t1_alert",
            "P1",
            "observations_no_alert",
            "confirmed_t1_no_alert",
            "P0",
            "Risk Ratio",
            "Risk Difference",
        ]
    ].copy()

    display = display.rename(
        columns={
            "board": "Sàn",
            "observations_alert": "Số quan sát cảnh báo",
            "confirmed_t1_alert": "Xác nhận T+1 - cảnh báo",
            "P1": "P1",
            "observations_no_alert": "Số quan sát không cảnh báo",
            "confirmed_t1_no_alert": "Xác nhận T+1 - không cảnh báo",
            "P0": "P0",
            "Risk Ratio": "Risk Ratio",
            "Risk Difference": "Risk Difference",
        }
    )

    display["P1"] = display["P1"].map(format_rate)
    display["P0"] = display["P0"].map(format_rate)
    display["Risk Difference"] = display[
        "Risk Difference"
    ].map(format_rate)

    display["Risk Ratio"] = display[
        "Risk Ratio"
    ].map(lambda x: format_number(x, 3))

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    # Bootstrap interval for RR
    if not bootstrap.empty:
        boot = bootstrap.copy()
        boot = filter_by_board(boot, selected_board)

        rr = boot[
            boot["metric"] == "RISK_RATIO"
        ].copy()

        if not rr.empty:
            st.markdown("**Khoảng tin cậy Bootstrap 95% của Risk Ratio**")

            rr["estimate"] = numeric(rr["estimate"])
            rr["bootstrap_ci95_low"] = numeric(
                rr["bootstrap_ci95_low"]
            )
            rr["bootstrap_ci95_high"] = numeric(
                rr["bootstrap_ci95_high"]
            )

            rr["label"] = rr["board"]

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=rr["estimate"],
                    y=rr["label"],
                    mode="markers",
                    marker=dict(
                        size=11,
                        color="#2563EB"
                    ),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(
                            rr["bootstrap_ci95_high"]
                            - rr["estimate"]
                        ),
                        arrayminus=(
                            rr["estimate"]
                            - rr["bootstrap_ci95_low"]
                        ),
                        thickness=2,
                        width=6,
                    ),
                    name="Risk Ratio",
                )
            )

            fig.add_vline(
                x=1,
                line_dash="dash",
                line_color="#64748B",
                annotation_text="RR = 1"
            )

            fig.update_layout(
                title="Risk Ratio và khoảng tin cậy Bootstrap 95%",
                xaxis_title="Risk Ratio",
                yaxis_title="Sàn",
            )

            render_plotly_chart(
                chart_layout(fig, 300),
                use_container_width=True
            )

            st.caption(
                "Khoảng tin cậy được lấy từ kết quả bootstrap đã tính "
                "sẵn, với 5.000 lần lặp và đơn vị lấy mẫu theo ngày giao dịch."
            )

    st.caption(
        "P1 = tỷ lệ xác nhận T+1 của nhóm ALERT. "
        "P0 = tỷ lệ xác nhận T+1 của nhóm NO_ALERT. "
        "Risk Ratio = P1/P0. Giá trị lớn hơn 1 cho thấy tỷ lệ xác nhận "
        "ở nhóm cảnh báo cao hơn nhóm không cảnh báo trong mẫu kiểm chứng. "
        "Đây không phải bằng chứng về quan hệ nhân quả."
    )


# =========================================================
# SECTION 4: BASELINE
# =========================================================

def render_baseline(baseline, selected_board):
    st.subheader("4. SO SÁNH VỚI BASELINE")

    if baseline.empty:
        st.warning("Không có dữ liệu baseline.")
        return

    data = baseline.copy()

    data = data[
        data["analysis"] == "BASELINE"
    ]

    data = filter_by_board(data, selected_board)

    if data.empty:
        st.info("Không có dữ liệu baseline theo bộ lọc.")
        return

    data["confirmed_rate_pct"] = numeric(
        data["confirmed_rate_pct"]
    )

    data["group_label"] = (
        data["group"]
        .map(GROUP_LABELS)
        .fillna(data["group"])
    )

    fig = px.bar(
        data,
        x="board",
        y="confirmed_rate_pct",
        color="group_label",
        barmode="group",
        text=data["confirmed_rate_pct"].map(
            lambda x: f"{x:.2f}%"
        ),
        title="Tỷ lệ xác nhận T+1 theo nhóm baseline",
        labels={
            "board": "Sàn",
            "confirmed_rate_pct": "Tỷ lệ xác nhận T+1 (%)",
            "group_label": "Nhóm",
        },
        color_discrete_sequence=[
            "#D97706",
            "#0D9488",
        ],
    )

    fig.update_traces(textposition="outside")

    render_plotly_chart(
        chart_layout(fig),
        use_container_width=True
    )

    display = data[
        [
            "board",
            "group_label",
            "observations",
            "confirmed_t1",
            "not_confirmed_t1",
            "confirmed_rate_pct",
            "wilson_ci95_low_pct",
            "wilson_ci95_high_pct",
        ]
    ].copy()

    display = display.rename(
        columns={
            "board": "Sàn",
            "group_label": "Nhóm baseline",
            "observations": "Số quan sát",
            "confirmed_t1": "Xác nhận T+1",
            "not_confirmed_t1": "Không xác nhận T+1",
            "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
            "wilson_ci95_low_pct": "Wilson CI thấp (%)",
            "wilson_ci95_high_pct": "Wilson CI cao (%)",
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Baseline là một phân tích riêng với cách xác định nhóm "
        "BASELINE_SIGNAL và BASELINE_NO_SIGNAL. Không đồng nhất "
        "hai nhóm này với ALERT và NO_ALERT trong phép so sánh P1/P0."
    )


# =========================================================
# SECTION 5: BOARD AND SIGNAL PERFORMANCE
# =========================================================

def render_board_signal_performance(
    board_performance,
    signal_performance,
    selected_board,
):
    st.subheader("5. HIỆU QUẢ THEO SÀN VÀ NHÓM TÍN HIỆU")

    if not board_performance.empty:
        board_data = filter_by_board(
            board_performance,
            selected_board
        )

        board_data["confirmed_rate_pct"] = numeric(
            board_data["confirmed_rate_pct"]
        )

        fig = px.bar(
            board_data,
            x="board",
            y="confirmed_rate_pct",
            text=board_data["confirmed_rate_pct"].map(
                lambda x: f"{x:.2f}%"
            ),
            color="board",
            color_discrete_map=BOARD_COLORS,
            title="Tỷ lệ xác nhận T+1 theo sàn",
            labels={
                "board": "Sàn",
                "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
            },
        )

        fig.update_traces(textposition="outside")

        render_plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

        display = board_data.rename(
            columns={
                "board": "Sàn",
                "evaluated_episodes": "Đợt đánh giá được",
                "confirmed_t1": "Được xác nhận",
                "not_confirmed_t1": "Không xác nhận",
                "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
                "wilson_ci95_low_pct": "Wilson CI thấp (%)",
                "wilson_ci95_high_pct": "Wilson CI cao (%)",
            }
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

    if signal_performance.empty:
        return

    st.markdown("**Hiệu quả theo nhóm tín hiệu**")

    signal_data = filter_by_board(
        signal_performance,
        selected_board
    ).copy()

    signal_data["confirmed_rate_pct"] = numeric(
        signal_data["confirmed_rate_pct"]
    )

    signal_data["signal_label"] = (
        signal_data["signal_type"]
        .map(SIGNAL_LABELS)
        .fillna(signal_data["signal_type"])
    )

    signal_data["alert_label"] = (
        signal_data["alert_level"]
        .map(ALERT_LABELS)
        .fillna(signal_data["alert_level"])
    )

    fig = px.bar(
        signal_data,
        x="board",
        y="confirmed_rate_pct",
        color="signal_label",
        barmode="group",
        text=signal_data["confirmed_rate_pct"].map(
            lambda x: f"{x:.2f}%"
        ),
        facet_col="alert_label",
        title="Tỷ lệ xác nhận T+1 theo nhóm tín hiệu và cấp độ",
        labels={
            "board": "Sàn",
            "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
            "signal_label": "Nhóm tín hiệu",
            "alert_label": "Cấp độ",
        },
        color_discrete_sequence=[
            "#2563EB",
            "#0D9488",
            "#D97706",
        ],
    )

    fig.update_traces(textposition="outside")

    render_plotly_chart(
        chart_layout(fig, 420),
        use_container_width=True
    )

    display = signal_data[
        [
            "board",
            "alert_level",
            "signal_type",
            "evaluated_episodes",
            "confirmed_t1",
            "not_confirmed_t1",
            "confirmed_rate_pct",
            "wilson_ci95_low_pct",
            "wilson_ci95_high_pct",
        ]
    ].rename(
        columns={
            "board": "Sàn",
            "alert_level": "Cấp độ",
            "signal_type": "Nhóm tín hiệu",
            "evaluated_episodes": "Đợt đánh giá được",
            "confirmed_t1": "Được xác nhận",
            "not_confirmed_t1": "Không xác nhận",
            "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
            "wilson_ci95_low_pct": "Wilson CI thấp (%)",
            "wilson_ci95_high_pct": "Wilson CI cao (%)",
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Các tỷ lệ được tính trên số đợt có thể đánh giá T+1 "
        "trong từng nhóm. Nhóm BOTH có số quan sát nhỏ hơn, "
        "nên cần thận trọng khi diễn giải."
    )


# =========================================================
# SECTION 6: BOOTSTRAP
# =========================================================

def render_bootstrap(bootstrap, selected_board):
    st.subheader("6. ĐỘ ỔN ĐỊNH KẾT QUẢ - BOOTSTRAP")

    if bootstrap.empty:
        st.warning("Không có dữ liệu bootstrap.")
        return

    data = filter_by_board(
        bootstrap,
        selected_board
    ).copy()

    required = [
        "board",
        "metric",
        "estimate",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
    ]

    if not require_columns(data, required, "bootstrap_ci"):
        return

    for col in [
        "estimate",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
    ]:
        data[col] = numeric(data[col])

    metric_order = [
        "P1",
        "P0",
        "RISK_RATIO",
        "RISK_DIFFERENCE",
    ]

    data["metric"] = pd.Categorical(
        data["metric"],
        categories=metric_order,
        ordered=True
    )

    data = data.sort_values(
        ["metric", "board"]
    )

    data["metric_label"] = (
        data["metric"]
        .astype(str)
        .map(METRIC_LABELS)
    )

    fig = go.Figure()

    for metric in metric_order:
        subset = data[
            data["metric"].astype(str) == metric
        ]

        if subset.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=subset["estimate"],
                y=subset["board"],
                mode="markers",
                name=METRIC_LABELS[metric],
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(
                        subset["bootstrap_ci95_high"]
                        - subset["estimate"]
                    ),
                    arrayminus=(
                        subset["estimate"]
                        - subset["bootstrap_ci95_low"]
                    ),
                    thickness=2,
                    width=5,
                ),
            )
        )

    fig.update_layout(
        title="Ước lượng và khoảng tin cậy Bootstrap 95%",
        xaxis_title="Giá trị ước lượng",
        yaxis_title="Sàn",
    )

    render_plotly_chart(
        chart_layout(fig, 420),
        use_container_width=True
    )

    display = data.rename(
        columns={
            "board": "Sàn",
            "metric_label": "Chỉ tiêu",
            "estimate": "Ước lượng",
            "bootstrap_ci95_low": "CI 95% thấp",
            "bootstrap_ci95_high": "CI 95% cao",
            "bootstrap_repeats_requested": "Số lần yêu cầu",
            "bootstrap_repeats_used": "Số lần thực hiện",
            "bootstrap_unit": "Đơn vị bootstrap",
            "random_seed": "Random seed",
        }
    )

    display_columns = [
        col for col in [
            "Sàn",
            "Chỉ tiêu",
            "Ước lượng",
            "CI 95% thấp",
            "CI 95% cao",
            "Số lần yêu cầu",
            "Số lần thực hiện",
            "Đơn vị bootstrap",
            "Random seed",
        ]
        if col in display.columns
    ]

    st.dataframe(
        display[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Bootstrap sử dụng 5.000 lần lặp, đơn vị lấy mẫu là ngày "
        "giao dịch (TRADING_DATE), random seed = 42. "
        "Khoảng tin cậy phản ánh độ bất định của ước lượng "
        "theo phương pháp lấy mẫu được sử dụng."
    )


# =========================================================
# SECTION 7: DATA QUALITY AND MISSING T+1
# =========================================================

def render_data_quality(quality, missing_t1, selected_board):
    st.subheader("7. CHẤT LƯỢNG DỮ LIỆU VÀ THIẾU T+1")

    left, right = st.columns(2)

    with left:
        st.markdown("**Các chỉ tiêu chất lượng dữ liệu**")

        if quality.empty:
            st.info("Không có bảng chất lượng dữ liệu.")
        else:
            data = filter_by_board(
                quality,
                selected_board
            ).copy()

            for col in [
                "total_rows",
                "flagged_rows",
                "flagged_pct",
            ]:
                if col in data.columns:
                    data[col] = numeric(data[col])

            # Audit the published percentage against counts.
            data["calculated_pct"] = np.where(
                data["total_rows"] > 0,
                data["flagged_rows"] / data["total_rows"] * 100,
                np.nan,
            )

            data["pct_difference"] = (
                data["flagged_pct"] - data["calculated_pct"]
            )

            data["pct_check"] = np.where(
                data["pct_difference"].abs() > 0.05,
                "Cần kiểm tra mẫu số",
                "Phù hợp",
            )

            display = data.rename(
                columns={
                    "metric": "Chỉ tiêu",
                    "board": "Sàn",
                    "total_rows": "Tổng số dòng",
                    "flagged_rows": "Số dòng gắn cờ",
                    "flagged_pct": "Tỷ lệ nguồn (%)",
                    "calculated_pct": "Tỷ lệ tính từ số đếm (%)",
                    "pct_check": "Kiểm tra",
                }
            )

            st.dataframe(
                display[
                    [
                        "Chỉ tiêu",
                        "Sàn",
                        "Tổng số dòng",
                        "Số dòng gắn cờ",
                        "Tỷ lệ nguồn (%)",
                        "Tỷ lệ tính từ số đếm (%)",
                        "Kiểm tra",
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            if (
                data["pct_check"] == "Cần kiểm tra mẫu số"
            ).any():
                st.warning(
                    "Có ít nhất một chỉ tiêu mà tỷ lệ phần trăm "
                    "trong file nguồn không khớp với phép tính "
                    "flagged_rows / total_rows. Dashboard hiển thị "
                    "cả tỷ lệ nguồn và tỷ lệ tính lại để tránh "
                    "diễn giải sai."
                )

    with right:
        st.markdown("**Nguyên nhân thiếu dữ liệu T+1**")

        if missing_t1.empty:
            st.info("Không có bảng missing T+1.")
        else:
            data = filter_by_board(
                missing_t1,
                selected_board
            ).copy()

            data["missing_episodes"] = numeric(
                data["missing_episodes"]
            )

            fig = px.bar(
                data,
                x="missing_episodes",
                y="missing_reason",
                color="board",
                orientation="h",
                barmode="group",
                title="Số đợt thiếu T+1 theo nguyên nhân",
                labels={
                    "missing_episodes": "Số đợt",
                    "missing_reason": "Nguyên nhân",
                    "board": "Sàn",
                },
                color_discrete_map=BOARD_COLORS,
            )

            render_plotly_chart(
                chart_layout(fig, 350),
                use_container_width=True
            )

            display = data.rename(
                columns={
                    "board": "Sàn",
                    "missing_reason": "Nguyên nhân",
                    "missing_episodes": "Số đợt thiếu",
                }
            )

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )

    st.caption(
        "NO_NEXT_MARKET_SESSION: không có phiên giao dịch kế tiếp "
        "trong phạm vi dữ liệu. "
        "NO_STOCK_RECORD_NEXT_SESSION: không có bản ghi của cổ phiếu "
        "ở phiên kế tiếp. "
        "NEXT_RETURN_MISSING: có bản ghi nhưng thiếu lợi suất cần thiết."
    )


# =========================================================
# SECTION 8: MARKET TIMELINE AND ALERT DETAILS
# =========================================================

def render_market_timeline(market_days, start_date, end_date):
    st.subheader("8. DIỄN BIẾN KIỂM CHỨNG TOÀN THỊ TRƯỜNG")

    if market_days.empty:
        st.info("Không có dữ liệu diễn biến thị trường.")
        return

    data = filter_by_date(
        market_days,
        start_date,
        end_date
    )

    if data.empty:
        st.info("Không có dữ liệu thị trường trong khoảng ngày.")
        return

    if "total_alerts" in data.columns:
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=data["tradingDate"],
                y=data["total_alerts"],
                mode="lines+markers",
                name="Tổng số cảnh báo",
                line=dict(
                    color="#2563EB",
                    width=2
                ),
            )
        )

        if "watch_count" in data.columns:
            fig.add_trace(
                go.Scatter(
                    x=data["tradingDate"],
                    y=data["watch_count"],
                    mode="lines",
                    name="Theo dõi",
                    line=dict(
                        color="#D97706",
                        dash="dot"
                    ),
                )
            )

        if "warning_count" in data.columns:
            fig.add_trace(
                go.Scatter(
                    x=data["tradingDate"],
                    y=data["warning_count"],
                    mode="lines",
                    name="Cảnh báo",
                    line=dict(
                        color="#DC2626",
                        dash="dash"
                    ),
                )
            )

        fig.update_layout(
            title="Số lượng cảnh báo theo phiên giao dịch",
            xaxis_title="Ngày giao dịch",
            yaxis_title="Số cổ phiếu",
        )

        render_plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    if "price_anomaly_pct" in data.columns:
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=data["tradingDate"],
                y=data["price_anomaly_pct"],
                mode="lines",
                name="Bất thường giá (%)",
                line=dict(color="#2563EB"),
            )
        )

        if "activity_anomaly_pct" in data.columns:
            fig.add_trace(
                go.Scatter(
                    x=data["tradingDate"],
                    y=data["activity_anomaly_pct"],
                    mode="lines",
                    name="Bất thường hoạt động (%)",
                    line=dict(color="#0D9488"),
                )
            )

        fig.update_layout(
            title="Tỷ lệ cổ phiếu bất thường theo phiên",
            xaxis_title="Ngày giao dịch",
            yaxis_title="Tỷ lệ (%)",
        )

        render_plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    market_flag_col = None

    if "market_wide_volatility_day" in data.columns:
        market_flag_col = "market_wide_volatility_day"
    elif "broad_market_volatility_day" in data.columns:
        market_flag_col = "broad_market_volatility_day"

    if market_flag_col:
        market_events = data[
            data[market_flag_col]
        ].copy()

        st.markdown("**Các phiên có biến động diện rộng**")

        if market_events.empty:
            st.info(
                "Không ghi nhận phiên được gắn cờ biến động diện rộng "
                "trong khoảng thời gian đang chọn."
            )
        else:
            display_columns = [
                col for col in [
                    "tradingDate",
                    "total_stocks",
                    "total_alerts",
                    "price_anomaly_pct",
                    "activity_anomaly_pct",
                    "market_wide_threshold",
                    "threshold_source",
                ]
                if col in market_events.columns
            ]

            display = market_events[display_columns].rename(
                columns={
                    "tradingDate": "Ngày giao dịch",
                    "total_stocks": "Tổng số cổ phiếu",
                    "total_alerts": "Tổng cảnh báo",
                    "price_anomaly_pct": "Bất thường giá (%)",
                    "activity_anomaly_pct": "Bất thường hoạt động (%)",
                    "market_wide_threshold": "Ngưỡng thị trường",
                    "threshold_source": "Nguồn ngưỡng",
                }
            )

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )


def render_episode_details(episodes):
    st.subheader("9. DANH SÁCH ĐỢT CẢNH BÁO KIỂM CHỨNG")

    if episodes.empty:
        st.info("Không có đợt cảnh báo trong phạm vi lọc.")
        return

    data = episodes.copy()

    data["tradingDate_display"] = (
        data["tradingDate"].dt.strftime("%d/%m/%Y")
    )

    columns = [
        "tradingDate_display",
        "symbol",
        "board",
        "alert_level",
        "signal_type",
        "close_summary",
        "stock_return",
        "volume",
        "value",
        "mz_price",
        "mz_volume",
        "mz_value",
        "t1_evaluable",
        "large_move_t1",
        "evaluation_result",
    ]

    columns = [
        col for col in columns
        if col in data.columns
    ]

    display = data[columns].copy()

    display = display.rename(
        columns={
            "tradingDate_display": "Ngày",
            "symbol": "Mã cổ phiếu",
            "board": "Sàn",
            "alert_level": "Cấp độ",
            "signal_type": "Nhóm tín hiệu",
            "close_summary": "Giá đóng cửa",
            "stock_return": "Lợi suất (%)",
            "volume": "Khối lượng (CP)",
            "value": "Giá trị giao dịch",
            "mz_price": "MZ lợi suất điều chỉnh",
            "mz_volume": "MZ khối lượng",
            "mz_value": "MZ giá trị",
            "t1_evaluable": "Đánh giá được T+1",
            "large_move_t1": "Xác nhận T+1",
            "evaluation_result": "Kết quả T+1",
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=480
    )

    st.caption(
        "MZ lợi suất điều chỉnh là điểm bất thường của biến "
        "adjusted_return, không phải điểm bất thường của giá đóng cửa."
    )

    safe_download_csv(
        data,
        "smart_stock_alert_validation_episodes.csv"
    )


# =========================================================
# MAIN PAGE
# =========================================================

def render_validation():
    st.title("KIỂM CHỨNG MÔ HÌNH")
    st.caption(
        "Đánh giá kết quả phát hiện bất thường trên tập kiểm chứng "
        "và khả năng xác nhận biến động lớn ở phiên kế tiếp."
    )

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    episodes_raw = load_table("episodes")
    baseline = prepare_summary_table(
        load_table("baseline_performance")
    )
    control = prepare_summary_table(
        load_table("control_group")
    )
    board_performance = prepare_summary_table(
        load_table("board_performance")
    )
    bootstrap = prepare_summary_table(
        load_table("bootstrap_ci")
    )
    quality = prepare_summary_table(
        load_table("backtest_quality")
    )
    missing_t1 = prepare_summary_table(
        load_table("missing_t1")
    )
    signal_performance = prepare_summary_table(
        load_table("signal_performance")
    )
    thresholds = prepare_summary_table(
        load_table("thresholds")
    )
    market_days = prepare_market_days(
        load_table("market_days")
    )

    episodes = prepare_episodes(episodes_raw)

    if episodes.empty:
        st.error(
            "Không có dữ liệu episodes hợp lệ. "
            "Vui lòng kiểm tra file backtest_alert_episodes.csv."
        )
        return

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    st.markdown("### BỘ LỌC KIỂM CHỨNG")

    min_date = episodes["tradingDate"].min().date()
    max_date = episodes["tradingDate"].max().date()

    filter_cols = st.columns([1, 2])

    with filter_cols[0]:
        board_options = ["Tất cả"] + BOARD_ORDER

        selected_board = st.selectbox(
            "Sàn giao dịch",
            options=board_options,
            key="validation_board_filter",
        )

    with filter_cols[1]:
        date_range = st.date_input(
            "Khoảng thời gian kiểm chứng",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="validation_date_filter",
        )

    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_date, end_date = date_range
        elif len(date_range) == 1:
            start_date = date_range[0]
            end_date = date_range[0]
        else:
            start_date, end_date = min_date, max_date
    else:
        start_date = date_range
        end_date = date_range

    filtered_episodes = filter_by_board(
        episodes,
        selected_board
    )

    filtered_episodes = filter_by_date(
        filtered_episodes,
        start_date,
        end_date
    )

    if start_date > end_date:
        st.error("Ngày bắt đầu không được lớn hơn ngày kết thúc.")
        return

    st.caption(
        f"Phạm vi đợt cảnh báo: {format_date(start_date)} "
        f"đến {format_date(end_date)} | "
        f"Sàn: {selected_board}"
    )

    # -----------------------------------------------------
    # SECTION 1
    # -----------------------------------------------------

    render_validation_settings(thresholds)

    st.divider()

    # -----------------------------------------------------
    # SECTION 2
    # -----------------------------------------------------

    render_t1_results(filtered_episodes)

    st.divider()

    # -----------------------------------------------------
    # SECTION 3
    # -----------------------------------------------------

    render_p1_p0(
        control,
        bootstrap,
        selected_board
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 4
    # -----------------------------------------------------

    render_baseline(
        baseline,
        selected_board
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 5
    # -----------------------------------------------------

    render_board_signal_performance(
        board_performance,
        signal_performance,
        selected_board,
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 6
    # -----------------------------------------------------

    render_bootstrap(
        bootstrap,
        selected_board
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 7
    # -----------------------------------------------------

    render_data_quality(
        quality,
        missing_t1,
        selected_board
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 8
    # -----------------------------------------------------

    render_market_timeline(
        market_days,
        start_date,
        end_date
    )

    st.divider()

    # -----------------------------------------------------
    # SECTION 9
    # -----------------------------------------------------

    render_episode_details(
        filtered_episodes
    )

    # -----------------------------------------------------
    # METHODOLOGICAL LIMITATIONS
    # -----------------------------------------------------

    st.divider()

    st.subheader("GIỚI HẠN DIỄN GIẢI KẾT QUẢ")

    st.markdown(
        """
        1. **Phát hiện bất thường không đồng nghĩa với dự báo giá.**
           Mô hình nhận diện quan sát lệch khỏi đặc điểm lịch sử của
           cổ phiếu; việc đánh giá T+1 chỉ kiểm tra liệu biến động
           lớn có xuất hiện ở phiên kế tiếp hay không.

        2. **Không xác nhận T+1 không có nghĩa là mô hình sai.**
           Một cảnh báo có thể phản ánh hoạt động bất thường tại
           phiên hiện tại nhưng không xuất hiện biến động đủ lớn
           trong phiên kế tiếp.

        3. **Thiếu dữ liệu T+1 không được xem là không xác nhận.**
           Các trường hợp không có phiên kế tiếp, không có bản ghi
           cổ phiếu hoặc thiếu lợi suất được tách riêng.

        4. **Risk Ratio không chứng minh quan hệ nhân quả.**
           Chỉ tiêu cho biết mức chênh lệch tương đối giữa tỷ lệ
           xác nhận của nhóm cảnh báo và nhóm không cảnh báo
           trong mẫu kiểm chứng.

        5. **Khoảng tin cậy phụ thuộc vào thiết kế bootstrap.**
           Kết quả sử dụng ngày giao dịch làm đơn vị lấy mẫu;
           không nên diễn giải như bảo đảm cho mọi giai đoạn
           thị trường trong tương lai.

        6. **Kết quả không phải khuyến nghị đầu tư.**
           Mô hình không xác định nguyên nhân kinh tế, tin tức,
           bên mua/bên bán chủ động hoặc xu hướng giá tiếp theo.
        """
    )
