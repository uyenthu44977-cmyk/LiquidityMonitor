
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from services.data_loader import get_data
from services.alert_formatter import format_alert_level
from components.filters import render_global_filters
from components.metric_cards import render_metric_row
from components.charts import render_plotly_chart


# =========================================================
# CONFIGURATION
# =========================================================

ACTIVE_LEVELS = ["CANH_BAO", "THEO_DOI"]

LEVEL_PRIORITY = {
    "CANH_BAO": 0,
    "THEO_DOI": 1,
}

SIGNAL_LABELS = {
    "PRICE_ONLY": "Chỉ bất thường giá",
    "ACTIVITY_ONLY": "Chỉ bất thường hoạt động",
    "BOTH": "Đồng thời cả hai nhóm",
    "UNKNOWN": "Chưa xác định",
}

SIGNAL_ORDER = [
    "Chỉ bất thường giá",
    "Chỉ bất thường hoạt động",
    "Đồng thời cả hai nhóm",
    "Chưa xác định",
]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def to_bool(series):

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes", "y"])
    )


def safe_numeric(df, column):

    if column in df.columns:
        return pd.to_numeric(
            df[column],
            errors="coerce",
        )

    return pd.Series(
        np.nan,
        index=df.index,
        dtype="float64",
    )


def safe_column(df, column, default=None):

    if column in df.columns:
        return df[column]

    return pd.Series(
        default,
        index=df.index,
    )


def calculate_new_episode(df):

    """
    Cảnh báo mới:
    - Phiên hiện tại thuộc CANH_BAO hoặc THEO_DOI.
    - Có quan sát trước đó của cùng mã.
    - Quan sát trước đó không thuộc hai trạng thái cảnh báo.

    Không xem quan sát đầu tiên trong dữ liệu là cảnh báo mới
    vì chưa có phiên trước để đối chiếu.
    """

    result = df.copy()

    result = result.sort_values(
        ["symbol", "tradingDate"]
    )

    grouped = result.groupby("symbol", sort=False)

    result["previous_alert_level"] = (
        grouped["alert_level"].shift(1)
    )

    result["has_previous_observation"] = (
        grouped.cumcount() > 0
    )

    current_active = result["alert_level"].isin(
        ACTIVE_LEVELS
    )

    previous_active = result[
        "previous_alert_level"
    ].isin(ACTIVE_LEVELS)

    result["is_new_episode"] = (
        current_active
        & result["has_previous_observation"]
        & ~previous_active
    )

    return result


def calculate_reliability(df):

    """
    Đánh giá mức độ đầy đủ của dữ liệu chấm điểm.

    Đủ 2 nhóm:
        Có thể chấm điểm cả giá và hoạt động giao dịch.

    Chỉ đủ 1 nhóm:
        Có thể chấm điểm một trong hai nhóm.

    Không đủ dữ liệu:
        Không chấm điểm được nhóm nào.
    """

    result = df.copy()

    groups = pd.to_numeric(
        safe_column(result, "scorable_groups"),
        errors="coerce",
    )

    result["reliability"] = np.select(
        [
            groups >= 2,
            groups == 1,
            groups == 0,
        ],
        [
            "Đủ 2 nhóm",
            "Chỉ đủ 1 nhóm",
            "Không đủ dữ liệu",
        ],
        default="Chưa xác định",
    )

    return result


def calculate_signal_group(df):

    """
    Phân loại dựa trên hai nhóm tín hiệu thực tế
    được lưu trong dữ liệu mô hình.
    """

    result = df.copy()

    price_signal = to_bool(
        safe_column(result, "price_anomaly", False)
    )

    activity_signal = to_bool(
        safe_column(
            result,
            "trading_activity_anomaly",
            False,
        )
    )

    result["signal_group"] = np.select(
        [
            price_signal & activity_signal,
            price_signal & ~activity_signal,
            ~price_signal & activity_signal,
        ],
        [
            "BOTH",
            "PRICE_ONLY",
            "ACTIVITY_ONLY",
        ],
        default="UNKNOWN",
    )

    result["signal_label"] = (
        result["signal_group"]
        .map(SIGNAL_LABELS)
    )

    return result


def build_alert_reason(row):

    reasons = []

    if bool(row.get("price_anomaly", False)):
        reasons.append("Giá")

    if bool(row.get("volume_anomaly", False)):
        reasons.append("Khối lượng")

    if bool(row.get("value_anomaly", False)):
        reasons.append("Giá trị giao dịch")

    if (
        not reasons
        and bool(row.get("trading_activity_anomaly", False))
    ):
        reasons.append("Hoạt động giao dịch")

    return ", ".join(reasons) if reasons else "Chưa xác định"


def calculate_max_abs_mz(df):

    columns = [
        "mz_price",
        "mz_volume",
        "mz_value",
    ]

    available = [
        col for col in columns
        if col in df.columns
    ]

    if not available:
        return pd.Series(
            np.nan,
            index=df.index,
        )

    values = df[available].apply(
        pd.to_numeric,
        errors="coerce",
    ).abs()

    return values.max(axis=1)


def format_number(value, decimals=2):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_ratio(numerator, denominator):

    if pd.isna(numerator) or pd.isna(denominator):
        return "N/A"

    if denominator <= 0:
        return "N/A"

    return f"{numerator / denominator:,.2f} lần"


# =========================================================
# DATA PREPARATION
# =========================================================

def prepare_alert_data():

    df = get_data("anomaly")

    if df is None or df.empty:
        return pd.DataFrame()

    required = [
        "symbol",
        "board",
        "tradingDate",
        "alert_level",
        "price_anomaly",
        "trading_activity_anomaly",
        "scorable_groups",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Thiếu cột bắt buộc: "
            + ", ".join(missing)
        )

    df = df.copy()

    df["tradingDate"] = pd.to_datetime(
        df["tradingDate"],
        errors="coerce",
    )

    df["symbol"] = (
        df["symbol"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["board"] = (
        df["board"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["alert_level"] = (
        df["alert_level"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df = df.dropna(
        subset=["tradingDate"]
    )

    df = df[
        df["symbol"] != ""
    ].copy()

    df = df.drop_duplicates(
        subset=["tradingDate", "symbol"],
        keep="last",
    )

    df = calculate_new_episode(df)

    df = calculate_reliability(df)

    df = calculate_signal_group(df)

    df["max_abs_mz"] = calculate_max_abs_mz(df)

    return df


# =========================================================
# CHART 1: ALERT STATUS DISTRIBUTION
# =========================================================

def render_status_chart(alert_data):

    st.markdown("### CƠ CẤU CẤP ĐỘ CẢNH BÁO")

    if alert_data.empty:
        st.info("Không có dữ liệu để xây dựng biểu đồ.")
        return

    counts = (
        alert_data["alert_level"]
        .value_counts()
        .rename_axis("level")
        .reset_index(name="count")
    )

    counts["level_label"] = counts["level"].map(
        {
            "CANH_BAO": "Cảnh báo",
            "THEO_DOI": "Theo dõi",
        }
    )

    fig = px.pie(
        counts,
        names="level_label",
        values="count",
        hole=0.58,
        title="Phân bổ bản ghi cảnh báo",
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+value",
        hovertemplate=(
            "%{label}<br>"
            "Số bản ghi: %{value:,}<br>"
            "Tỷ trọng: %{percent}"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        height=350,
        legend_title="Cấp độ",
        margin=dict(t=55, b=20, l=20, r=20),
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Biểu đồ thể hiện số bản ghi theo cấp độ cảnh báo "
        "trong phạm vi bộ lọc, không phải số mã duy nhất."
    )


# =========================================================
# CHART 2: SIGNAL BY BOARD
# =========================================================

def render_signal_by_board_chart(alert_data):

    st.markdown("### PHÂN BỐ NHÓM BẤT THƯỜNG THEO SÀN")

    if alert_data.empty:
        st.info("Không có dữ liệu để so sánh.")
        return

    chart_data = (
        alert_data.groupby(
            ["board", "signal_label"],
            observed=False,
        )
        .size()
        .reset_index(name="count")
    )

    chart_data["signal_label"] = pd.Categorical(
        chart_data["signal_label"],
        categories=SIGNAL_ORDER,
        ordered=True,
    )

    fig = px.bar(
        chart_data,
        x="board",
        y="count",
        color="signal_label",
        barmode="group",
        category_orders={
            "signal_label": SIGNAL_ORDER,
        },
        labels={
            "board": "Sàn giao dịch",
            "count": "Số bản ghi",
            "signal_label": "Nhóm tín hiệu",
        },
        title="Số bản ghi theo sàn và nhóm tín hiệu",
    )

    fig.update_layout(
        height=390,
        legend_title="Nhóm bất thường",
        margin=dict(t=55, b=30, l=20, r=20),
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Đây là số bản ghi cảnh báo theo sàn. "
        "Không nên dùng số lượng tuyệt đối để kết luận "
        "sàn nào có tỷ lệ bất thường cao hơn nếu chưa "
        "chuẩn hóa theo số cổ phiếu đủ điều kiện chấm điểm."
    )


# =========================================================
# CHART 3: MZ DISTRIBUTION
# =========================================================

def render_mz_distribution(alert_data):

    st.markdown("### PHÂN PHỐI ĐỘ LỆCH MODIFIED Z-SCORE")

    if alert_data.empty:
        st.info("Không có bản ghi cảnh báo để phân tích.")
        return

    mz_columns = {
        "mz_price": "MZ giá",
        "mz_volume": "MZ khối lượng",
        "mz_value": "MZ giá trị giao dịch",
    }

    available = {
        col: label
        for col, label in mz_columns.items()
        if col in alert_data.columns
    }

    if not available:
        st.warning("Không có cột Modified Z-score.")
        return

    frames = []

    for column, label in available.items():

        temp = pd.DataFrame({
            "Nhóm chỉ tiêu": label,
            "MZ": pd.to_numeric(
                alert_data[column],
                errors="coerce",
            ),
        })

        temp = temp.dropna(
            subset=["MZ"]
        )

        frames.append(temp)

    if not frames:
        st.info("Không có giá trị MZ hợp lệ.")
        return

    chart_data = pd.concat(
        frames,
        ignore_index=True,
    )

    fig = px.histogram(
        chart_data,
        x="MZ",
        color="Nhóm chỉ tiêu",
        barmode="overlay",
        opacity=0.65,
        nbins=60,
        labels={
            "MZ": "Modified Z-score",
            "count": "Tần suất",
        },
        title="Phân phối MZ của các bản ghi cảnh báo",
    )

    fig.add_vline(
        x=3.5,
        line_dash="dash",
        line_width=2,
        annotation_text="+3.5",
    )

    fig.add_vline(
        x=-3.5,
        line_dash="dash",
        line_width=2,
        annotation_text="-3.5",
    )

    fig.update_layout(
        height=420,
        margin=dict(t=55, b=30, l=20, r=20),
        legend_title="Chỉ tiêu",
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Ngưỡng tham chiếu của mô hình là |MZ| > 3.5. "
        "Biểu đồ mô tả độ lệch của các chỉ tiêu đã được chấm điểm; "
        "không phải phân phối của toàn bộ thị trường."
    )


# =========================================================
# ALERT TABLE
# =========================================================

def build_display_table(data):

    display = pd.DataFrame(index=data.index)

    display["Ngày"] = (
        data["tradingDate"].dt.strftime("%d/%m/%Y")
    )

    display["Mã cổ phiếu"] = data["symbol"]

    display["Sàn"] = data["board"]

    display["Cấp độ"] = (
        data["alert_level"]
        .apply(format_alert_level)
    )

    display["Nhóm bất thường"] = data["signal_label"]

    display["Trạng thái đợt"] = np.where(
        data["is_new_episode"],
        "Cảnh báo mới",
        "Đang tiếp diễn",
    )

    # Giá đóng cửa
    close_column = (
        "close_summary"
        if "close_summary" in data.columns
        else "close_ohlcv"
    )

    if close_column in data.columns:
        display["Giá đóng cửa"] = (
            safe_numeric(data, close_column)
            .round(2)
        )

    if "stock_return" in data.columns:
        display["Biến động giá (%)"] = (
            safe_numeric(data, "stock_return")
            .round(2)
        )

    if "volume" in data.columns:
        display["Khối lượng (CP)"] = (
            safe_numeric(data, "volume")
        )

    if "value" in data.columns:
        display["Giá trị giao dịch"] = (
            safe_numeric(data, "value")
            .round(0)
        )

    for column, label in [
        ("mz_price", "MZ giá"),
        ("mz_volume", "MZ khối lượng"),
        ("mz_value", "MZ giá trị"),
    ]:

        if column in data.columns:
            display[label] = (
                safe_numeric(data, column)
                .round(2)
            )

    if "scorable_groups" in data.columns:
        display["Số nhóm chấm điểm"] = (
            safe_numeric(data, "scorable_groups")
        )

    if "data_quality_flag" in data.columns:
        display["Chất lượng dữ liệu"] = (
            data["data_quality_flag"]
        )

    return display.reset_index(drop=True)


# =========================================================
# ALERT DETAIL
# =========================================================

def render_selected_alert_detail(alert_data):

    st.markdown("### PHÂN TÍCH BẢN GHI CẢNH BÁO")

    if alert_data.empty:
        return

    symbols = sorted(
        alert_data["symbol"].dropna().unique().tolist()
    )

    if not symbols:
        return

    selected_symbol = st.selectbox(
        "Chọn mã cổ phiếu để xem phân tích",
        options=symbols,
        key="alerts_detail_symbol",
    )

    selected_rows = alert_data[
        alert_data["symbol"] == selected_symbol
    ].sort_values(
        "tradingDate",
        ascending=False,
    )

    if selected_rows.empty:
        return

    row = selected_rows.iloc[0]

    col1, col2, col3 = st.columns(3)

    close_column = (
        "close_summary"
        if "close_summary" in row.index
        else "close_ohlcv"
    )

    close_price = row.get(close_column, np.nan)
    stock_return = row.get("stock_return", np.nan)
    volume = row.get("volume", np.nan)
    value = row.get("value", np.nan)

    with col1:
        st.metric(
            "Giá đóng cửa",
            format_number(close_price),
        )

    with col2:
        st.metric(
            "Biến động giá",
            (
                f"{stock_return:+.2f}%"
                if pd.notna(stock_return)
                else "N/A"
            ),
        )

    with col3:
        st.metric(
            "Khối lượng",
            (
                f"{volume:,.0f} CP"
                if pd.notna(volume)
                else "N/A"
            ),
        )

    st.markdown(
        f"**Sàn:** {row['board']}  |  "
        f"**Ngày:** {row['tradingDate'].strftime('%d/%m/%Y')}  |  "
        f"**Cấp độ:** {format_alert_level(row['alert_level'])}"
    )

    st.markdown(
        f"**Nhóm bất thường:** {row['signal_label']}"
    )

    st.markdown("#### 1. Dấu hiệu giá")

    if bool(row.get("price_anomaly", False)):

        st.warning(
            "Mô hình ghi nhận bất thường trong nhóm chỉ tiêu giá."
        )

        st.write(
            f"- Modified Z-score giá: "
            f"{format_number(row.get('mz_price'))}"
        )

        st.write(
            f"- Trung vị lịch sử giá: "
            f"{format_number(row.get('price_rolling_median'))}"
        )

        st.write(
            f"- Độ lệch tuyệt đối so với ngưỡng: "
            f"{format_number(abs(row.get('mz_price', np.nan)) - 3.5)}"
        )

    else:
        st.write(
            "Không ghi nhận tín hiệu bất thường giá "
            "trong bản ghi đang chọn."
        )

    st.markdown("#### 2. Dấu hiệu hoạt động giao dịch")

    if bool(row.get("trading_activity_anomaly", False)):

        st.warning(
            "Mô hình ghi nhận bất thường trong nhóm "
            "hoạt động giao dịch."
        )

        if bool(row.get("volume_anomaly", False)):

            st.write(
                f"- MZ khối lượng: "
                f"{format_number(row.get('mz_volume'))}"
            )

            st.write(
                f"- Khối lượng hiện tại: "
                f"{format_number(volume, 0)} cổ phiếu"
            )

            st.write(
                f"- Trung vị khối lượng lịch sử: "
                f"{format_number(row.get('volume_rolling_median'), 0)}"
            )

        if bool(row.get("value_anomaly", False)):

            st.write(
                f"- MZ giá trị giao dịch: "
                f"{format_number(row.get('mz_value'))}"
            )

            st.write(
                f"- Giá trị giao dịch hiện tại: "
                f"{format_number(value, 0)}"
            )

            st.write(
                f"- Trung vị giá trị lịch sử: "
                f"{format_number(row.get('value_rolling_median'), 0)}"
            )

    else:
        st.write(
            "Không ghi nhận tín hiệu bất thường "
            "trong nhóm hoạt động giao dịch."
        )

    st.markdown("#### 3. Độ đầy đủ dữ liệu")

    st.write(
        f"- Số nhóm có thể chấm điểm: "
        f"{row.get('scorable_groups', 'N/A')}/2"
    )

    st.write(
        f"- Phân loại: {row.get('reliability', 'N/A')}"
    )

    st.write(
        f"- Cờ chất lượng dữ liệu: "
        f"{row.get('data_quality_flag', 'N/A')}"
    )

    st.markdown("#### 4. Giới hạn diễn giải")

    st.caption(
        "Tín hiệu chỉ phản ánh mức độ lệch thống kê so với "
        "lịch sử của cổ phiếu. Không thể từ tín hiệu này kết luận "
        "nguyên nhân giao dịch, danh tính bên mua/bán, "
        "hướng giá tương lai hoặc khuyến nghị đầu tư."
    )


# =========================================================
# MAIN PAGE
# =========================================================

def render_alerts():

    st.markdown(
        """
        <div class="section-heading">
            <div>
                <div class="section-title">DANH SÁCH CẢNH BÁO</div>
                <div class="section-subtitle">
                    Tra cứu, phân loại và phân tích các cổ phiếu
                    có dấu hiệu bất thường trong hoạt động giao dịch
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------
    # 1. LOAD DATA
    # -----------------------------------------------------

    try:
        df = prepare_alert_data()

    except Exception as exc:
        st.error(
            f"Không thể chuẩn bị dữ liệu cảnh báo: {exc}"
        )
        return

    if df.empty:
        st.warning("Không có dữ liệu cảnh báo.")
        return

    # -----------------------------------------------------
    # 2. GLOBAL FILTERS
    # -----------------------------------------------------

    st.markdown("### BỘ LỌC TOÀN CỤC")

    filtered = render_global_filters(
        df,
        show_symbol_search=False,
    )

    if filtered is None or filtered.empty:
        st.info(
            "Không có dữ liệu phù hợp với bộ lọc toàn cục."
        )
        return

    # -----------------------------------------------------
    # 3. PAGE FILTERS
    # -----------------------------------------------------

    st.markdown("### ĐIỀU KIỆN HIỂN THỊ")

    col1, col2, col3 = st.columns(3)

    with col1:

        signal_options = [
            "Tất cả nhóm",
            *SIGNAL_ORDER,
        ]

        selected_signal = st.selectbox(
            "Nhóm bất thường",
            options=signal_options,
            key="alerts_signal_filter",
        )

    with col2:

        reliability_options = [
            "Tất cả mức dữ liệu",
            "Đủ 2 nhóm",
            "Chỉ đủ 1 nhóm",
        ]

        selected_reliability = st.selectbox(
            "Khả năng chấm điểm",
            options=reliability_options,
            key="alerts_reliability_filter",
        )

    with col3:

        new_episode_option = st.selectbox(
            "Trạng thái đợt cảnh báo",
            options=[
                "Tất cả",
                "Chỉ cảnh báo mới",
                "Chỉ cảnh báo tiếp diễn",
            ],
            key="alerts_episode_filter",
        )

    # Chỉ lấy hai cấp độ có tín hiệu
    alert_data = filtered[
        filtered["alert_level"].isin(ACTIVE_LEVELS)
    ].copy()

    if selected_signal != "Tất cả nhóm":

        alert_data = alert_data[
            alert_data["signal_label"] == selected_signal
        ]

    if selected_reliability != "Tất cả mức dữ liệu":

        alert_data = alert_data[
            alert_data["reliability"] == selected_reliability
        ]

    if new_episode_option == "Chỉ cảnh báo mới":

        alert_data = alert_data[
            alert_data["is_new_episode"]
        ]

    elif new_episode_option == "Chỉ cảnh báo tiếp diễn":

        alert_data = alert_data[
            ~alert_data["is_new_episode"]
        ]

    # -----------------------------------------------------
    # 4. SORT
    # -----------------------------------------------------

    alert_data["alert_priority"] = (
        alert_data["alert_level"]
        .map(LEVEL_PRIORITY)
        .fillna(99)
    )

    alert_data = alert_data.sort_values(
        ["alert_priority", "max_abs_mz"],
        ascending=[True, False],
        na_position="last",
    ).copy()

    # -----------------------------------------------------
    # 5. KPI
    # -----------------------------------------------------

    total_records = len(alert_data)

    unique_symbols = (
        alert_data["symbol"].nunique()
    )

    warning_count = (
        alert_data["alert_level"] == "CANH_BAO"
    ).sum()

    follow_count = (
        alert_data["alert_level"] == "THEO_DOI"
    ).sum()

    price_only_count = (
        alert_data["signal_group"] == "PRICE_ONLY"
    ).sum()

    activity_only_count = (
        alert_data["signal_group"] == "ACTIVITY_ONLY"
    ).sum()

    both_count = (
        alert_data["signal_group"] == "BOTH"
    ).sum()

    new_count = (
        alert_data["is_new_episode"]
    ).sum()

    metric_data = [
        {
            "label": "BẢN GHI CẢNH BÁO",
            "value": f"{total_records:,}",
            "description": "Số bản ghi sau khi lọc",
            "color": "danger",
        },
        {
            "label": "MÃ CỔ PHIẾU",
            "value": f"{unique_symbols:,}",
            "description": "Số mã duy nhất có tín hiệu",
            "color": "info",
        },
        {
            "label": "CẢNH BÁO",
            "value": f"{warning_count:,}",
            "description": "Cấp độ CANH_BAO",
            "color": "danger",
        },
        {
            "label": "THEO DÕI",
            "value": f"{follow_count:,}",
            "description": "Cấp độ THEO_DOI",
            "color": "teal",
        },
    ]

    render_metric_row(metric_data)

    st.markdown("### CƠ CẤU NHÓM TÍN HIỆU")

    signal_col1, signal_col2, signal_col3, signal_col4 = (
        st.columns(4)
    )

    signal_col1.metric(
        "Chỉ bất thường giá",
        f"{price_only_count:,}",
    )

    signal_col2.metric(
        "Chỉ bất thường hoạt động",
        f"{activity_only_count:,}",
    )

    signal_col3.metric(
        "Đồng thời cả hai",
        f"{both_count:,}",
    )

    signal_col4.metric(
        "Cảnh báo mới",
        f"{new_count:,}",
    )

    st.caption(
        "Các chỉ số nhóm tín hiệu tính theo bản ghi. "
        "Một mã có thể xuất hiện ở nhiều phiên giao dịch."
    )

    # -----------------------------------------------------
    # 6. CHARTS
    # -----------------------------------------------------

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        render_status_chart(alert_data)

    with chart_col2:
        render_signal_by_board_chart(alert_data)

    st.divider()

    render_mz_distribution(alert_data)

    # -----------------------------------------------------
    # 7. TABLE
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        """
        <div class="section-heading">
            <div>
                <div class="section-title">CHI TIẾT CẢNH BÁO</div>
                <div class="section-subtitle">
                    Ưu tiên theo cấp độ cảnh báo và độ lệch
                    Modified Z-score
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if alert_data.empty:

        st.info(
            "Không có bản ghi cảnh báo phù hợp "
            "với các điều kiện đang chọn."
        )
        return

    # -----------------------------------------------------
    # 8. PAGINATION
    # -----------------------------------------------------

    page_size = 50

    total_pages = max(
        1,
        (len(alert_data) + page_size - 1) // page_size,
    )

    current_page = int(
        st.session_state.get(
            "alerts_page_number",
            1,
        )
    )

    current_page = min(
        max(current_page, 1),
        total_pages,
    )

    st.session_state["alerts_page_number"] = current_page

    page_number = st.number_input(
        "Trang",
        min_value=1,
        max_value=total_pages,
        value=current_page,
        step=1,
        key="alerts_page_number",
    )

    start = (page_number - 1) * page_size
    end = start + page_size

    page_data = alert_data.iloc[start:end].copy()

    st.caption(
        f"Hiển thị {start + 1:,}–"
        f"{min(end, len(alert_data)):,} "
        f"trên tổng {len(alert_data):,} bản ghi."
    )

    display = build_display_table(page_data)

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=560,
    )

    # -----------------------------------------------------
    # 9. EXPORT ALL FILTERED RECORDS
    # -----------------------------------------------------

    export_data = build_display_table(alert_data)

    csv_data = export_data.to_csv(
        index=False,
    ).encode("utf-8-sig")

    st.download_button(
        label="TẢI TOÀN BỘ DANH SÁCH ĐANG LỌC (CSV)",
        data=csv_data,
        file_name=(
            "smart_stock_alerts_"
            + pd.Timestamp.now().strftime("%Y%m%d_%H%M")
            + ".csv"
        ),
        mime="text/csv",
        key="download_alerts_csv",
    )

    # -----------------------------------------------------
    # 10. SELECTED ALERT DETAIL
    # -----------------------------------------------------

    st.divider()

    render_selected_alert_detail(alert_data)

    # -----------------------------------------------------
    # 11. INTERPRETATION
    # -----------------------------------------------------

    st.divider()

    with st.expander(
        "PHƯƠNG PHÁP ĐỌC VÀ DIỄN GIẢI CẢNH BÁO",
        expanded=False,
    ):

        st.markdown(
            """
            **1. Cấp độ cảnh báo**

            - CANH_BAO: hệ thống ghi nhận tín hiệu bất thường
              đồng thời ở nhóm giá và nhóm hoạt động giao dịch.
            - THEO_DOI: hệ thống ghi nhận tín hiệu bất thường
              ở một trong hai nhóm.

            **2. Nhóm bất thường**

            - Chỉ bất thường giá: nhóm giá có tín hiệu.
            - Chỉ bất thường hoạt động: nhóm hoạt động giao dịch
              có tín hiệu.
            - Đồng thời cả hai: cả hai nhóm đều có tín hiệu.

            **3. Modified Z-score**

            Mô hình sử dụng độ lệch của chỉ tiêu so với trung vị
            và MAD của các quan sát lịch sử. Ngưỡng cảnh báo
            được sử dụng là |MZ| > 3.5.

            **4. Cảnh báo mới và cảnh báo tiếp diễn**

            Cảnh báo mới được xác định khi trạng thái hiện tại
            chuyển sang CANH_BAO hoặc THEO_DOI sau một quan sát
            trước đó không thuộc hai trạng thái này.

            Cảnh báo tiếp diễn là bản ghi có trạng thái cảnh báo
            trong cả quan sát hiện tại và quan sát trước đó.

            **5. Khả năng chấm điểm**

            - Đủ 2 nhóm: cả hai nhóm chỉ tiêu có thể chấm điểm.
            - Chỉ đủ 1 nhóm: chỉ một nhóm có thể chấm điểm.
            - Không đủ dữ liệu: không có nhóm nào đủ điều kiện.

            Một nhóm không đủ dữ liệu không đồng nghĩa với
            nhóm đó không có bất thường.

            **6. Giới hạn**

            Tín hiệu thống kê không chứng minh nguyên nhân
            biến động giá hoặc giao dịch. Hệ thống không xác định
            chắc chắn bên mua/bán, không dự báo giá và không
            đưa ra khuyến nghị mua hoặc bán cổ phiếu.
            """
        )
