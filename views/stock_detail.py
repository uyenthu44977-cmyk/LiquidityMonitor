
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from services.data_loader import get_data
from services.alert_formatter import format_alert_level
from components.charts import render_plotly_chart


# =========================================================
# CONFIGURATION
# =========================================================

MZ_THRESHOLD = 3.5
HISTORY_SESSIONS = 60
ACTIVE_LEVELS = ["CANH_BAO", "THEO_DOI"]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def numeric_value(value):
    """Chuyển một giá trị thành số; dữ liệu không hợp lệ trả về NaN."""
    return pd.to_numeric(value, errors="coerce")


def numeric_series(series):
    return pd.to_numeric(series, errors="coerce")


def bool_value(value):
    """Chuẩn hóa boolean từ dữ liệu CSV."""
    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in [
        "true", "1", "1.0", "yes", "y"
    ]


def format_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_multiple(current, median):
    if pd.isna(current) or pd.isna(median) or median <= 0:
        return None

    return current / median


def format_percent(value):
    if pd.isna(value):
        return "N/A"

    return f"{value:+.2f}%"


def get_value(row, column):
    return numeric_value(row.get(column, float("nan")))


def get_alert_label(level):
    try:
        return format_alert_level(level)
    except Exception:
        return str(level)


def get_anomaly_groups(row):
    groups = []

    price_flag = bool_value(row.get("price_anomaly", False))

    if price_flag:
        groups.append("Bất thường giá")

    activity_flag = row.get("trading_activity_anomaly", None)

    if activity_flag is not None and not pd.isna(activity_flag):
        if bool_value(activity_flag):
            groups.append("Bất thường hoạt động giao dịch")
    else:
        volume_flag = bool_value(row.get("volume_anomaly", False))
        value_flag = bool_value(row.get("value_anomaly", False))

        if volume_flag or value_flag:
            groups.append("Bất thường hoạt động giao dịch")

    return groups


def get_alert_description(level, groups):
    if level == "CANH_BAO":
        return (
            "Mô hình phân loại phiên này ở cấp độ cảnh báo. "
            "Cần xem xét đồng thời các nhóm chỉ tiêu và dữ liệu "
            "lịch sử trước khi đưa ra nhận định."
        )

    if level == "THEO_DOI":
        return (
            "Mô hình ghi nhận tín hiệu bất thường ở ít nhất một "
            "nhóm chỉ tiêu. Đây là dấu hiệu cần được theo dõi, "
            "không phải kết luận về nguyên nhân giao dịch."
        )

    if level == "THIEU_DU_LIEU":
        return (
            "Dữ liệu chưa đáp ứng điều kiện chấm điểm cần thiết. "
            "Không thể xem trạng thái này là không có bất thường."
        )

    if level == "KHONG_CO_CANH_BAO":
        return (
            "Không ghi nhận tín hiệu vượt điều kiện cảnh báo "
            "của mô hình trong phiên được chọn."
        )

    if not groups:
        return "Chưa có đủ thông tin để diễn giải trạng thái."

    return "Cần kiểm tra thêm dữ liệu và điều kiện phân loại."


def get_signal_group(row):
    price_flag = bool_value(row.get("price_anomaly", False))

    activity_value = row.get("trading_activity_anomaly", None)

    if activity_value is not None and not pd.isna(activity_value):
        activity_flag = bool_value(activity_value)
    else:
        activity_flag = (
            bool_value(row.get("volume_anomaly", False))
            or bool_value(row.get("value_anomaly", False))
        )

    if price_flag and activity_flag:
        return "Đồng thời cả hai nhóm"

    if price_flag:
        return "Chỉ bất thường giá"

    if activity_flag:
        return "Chỉ bất thường hoạt động"

    if str(row.get("alert_level", "")).strip() == "THIEU_DU_LIEU":
        return "Không đủ dữ liệu"

    return "Không có tín hiệu"


def safe_date(value):
    return pd.to_datetime(value, errors="coerce")


def prepare_stock_data(df):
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

    df = df.dropna(subset=["tradingDate"])

    df = df[df["symbol"] != ""]

    df["tradingDate"] = df["tradingDate"].dt.normalize()

    df = df.sort_values(
        ["symbol", "tradingDate"]
    )

    df = df.drop_duplicates(
        subset=["symbol", "tradingDate"],
        keep="last",
    )

    return df


def prepare_episode_data(episodes, selected_symbol, selected_date):
    if episodes is None or episodes.empty:
        return pd.DataFrame()

    if "symbol" not in episodes.columns:
        return pd.DataFrame()

    if "tradingDate" not in episodes.columns:
        return pd.DataFrame()

    result = episodes.copy()

    result["symbol"] = (
        result["symbol"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    result["tradingDate"] = pd.to_datetime(
        result["tradingDate"],
        errors="coerce",
    ).dt.normalize()

    result = result[
        (result["symbol"] == selected_symbol)
        & result["tradingDate"].notna()
        & (result["tradingDate"] <= selected_date)
    ].copy()

    if "is_alert" in result.columns:
        result = result[
            result["is_alert"].apply(bool_value)
        ]

    return result.sort_values(
        "tradingDate",
        ascending=False,
    )


# =========================================================
# CHART FUNCTIONS
# =========================================================

def render_price_volume_chart(history, selected_date):
    st.markdown("### DIỄN BIẾN GIÁ VÀ KHỐI LƯỢNG")

    if "close_summary" not in history.columns:
        st.info("Không có dữ liệu giá đóng cửa để vẽ biểu đồ.")
        return

    chart_data = history.copy()

    chart_data["close_summary"] = numeric_series(
        chart_data["close_summary"]
    )

    if "volume" in chart_data.columns:
        chart_data["volume"] = numeric_series(
            chart_data["volume"]
        )

    fig = make_subplots(
        specs=[[{"secondary_y": True}]]
    )

    fig.add_trace(
        go.Scatter(
            x=chart_data["tradingDate"],
            y=chart_data["close_summary"],
            name="Giá đóng cửa",
            mode="lines",
            line=dict(width=2),
            connectgaps=False,
        ),
        secondary_y=False,
    )

    if "volume" in chart_data.columns:
        fig.add_trace(
            go.Bar(
                x=chart_data["tradingDate"],
                y=chart_data["volume"],
                name="Khối lượng giao dịch",
                opacity=0.22,
            ),
            secondary_y=True,
        )

    if "alert_level" in chart_data.columns:
        anomaly_rows = chart_data[
            chart_data["alert_level"].isin(ACTIVE_LEVELS)
        ].copy()

        anomaly_rows = anomaly_rows.dropna(
            subset=["close_summary"]
        )

        if not anomaly_rows.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomaly_rows["tradingDate"],
                    y=anomaly_rows["close_summary"],
                    mode="markers",
                    name="Phiên có tín hiệu",
                    marker=dict(
                        size=9,
                        symbol="diamond",
                        line=dict(width=1),
                    ),
                ),
                secondary_y=False,
            )

    selected_row = chart_data[
        chart_data["tradingDate"] == selected_date
    ]

    if not selected_row.empty:
        selected_price = numeric_value(
            selected_row.iloc[-1].get("close_summary")
        )

        if pd.notna(selected_price):
            fig.add_trace(
                go.Scatter(
                    x=[selected_date],
                    y=[selected_price],
                    mode="markers",
                    name="Phiên đang phân tích",
                    marker=dict(
                        size=13,
                        symbol="circle",
                    ),
                ),
                secondary_y=False,
            )

    fig.update_layout(
        height=430,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
        margin=dict(l=20, r=20, t=45, b=20),
    )

    fig.update_xaxes(
        title_text="Ngày giao dịch",
    )

    fig.update_yaxes(
        title_text="Giá đóng cửa",
        secondary_y=False,
    )

    fig.update_yaxes(
        title_text="Khối lượng (cổ phiếu)",
        secondary_y=True,
        showgrid=False,
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Các điểm đánh dấu thể hiện phiên có cấp độ THEO_DOI "
        "hoặc CANH_BAO. Biểu đồ chỉ mô tả dữ liệu lịch sử."
    )


def render_mz_chart(history):
    st.markdown("### DIỄN BIẾN MODIFIED Z-SCORE")

    mz_columns = [
        "mz_price",
        "mz_volume",
        "mz_value",
    ]

    available = [
        column for column in mz_columns
        if column in history.columns
    ]

    if not available:
        st.info("Không có dữ liệu Modified Z-score.")
        return

    labels = {
        "mz_price": "MZ giá",
        "mz_volume": "MZ khối lượng",
        "mz_value": "MZ giá trị giao dịch",
    }

    fig = go.Figure()

    for column in available:
        fig.add_trace(
            go.Scatter(
                x=history["tradingDate"],
                y=numeric_series(history[column]),
                mode="lines",
                name=labels[column],
                connectgaps=False,
            )
        )

    fig.add_hline(
        y=MZ_THRESHOLD,
        line_dash="dash",
        annotation_text="+3,5",
    )

    fig.add_hline(
        y=-MZ_THRESHOLD,
        line_dash="dash",
        annotation_text="-3,5",
    )

    fig.add_hline(
        y=0,
        line_color="#AAB4C0",
    )

    fig.update_layout(
        height=400,
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis_title="Modified Z-score",
        xaxis_title="Ngày giao dịch",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=25, b=20),
        legend=dict(
            orientation="h",
            y=1.12,
        ),
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Ngưỡng tham chiếu của mô hình là |MZ| > 3,5. "
        "Giá trị MZ âm thể hiện độ lệch theo hướng thấp hơn "
        "trung vị lịch sử; giá trị dương thể hiện độ lệch "
        "theo hướng cao hơn."
    )


def render_return_distribution(prior_history, current):
    st.markdown("### PHÂN PHỐI LỢI SUẤT LỊCH SỬ")

    return_column = (
        "adjusted_return"
        if "adjusted_return" in prior_history.columns
        else "stock_return"
        if "stock_return" in prior_history.columns
        else None
    )

    if return_column is None:
        st.info("Không có cột lợi suất để phân tích.")
        return

    previous_returns = numeric_series(
        prior_history[return_column]
    ).dropna()

    current_return = numeric_value(
        current.get(return_column)
    )

    if len(previous_returns) < 5:
        st.info(
            "Chưa có đủ dữ liệu lịch sử để thể hiện phân phối lợi suất."
        )
        return

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=previous_returns,
            name="Các phiên trước",
            nbinsx=20,
            opacity=0.75,
        )
    )

    if pd.notna(current_return):
        fig.add_vline(
            x=current_return,
            line_dash="dash",
            annotation_text=f"Phiên chọn: {current_return:.2f}%",
        )

    fig.update_layout(
        height=350,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Lợi suất (%)",
        yaxis_title="Số phiên",
        showlegend=False,
        margin=dict(l=20, r=20, t=25, b=20),
    )

    render_plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Phân phối sử dụng các phiên trước phiên đang chọn, "
        "không đưa lợi suất của phiên hiện tại vào mẫu lịch sử."
    )


# =========================================================
# ANALYSIS FUNCTIONS
# =========================================================

def render_historical_comparison(current, prior_history):
    st.markdown("### SO SÁNH VỚI LỊCH SỬ 60 PHIÊN")

    st.caption(
        "Các giá trị trung vị và MAD dưới đây được đọc từ "
        "kết quả tính toán của mô hình. Mẫu lịch sử dùng để "
        "đối chiếu không bao gồm phiên đang phân tích."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Nhóm giá**")

        current_return = get_value(current, "adjusted_return")
        median_return = get_value(current, "price_rolling_median")
        mad_return = get_value(current, "price_rolling_mad")
        mz_price = get_value(current, "mz_price")

        st.write(
            f"Lợi suất điều chỉnh: **{format_percent(current_return)}**"
        )

        st.write(
            f"Trung vị lịch sử: **{format_percent(median_return)}**"
        )

        st.write(
            f"MAD lịch sử: **{format_number(mad_return, 4)}**"
        )

        st.write(
            f"Modified Z-score: **{format_number(mz_price)}**"
        )

        if pd.notna(mz_price):
            if abs(mz_price) > MZ_THRESHOLD:
                st.warning(
                    "Độ lệch của nhóm giá vượt ngưỡng tham chiếu 3,5."
                )
            else:
                st.info(
                    "Độ lệch của nhóm giá chưa vượt ngưỡng tham chiếu 3,5."
                )
        else:
            st.info("Không có đủ dữ liệu để đánh giá MZ giá.")

    with col2:
        st.markdown("**Nhóm hoạt động giao dịch**")

        volume = get_value(current, "volume")
        volume_median = get_value(current, "volume_rolling_median")
        volume_mz = get_value(current, "mz_volume")

        value = get_value(current, "value")
        value_median = get_value(current, "value_rolling_median")
        value_mz = get_value(current, "mz_value")

        st.write(
            f"Khối lượng hiện tại: **{format_number(volume, 0)} cổ phiếu**"
        )

        st.write(
            f"Trung vị khối lượng: **{format_number(volume_median, 0)} cổ phiếu**"
        )

        st.write(
            f"MZ khối lượng: **{format_number(volume_mz)}**"
        )

        st.divider()

        st.write(
            f"Giá trị giao dịch: **{format_number(value, 0)}**"
        )

        st.write(
            f"Trung vị giá trị: **{format_number(value_median, 0)}**"
        )

        st.write(
            f"MZ giá trị: **{format_number(value_mz)}**"
        )

    if len(prior_history) < HISTORY_SESSIONS:
        st.warning(
            f"Chỉ có {len(prior_history)} phiên trước phiên đang chọn. "
            f"Chưa đủ {HISTORY_SESSIONS} phiên lịch sử để đối chiếu đầy đủ."
        )
    else:
        st.success(
            f"Có đủ {HISTORY_SESSIONS} phiên trước phiên đang chọn "
            "trong dữ liệu lịch sử."
        )


def render_alert_history(stock_data, selected_date):
    st.markdown("### LỊCH SỬ TÍN HIỆU CỦA CỔ PHIẾU")

    if "alert_level" not in stock_data.columns:
        st.info("Không có cột cấp độ cảnh báo.")
        return

    alerts = stock_data[
        stock_data["alert_level"].isin(ACTIVE_LEVELS)
        & (stock_data["tradingDate"] <= selected_date)
    ].copy()

    if alerts.empty:
        st.info(
            "Không ghi nhận phiên có cấp độ THEO_DOI hoặc CANH_BAO "
            "trước hoặc tại ngày được chọn."
        )
        return

    alerts["Nhóm tín hiệu"] = alerts.apply(
        get_signal_group,
        axis=1,
    )

    alerts["Cấp độ"] = alerts["alert_level"].apply(
        get_alert_label
    )

    display_columns = {
        "tradingDate": "Ngày giao dịch",
        "board": "Sàn",
        "close_summary": "Giá đóng cửa",
        "stock_return": "Biến động (%)",
        "mz_price": "MZ giá",
        "mz_volume": "MZ khối lượng",
        "mz_value": "MZ giá trị",
        "Nhóm tín hiệu": "Nhóm bất thường",
        "Cấp độ": "Cấp độ cảnh báo",
    }

    available = [
        column for column in display_columns
        if column in alerts.columns
    ]

    display = alerts[available].rename(
        columns=display_columns
    )

    display = display.sort_values(
        "Ngày giao dịch",
        ascending=False,
    ).head(30)

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Số phiên có tín hiệu trước hoặc tại ngày chọn: {len(alerts):,}. "
        "Bảng hiển thị tối đa 30 phiên gần nhất."
    )


def render_backtest_episodes(selected_symbol, selected_date):
    st.markdown("### LỊCH SỬ ĐỢT CẢNH BÁO VÀ KIỂM CHỨNG T+1")

    try:
        episodes = get_data("episodes")
    except Exception as error:
        st.warning(f"Không thể tải dữ liệu backtest: {error}")
        return

    if episodes is None or episodes.empty:
        st.info("Chưa có dữ liệu đợt cảnh báo backtest.")
        return

    stock_episodes = prepare_episode_data(
        episodes,
        selected_symbol,
        selected_date,
    )

    if stock_episodes.empty:
        st.info(
            "Không tìm thấy đợt cảnh báo backtest của mã cổ phiếu "
            "trước hoặc tại ngày đang chọn."
        )
        return

    display_columns = [
        "tradingDate",
        "signal_type",
        "next_market_date",
        "next_adjusted_return",
        "large_move_threshold",
        "evaluation_result",
    ]

    available = [
        column for column in display_columns
        if column in stock_episodes.columns
    ]

    if not available:
        st.info(
            "File backtest không có các trường cần thiết để trình bày."
        )
        return

    display = stock_episodes[available].copy()

    display = display.rename(
        columns={
            "tradingDate": "Ngày cảnh báo",
            "signal_type": "Loại tín hiệu",
            "next_market_date": "Phiên T+1",
            "next_adjusted_return": "Lợi suất T+1 (%)",
            "large_move_threshold": "Ngưỡng biến động (%)",
            "evaluation_result": "Kết quả đánh giá",
        }
    )

    st.dataframe(
        display.head(20),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "T+1 là kết quả kiểm chứng trên dữ liệu lịch sử, "
        "không phải dự báo hoặc xác nhận khả năng dự đoán giá."
    )


# =========================================================
# MAIN PAGE
# =========================================================

def render_stock_detail():

    st.markdown(
        """
        <div class="section-heading">
            <div>
                <div class="section-title">CHI TIẾT CỔ PHIẾU</div>
                <div class="section-subtitle">
                    Phân tích hành vi giá, hoạt động giao dịch
                    và tín hiệu bất thường theo lịch sử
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
        df = get_data("anomaly")
    except Exception as error:
        st.error(f"Không thể tải dữ liệu cổ phiếu: {error}")
        return

    if df is None or df.empty:
        st.warning("Không có dữ liệu để phân tích.")
        return

    required_columns = [
        "symbol",
        "tradingDate",
        "alert_level",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        st.error(
            "Thiếu cột dữ liệu bắt buộc: "
            + ", ".join(missing)
        )
        return

    df = prepare_stock_data(df)

    # -----------------------------------------------------
    # 2. SELECT STOCK
    # -----------------------------------------------------

    st.markdown("### CHỌN CỔ PHIẾU PHÂN TÍCH")

    symbols = sorted(df["symbol"].unique().tolist())

    if not symbols:
        st.warning("Không tìm thấy mã cổ phiếu hợp lệ.")
        return

    default_symbol = "FPT" if "FPT" in symbols else symbols[0]

    selected_symbol = st.selectbox(
        "Mã cổ phiếu",
        options=symbols,
        index=symbols.index(default_symbol),
        key="detail_selected_symbol",
    )

    stock_data = df[
        df["symbol"] == selected_symbol
    ].copy()

    stock_data = stock_data.sort_values(
        "tradingDate"
    ).reset_index(drop=True)

    available_dates = (
        stock_data["tradingDate"]
        .drop_duplicates()
        .sort_values(ascending=False)
        .tolist()
    )

    if not available_dates:
        st.warning("Mã cổ phiếu chưa có lịch sử giao dịch.")
        return

    selected_date = st.selectbox(
        "Ngày phân tích",
        options=available_dates,
        index=0,
        format_func=lambda value: value.strftime("%d/%m/%Y"),
        key="detail_selected_date",
    )

    current_rows = stock_data[
        stock_data["tradingDate"] == selected_date
    ]

    if current_rows.empty:
        st.warning("Không có dữ liệu tại phiên được chọn.")
        return

    current = current_rows.iloc[-1]

    # -----------------------------------------------------
    # 3. HISTORY: STRICTLY BEFORE SELECTED DATE
    # -----------------------------------------------------

    prior_history = stock_data[
        stock_data["tradingDate"] < selected_date
    ].copy()

    prior_history = prior_history.sort_values(
        "tradingDate"
    ).tail(HISTORY_SESSIONS)

    # Chart history includes prior sessions and selected session.
    chart_history = pd.concat(
        [
            prior_history,
            current_rows,
        ],
        ignore_index=True,
    ).sort_values("tradingDate")

    # -----------------------------------------------------
    # 4. BASIC INFORMATION
    # -----------------------------------------------------

    st.divider()

    board = current.get("board", "N/A")
    alert_level = str(current.get("alert_level", "N/A"))
    alert_label = get_alert_label(alert_level)

    st.markdown(
        f"""
        <div class="content-card">
            <div class="content-card-title">
                {selected_symbol}
            </div>
            <div class="content-card-description">
                Sàn: {board}
                &nbsp; | &nbsp;
                Phiên phân tích: {selected_date.strftime("%d/%m/%Y")}
                &nbsp; | &nbsp;
                Trạng thái: {alert_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------
    # 5. KEY METRICS
    # -----------------------------------------------------

    st.markdown("### CHỈ SỐ GIAO DỊCH")

    close_price = get_value(current, "close_summary")
    stock_return = get_value(current, "stock_return")
    volume = get_value(current, "volume")
    value = get_value(current, "value")

    volume_median = get_value(current, "volume_rolling_median")
    value_median = get_value(current, "value_rolling_median")

    volume_multiple = format_multiple(
        volume,
        volume_median,
    )

    value_multiple = format_multiple(
        value,
        value_median,
    )

    scorable_groups = get_value(current, "scorable_groups")

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "GIÁ ĐÓNG CỬA",
        (
            f"{close_price:,.0f} đồng"
            if pd.notna(close_price)
            else "N/A"
        ),
        format_percent(stock_return),
    )

    metric_columns[1].metric(
        "KHỐI LƯỢNG",
        (
            f"{volume:,.0f} CP"
            if pd.notna(volume)
            else "N/A"
        ),
        (
            f"{volume_multiple:.2f} lần trung vị"
            if volume_multiple is not None
            else "Chưa đủ cơ sở so sánh"
        ),
    )

    metric_columns[2].metric(
        "GIÁ TRỊ GIAO DỊCH",
        (
            format_number(value, 0)
            if pd.notna(value)
            else "N/A"
        ),
        (
            f"{value_multiple:.2f} lần trung vị"
            if value_multiple is not None
            else "Chưa đủ cơ sở so sánh"
        ),
    )

    metric_columns[3].metric(
        "NHÓM ĐỦ ĐIỀU KIỆN CHẤM ĐIỂM",
        (
            f"{scorable_groups:.0f}/2"
            if pd.notna(scorable_groups)
            else "N/A"
        ),
        alert_label,
    )

    # -----------------------------------------------------
    # 6. SIGNAL ANALYSIS
    # -----------------------------------------------------

    st.divider()
    st.markdown("### PHÂN TÍCH TÍN HIỆU")

    groups = get_anomaly_groups(current)
    signal_group = get_signal_group(current)

    st.markdown(f"**Nhóm tín hiệu: {signal_group}**")

    st.write(
        get_alert_description(alert_level, groups)
    )

    price_anomaly = bool_value(
        current.get("price_anomaly", False)
    )

    activity_anomaly = bool_value(
        current.get("trading_activity_anomaly", False)
    )

    if not price_anomaly and not activity_anomaly:
        st.info(
            "Không ghi nhận cờ bất thường ở hai nhóm chỉ tiêu "
            "trong phiên được chọn. Nếu trạng thái là THIEU_DU_LIEU, "
            "không được hiểu đây là kết luận cổ phiếu bình thường."
        )

    mz_price = get_value(current, "mz_price")
    mz_volume = get_value(current, "mz_volume")
    mz_value = get_value(current, "mz_value")

    col_price, col_activity = st.columns(2)

    with col_price:
        st.markdown("**NHÓM GIÁ**")

        st.write(
            f"Modified Z-score giá: **{format_number(mz_price)}**"
        )

        if pd.notna(mz_price):
            if abs(mz_price) > MZ_THRESHOLD:
                st.warning(
                    f"|MZ giá| = {abs(mz_price):.2f}, "
                    f"vượt ngưỡng {MZ_THRESHOLD:.1f}."
                )
            else:
                st.info(
                    "MZ giá chưa vượt ngưỡng tham chiếu."
                )
        else:
            st.info("Không có MZ giá hợp lệ.")

    with col_activity:
        st.markdown("**NHÓM HOẠT ĐỘNG GIAO DỊCH**")

        st.write(
            f"MZ khối lượng: **{format_number(mz_volume)}**"
        )

        st.write(
            f"MZ giá trị giao dịch: **{format_number(mz_value)}**"
        )

        activity_scores = [
            value
            for value in [mz_volume, mz_value]
            if pd.notna(value)
        ]

        if activity_scores:
            max_activity_mz = max(
                abs(value) for value in activity_scores
            )

            if max_activity_mz > MZ_THRESHOLD:
                st.warning(
                    "Có ít nhất một chỉ tiêu hoạt động giao dịch "
                    "vượt ngưỡng MZ 3,5."
                )
            else:
                st.info(
                    "Các MZ hoạt động có dữ liệu chưa vượt ngưỡng 3,5."
                )
        else:
            st.info(
                "Không có MZ hoạt động giao dịch hợp lệ."
            )

    # -----------------------------------------------------
    # 7. HISTORICAL COMPARISON
    # -----------------------------------------------------

    st.divider()

    render_historical_comparison(
        current,
        prior_history,
    )

    # -----------------------------------------------------
    # 8. PRICE AND VOLUME CHART
    # -----------------------------------------------------

    st.divider()

    render_price_volume_chart(
        chart_history,
        selected_date,
    )

    # -----------------------------------------------------
    # 9. MZ HISTORY
    # -----------------------------------------------------

    st.divider()

    render_mz_chart(chart_history)

    # -----------------------------------------------------
    # 10. RETURN DISTRIBUTION
    # -----------------------------------------------------

    st.divider()

    render_return_distribution(
        prior_history,
        current,
    )

    # -----------------------------------------------------
    # 11. ALERT HISTORY
    # -----------------------------------------------------

    st.divider()

    render_alert_history(
        stock_data,
        selected_date,
    )

    # -----------------------------------------------------
    # 12. BACKTEST EPISODES AND T+1
    # -----------------------------------------------------

    st.divider()

    render_backtest_episodes(
        selected_symbol,
        selected_date,
    )

    # -----------------------------------------------------
    # 13. DATA QUALITY
    # -----------------------------------------------------

    st.divider()
    st.markdown("### CHẤT LƯỢNG DỮ LIỆU")

    quality_flag = current.get(
        "data_quality_flag",
        "N/A",
    )

    volume_valid = current.get("volume_valid", None)
    value_valid = current.get("value_valid", None)
    price_valid = current.get("price_valid", None)

    quality_col1, quality_col2, quality_col3, quality_col4 = (
        st.columns(4)
    )

    quality_col1.metric(
        "CỜ CHẤT LƯỢNG",
        str(quality_flag),
    )

    quality_col2.metric(
        "GIÁ HỢP LỆ",
        "Có" if bool_value(price_valid) else "Không/Thiếu",
    )

    quality_col3.metric(
        "KHỐI LƯỢNG HỢP LỆ",
        "Có" if bool_value(volume_valid) else "Không/Thiếu",
    )

    quality_col4.metric(
        "GIÁ TRỊ HỢP LỆ",
        "Có" if bool_value(value_valid) else "Không/Thiếu",
    )

    # -----------------------------------------------------
    # 14. RAW DATA
    # -----------------------------------------------------

    with st.expander("XEM DỮ LIỆU CHI TIẾT CỦA PHIÊN"):

        raw_fields = [
            "tradingDate",
            "symbol",
            "board",
            "close_summary",
            "stock_return",
            "adjusted_return",
            "volume",
            "value",
            "price_rolling_median",
            "price_rolling_mad",
            "mz_price",
            "volume_rolling_median",
            "volume_rolling_mad",
            "mz_volume",
            "value_rolling_median",
            "value_rolling_mad",
            "mz_value",
            "price_anomaly",
            "volume_anomaly",
            "value_anomaly",
            "trading_activity_anomaly",
            "scorable_groups",
            "alert_level",
            "data_quality_flag",
        ]

        raw_fields = [
            column
            for column in raw_fields
            if column in current.index
        ]

        raw_data = pd.DataFrame({
            "Chỉ tiêu": raw_fields,
            "Giá trị": [
                current[column]
                for column in raw_fields
            ],
        })

        st.dataframe(
            raw_data,
            use_container_width=True,
            hide_index=True,
        )

    # -----------------------------------------------------
    # 15. INTERPRETATION LIMITS
    # -----------------------------------------------------

    with st.expander("GIỚI HẠN DIỄN GIẢI VÀ PHƯƠNG PHÁP"):

        st.markdown(
            """
            - Modified Z-score đo lường độ lệch thống kê so với
              lịch sử của cổ phiếu, không xác định nguyên nhân.
            - Cửa sổ lịch sử của mô hình sử dụng tối đa 60 phiên
              trước phiên đang phân tích; không sử dụng dữ liệu
              tương lai để tính tín hiệu tại phiên đó.
            - Tín hiệu bất thường không đồng nghĩa với hành vi
              thao túng hoặc vi phạm trên thị trường.
            - Dữ liệu khối lượng và giá trị giao dịch có thể chịu
              ảnh hưởng bởi thanh khoản và mức độ đầy đủ của dữ liệu.
            - Kết quả T+1 là kiểm chứng trên dữ liệu lịch sử,
              không phải dự báo lợi suất phiên kế tiếp.
            - Hệ thống không đưa ra khuyến nghị mua, bán hoặc
              dự báo giá cổ phiếu.
            """
        )

    st.caption(
        "SMART STOCK ALERT – Công cụ giám sát bất thường "
        "giao dịch cổ phiếu. Không phải hệ thống khuyến nghị "
        "mua bán hoặc dự báo giá."
    )
