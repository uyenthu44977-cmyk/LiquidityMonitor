
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.data_loader import (
    MODEL_THRESHOLD,
    MODEL_WINDOW,
    get_anomaly_view,
)
from components.filters import (
    apply_scope,
    get_selected_filters,
    render_global_filters,
)
from components.metric_cards import render_metric_row
from components.charts import render_plotly_chart


# =========================================================
# SMART STOCK ALERT
# TRANG 1 - TỔNG QUAN THỊ TRƯỜNG
# =========================================================

LEVELS_ORDER = [
    "CANH_BAO",
    "THEO_DOI",
    "THIEU_DU_LIEU",
    "KHONG_CO_CANH_BAO",
]

LEVEL_LABELS = {
    "CANH_BAO": "Cảnh báo",
    "THEO_DOI": "Theo dõi",
    "THIEU_DU_LIEU": "Thiếu dữ liệu",
    "KHONG_CO_CANH_BAO": "Không có cảnh báo",
}

LEVEL_COLORS = {
    "Cảnh báo": "#C44D4D",
    "Theo dõi": "#D49A32",
    "Thiếu dữ liệu": "#AAB4C0",
    "Không có cảnh báo": "#168C83",
}

LEVEL_PRIORITY = {
    "CANH_BAO": 0,
    "THEO_DOI": 1,
    "THIEU_DU_LIEU": 2,
    "KHONG_CO_CANH_BAO": 3,
}

SIGNAL_GROUPS = [
    "Chỉ bất thường giá",
    "Chỉ bất thường hoạt động",
    "Đồng thời cả hai nhóm",
]

SIGNAL_COLORS = {
    "Chỉ bất thường giá": "#4479A8",
    "Chỉ bất thường hoạt động": "#168C83",
    "Đồng thời cả hai nhóm": "#C44D4D",
}

COMPOSITION_COLORS = {
    "Chỉ bất thường giá": "#4479A8",
    "Chỉ bất thường hoạt động": "#168C83",
    "Đồng thời cả hai nhóm": "#C44D4D",
    "Không có tín hiệu": "#AAB4C0",
    "Thiếu dữ liệu": "#E3E8EE",
}

NAVY = "#1F3A5F"


# =========================================================
# 1. HÀM HỖ TRỢ
# =========================================================

def _streamlit_version():
    try:
        parts = st.__version__.split(".")[:2]
        return tuple(int(part) for part in parts)
    except (ValueError, AttributeError):
        return (0, 0)


STRETCH = (
    {"width": "stretch"}
    if _streamlit_version() >= (1, 50)
    else {"use_container_width": True}
)


def fmt_int(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{int(value):,}"


def fmt_pct(value, digits=2):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.{digits}f}%"


def safe_rate(numerator, denominator):
    if denominator is None or pd.isna(denominator) or denominator <= 0:
        return float("nan")
    return numerator / denominator * 100


def bool_series(df, column):
    """Chuẩn hóa cột boolean, tránh lỗi khi dữ liệu có NaN."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)

    return df[column].fillna(False).astype(bool)


def style_figure(fig, height=360):
    fig.update_layout(
        height=height,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(
            family="Inter, Segoe UI, sans-serif",
            color="#25364A",
        ),
        margin=dict(l=25, r=25, t=35, b=25),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#EDF1F5", zeroline=False)

    return fig


def show_chart(fig, height=360):
    style_figure(fig, height)
    render_plotly_chart(fig, **STRETCH)


def show_table(df, column_config=None):
    st.dataframe(
        df,
        hide_index=True,
        column_config=column_config,
        **STRETCH,
    )


def show_empty_message(message):
    st.info(message)


def render_page_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="section-heading">
            <div>
                <div class="section-title">{title}</div>
                <div class="section-subtitle">{subtitle}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 2. TỔNG HỢP TRẠNG THÁI
# =========================================================

def summarize_levels(df):
    """
    Tóm tắt một phiên.
    Mỗi dòng tương ứng một mã cổ phiếu trong một phiên.
    """

    level = df["alert_level"]

    total = int(len(df))
    scorable = int(bool_series(df, "is_scorable").sum())

    warn = int((level == "CANH_BAO").sum())
    watch = int((level == "THEO_DOI").sum())
    missing = int((level == "THIEU_DU_LIEU").sum())
    none = int((level == "KHONG_CO_CANH_BAO").sum())

    price_anomalies = int(bool_series(df, "price_anomaly").sum())
    activity_anomalies = int(
        bool_series(df, "trading_activity_anomaly").sum()
    )

    alerted = warn + watch

    return {
        "total": total,
        "scorable": scorable,
        "warn": warn,
        "watch": watch,
        "missing": missing,
        "none": none,
        "alerted": alerted,
        "price_anomalies": price_anomalies,
        "activity_anomalies": activity_anomalies,
        "signal_rate": safe_rate(alerted, scorable),
        "warn_rate": safe_rate(warn, scorable),
    }


# =========================================================
# 3. TẢI DỮ LIỆU
# =========================================================

def load_overview_data():
    try:
        df = get_anomaly_view()

    except Exception as exc:
        st.error(f"Không thể tải dữ liệu cảnh báo: {exc}")
        return None

    if df is None or df.empty:
        st.warning("File dữ liệu cảnh báo hiện không có bản ghi.")
        return None

    required = {
        "symbol",
        "board",
        "tradingDate",
        "alert_level",
        "is_scorable",
        "is_signal",
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        st.error(
            "Dữ liệu cảnh báo thiếu các cột bắt buộc: "
            + ", ".join(sorted(missing_columns))
        )
        return None

    return df


# =========================================================
# 4. DIỄN BIẾN THEO PHIÊN
# =========================================================

def build_trend(scope_all, end_date):
    """
    Tối đa MODEL_WINDOW phiên kết thúc tại end_date.
    Không lọc theo một ngày duy nhất.
    """

    dates = pd.DatetimeIndex(
        scope_all["tradingDate"].dropna().unique()
    ).sort_values()

    if end_date is not None:
        dates = dates[dates <= pd.Timestamp(end_date)]

    dates = dates[-MODEL_WINDOW:]

    if len(dates) == 0:
        return None, None

    rows = scope_all[
        scope_all["tradingDate"].isin(dates)
    ].copy()

    counts = (
        rows.groupby(["tradingDate", "alert_level"])
        .size()
        .unstack(fill_value=0)
    )

    for level in LEVELS_ORDER:
        if level not in counts.columns:
            counts[level] = 0

    counts = counts[LEVELS_ORDER].copy()
    counts["total"] = counts[LEVELS_ORDER].sum(axis=1)

    scorable_by_date = (
        rows.groupby("tradingDate")["is_scorable"].sum()
    )

    counts["scorable"] = (
        scorable_by_date.reindex(counts.index).fillna(0)
    )

    denominator = counts["scorable"].where(
        counts["scorable"] > 0
    )

    counts["signal_rate"] = (
        (counts["CANH_BAO"] + counts["THEO_DOI"])
        / denominator
        * 100
    )

    counts["warn_rate"] = (
        counts["CANH_BAO"] / denominator * 100
    )

    if "broad_market_volatility_day" in rows.columns:
        counts["broad_day"] = (
            rows.groupby("tradingDate")[
                "broad_market_volatility_day"
            ]
            .max()
            .reindex(counts.index)
            .fillna(False)
        )

    return counts.reset_index(), rows


# =========================================================
# 5. KPI
# =========================================================

def render_kpis(summary):

    metrics = [
        {
            "label": "TỔNG SỐ MÃ",
            "value": fmt_int(summary["total"]),
            "description": "Số mã trong phạm vi lọc tại phiên đang xem",
            "color": "info",
        },
        {
            "label": "ĐỦ ĐIỀU KIỆN CHẤM ĐIỂM",
            "value": fmt_int(summary["scorable"]),
            "description": "Có đủ lịch sử để mô hình chấm điểm",
            "color": "teal",
        },
        {
            "label": "MÃ CÓ TÍN HIỆU",
            "value": fmt_int(summary["alerted"]),
            "description": (
                f"Cảnh báo: {summary['warn']:,} | "
                f"Theo dõi: {summary['watch']:,}"
            ),
            "color": "danger",
        },
        {
            "label": "TỶ LỆ CÓ TÍN HIỆU",
            "value": fmt_pct(summary["signal_rate"]),
            "description": "Số mã có tín hiệu / số mã đủ điều kiện",
            "color": "warning",
        },
        {
            "label": "BẤT THƯỜNG GIÁ",
            "value": fmt_int(summary["price_anomalies"]),
            "description": "Mã có tín hiệu bất thường về giá",
            "color": "gold",
        },
        {
            "label": "BẤT THƯỜNG HOẠT ĐỘNG",
            "value": fmt_int(summary["activity_anomalies"]),
            "description": "Mã có tín hiệu bất thường hoạt động giao dịch",
            "color": "teal",
        },
    ]

    render_metric_row(metrics)

    st.caption(
        f"Tỷ lệ có tín hiệu = ({summary['warn']:,} + "
        f"{summary['watch']:,}) / {summary['scorable']:,} = "
        f"{fmt_pct(summary['signal_rate'])}. "
        "Mẫu số chỉ gồm mã đủ điều kiện chấm điểm. "
        "Mã thiếu dữ liệu không được tính là mã không có bất thường."
        if summary["scorable"] > 0
        else
        "Chưa có mã đủ điều kiện chấm điểm trong phạm vi đang chọn. "
        "Do đó chưa thể tính tỷ lệ có tín hiệu."
    )


# =========================================================
# 6. CẢNH BÁO BIẾN ĐỘNG TOÀN THỊ TRƯỜNG
# =========================================================

def render_market_banner(current):

    if "broad_market_volatility_day" not in current.columns:
        return

    flagged = bool_series(
        current,
        "broad_market_volatility_day",
    ).any()

    if not flagged:
        return

    detail = ""

    required = {
        "market_median_abs_return_pct",
        "market_volatility_threshold",
    }

    if required.issubset(current.columns):

        value = current["market_median_abs_return_pct"].dropna()
        threshold = current["market_volatility_threshold"].dropna()

        if not value.empty and not threshold.empty:
            detail = (
                f" Trung vị |lợi suất| toàn thị trường là "
                f"{value.iloc[0]:.2f}%, vượt ngưỡng "
                f"{threshold.iloc[0]:.2f}%."
            )

    st.warning(
        "Phiên này được đánh dấu là phiên thị trường biến động rộng."
        + detail
        + " Nhiều cổ phiếu có thể cùng xuất hiện tín hiệu do biến động "
        "chung của thị trường. Điều này không xác định nguyên nhân "
        "của từng cổ phiếu."
    )


# =========================================================
# 7. BIỂU ĐỒ TRẠNG THÁI
# =========================================================

def render_status_bar(summary):

    rows = pd.DataFrame({
        "Trạng thái": [
            LEVEL_LABELS[level] for level in LEVELS_ORDER
        ],
        "Số mã": [
            summary["warn"],
            summary["watch"],
            summary["missing"],
            summary["none"],
        ],
    })

    total = max(summary["total"], 1)
    rows["Tỷ trọng"] = rows["Số mã"] / total * 100

    fig = px.bar(
        rows,
        x="Số mã",
        y="Trạng thái",
        orientation="h",
        color="Trạng thái",
        color_discrete_map=LEVEL_COLORS,
        text=rows.apply(
            lambda r: (
                f"{int(r['Số mã']):,} "
                f"({r['Tỷ trọng']:.1f}%)"
            ),
            axis=1,
        ),
        category_orders={
            "Trạng thái": [
                LEVEL_LABELS[level] for level in LEVELS_ORDER
            ]
        },
    )

    fig.update_layout(showlegend=False, yaxis_title=None)
    fig.update_yaxes(autorange="reversed")

    show_chart(fig, 300)


# =========================================================
# 8. BIỂU ĐỒ DIỄN BIẾN
# =========================================================

def render_alert_trend(trend, selected_date, summary):

    render_page_heading(
        "DIỄN BIẾN BẤT THƯỜNG",
        "Số mã có tín hiệu và tỷ lệ trên số mã đủ điều kiện, "
        f"tối đa {MODEL_WINDOW} phiên kết thúc tại phiên đang chọn",
    )

    if trend is None or trend.empty:
        show_empty_message(
            "Không có dữ liệu để xây dựng diễn biến cảnh báo."
        )
        return

    if len(trend) < 2:
        st.info(
            "Phạm vi hiện tại chỉ có một phiên. "
            "Hiển thị cơ cấu trạng thái thay cho biểu đồ thời gian."
        )
        render_status_bar(summary)
        return

    marker_x = pd.Timestamp(selected_date).strftime("%Y-%m-%d")

    # Biểu đồ số mã có tín hiệu
    st.markdown("**Số mã có tín hiệu theo phiên**")

    fig = go.Figure()

    for level in ["CANH_BAO", "THEO_DOI"]:
        name = LEVEL_LABELS[level]

        fig.add_trace(
            go.Bar(
                x=trend["tradingDate"],
                y=trend[level],
                name=name,
                marker_color=LEVEL_COLORS[name],
                hovertemplate=(
                    "%{x|%d/%m/%Y}<br>"
                    + name
                    + ": %{y:,} mã<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        xaxis_title="Ngày giao dịch",
        yaxis_title="Số cổ phiếu",
        hovermode="x unified",
    )

    if "broad_day" in trend.columns:

        broad = trend[
            trend["broad_day"].fillna(False).astype(bool)
        ]

        if not broad.empty:
            top = (
                trend["CANH_BAO"] + trend["THEO_DOI"]
            ).max()

            fig.add_trace(
                go.Scatter(
                    x=broad["tradingDate"],
                    y=[
                        top * 1.1 if top > 0 else 1
                    ] * len(broad),
                    mode="markers",
                    marker=dict(
                        symbol="triangle-down",
                        size=9,
                        color=NAVY,
                    ),
                    name="Thị trường biến động rộng",
                    hovertemplate=(
                        "%{x|%d/%m/%Y}<br>"
                        "Thị trường biến động rộng<extra></extra>"
                    ),
                )
            )

    fig.add_shape(
        type="line",
        x0=marker_x,
        x1=marker_x,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color=NAVY, width=1.5, dash="dot"),
    )

    show_chart(fig, 360)

    st.caption(
        "Biểu đồ thể hiện số mã Cảnh báo và Theo dõi. "
        "Không đưa trạng thái Không có cảnh báo vào biểu đồ này "
        "để tránh làm hai nhóm tín hiệu khó quan sát. "
        "Đường chấm đứng là phiên đang phân tích."
    )

    # Biểu đồ tỷ lệ
    st.markdown("**Tỷ lệ có tín hiệu theo phiên (%)**")

    rate = go.Figure()

    customdata = np.column_stack([
        trend["CANH_BAO"] + trend["THEO_DOI"],
        trend["scorable"],
    ])

    rate.add_trace(
        go.Scatter(
            x=trend["tradingDate"],
            y=trend["signal_rate"],
            mode="lines+markers",
            name="Có tín hiệu",
            line=dict(color="#D49A32", width=2),
            marker=dict(size=5),
            customdata=customdata,
            hovertemplate=(
                "%{x|%d/%m/%Y}<br>"
                "Tỷ lệ có tín hiệu: %{y:.2f}%<br>"
                "Số mã có tín hiệu: %{customdata[0]:,.0f}<br>"
                "Số mã đủ điều kiện: %{customdata[1]:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    rate.add_trace(
        go.Scatter(
            x=trend["tradingDate"],
            y=trend["warn_rate"],
            mode="lines+markers",
            name="Cảnh báo",
            line=dict(color="#C44D4D", width=2),
            marker=dict(size=5),
            hovertemplate=(
                "%{x|%d/%m/%Y}<br>"
                "Tỷ lệ cảnh báo: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    rate.update_layout(
        xaxis_title="Ngày giao dịch",
        yaxis_title="Tỷ lệ trên số mã đủ điều kiện (%)",
        hovermode="x unified",
    )

    rate.add_shape(
        type="line",
        x0=marker_x,
        x1=marker_x,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color=NAVY, width=1.5, dash="dot"),
    )

    show_chart(rate, 310)

    st.caption(
        "Các phiên không có mã đủ điều kiện chấm điểm sẽ không có "
        "giá trị tỷ lệ. Dashboard để trống thay vì quy về 0%."
    )


# =========================================================
# 9. SO SÁNH THEO SÀN
# =========================================================

def build_board_table(current, trend_rows, selected_date):

    rows = []

    history = {}

    # Chỉ lấy các phiên TRƯỚC phiên đang xem.
    if trend_rows is not None and not trend_rows.empty:

        previous_rows = trend_rows[
            trend_rows["tradingDate"] < pd.Timestamp(selected_date)
        ].copy()

        if not previous_rows.empty:

            by_day = (
                previous_rows.groupby(["tradingDate", "board"])
                .agg(
                    scorable=("is_scorable", "sum"),
                    signal=("is_signal", "sum"),
                )
            )

            by_day["rate"] = (
                by_day["signal"]
                / by_day["scorable"].where(
                    by_day["scorable"] > 0
                )
                * 100
            )

            history = (
                by_day.groupby("board")["rate"]
                .mean()
                .to_dict()
            )

    for board, group in current.groupby("board"):

        summary = summarize_levels(group)

        rows.append({
            "board": board,
            "total": summary["total"],
            "scorable": summary["scorable"],
            "warn": summary["warn"],
            "watch": summary["watch"],
            "alerted": summary["alerted"],
            "missing": summary["missing"],
            "signal_rate": summary["signal_rate"],
            "warn_rate": summary["warn_rate"],
            "history_rate": history.get(
                board,
                float("nan"),
            ),
        })

    return pd.DataFrame(rows)


def render_board_comparison(board_df):

    render_page_heading(
        "SO SÁNH THEO SÀN",
        "Tỷ lệ có tín hiệu tại phiên đang xem và trung bình "
        "các phiên trước đó",
    )

    if board_df is None or board_df.empty:
        show_empty_message("Không có dữ liệu để so sánh các sàn.")
        return

    plot_df = board_df.dropna(subset=["signal_rate"])

    if plot_df.empty:
        show_empty_message(
            "Không sàn nào có mã đủ điều kiện chấm điểm "
            "để tính tỷ lệ."
        )
        return

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=plot_df["board"],
            y=plot_df["signal_rate"],
            name="Có tín hiệu - phiên đang xem",
            marker_color="#D49A32",
            text=plot_df["signal_rate"].map(
                lambda v: f"{v:.2f}%"
            ),
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Có tín hiệu: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Bar(
            x=plot_df["board"],
            y=plot_df["warn_rate"],
            name="Cảnh báo - phiên đang xem",
            marker_color="#C44D4D",
            text=plot_df["warn_rate"].map(
                lambda v: f"{v:.2f}%"
            ),
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Cảnh báo: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    history = plot_df.dropna(subset=["history_rate"])

    if not history.empty:
        fig.add_trace(
            go.Scatter(
                x=history["board"],
                y=history["history_rate"],
                mode="markers",
                name="Trung bình các phiên trước",
                marker=dict(
                    symbol="diamond",
                    size=11,
                    color=NAVY,
                ),
                hovertemplate=(
                    "%{x}<br>"
                    "Trung bình các phiên trước: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        xaxis_title="Sàn giao dịch",
        yaxis_title="Tỷ lệ trên số mã đủ điều kiện (%)",
    )

    show_chart(fig, 350)

    display = board_df.rename(columns={
        "board": "Sàn",
        "total": "Tổng số mã",
        "scorable": "Mã đủ điều kiện",
        "warn": "Cảnh báo",
        "watch": "Theo dõi",
        "alerted": "Mã có tín hiệu",
        "missing": "Thiếu dữ liệu",
        "signal_rate": "Có tín hiệu (%)",
        "warn_rate": "Cảnh báo (%)",
        "history_rate": "TB các phiên trước (%)",
    })

    show_table(
        display,
        column_config={
            "Có tín hiệu (%)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Cảnh báo (%)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "TB các phiên trước (%)": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

    st.caption(
        "Trung bình các phiên trước chỉ sử dụng dữ liệu có ngày "
        "giao dịch nhỏ hơn phiên đang xem, không đưa phiên hiện tại "
        "vào nhóm lịch sử. Tỷ lệ giữa các sàn cần được xem cùng số "
        "mã đủ điều kiện vì quy mô mẫu khác nhau."
    )


# =========================================================
# 10. CƠ CẤU NHÓM TÍN HIỆU
# =========================================================

def build_signal_table(current):

    if "signal_group" not in current.columns:
        return None

    signal = current[
        bool_series(current, "is_signal")
    ].copy()

    if signal.empty:
        return pd.DataFrame(
            0,
            index=SIGNAL_GROUPS,
            columns=["CANH_BAO", "THEO_DOI", "Tổng"],
        )

    counts = pd.crosstab(
        signal["signal_group"],
        signal["alert_level"],
    )

    counts = counts.reindex(
        SIGNAL_GROUPS,
        fill_value=0,
    )

    for level in ["CANH_BAO", "THEO_DOI"]:
        if level not in counts.columns:
            counts[level] = 0

    counts["Tổng"] = (
        counts["CANH_BAO"] + counts["THEO_DOI"]
    )

    return counts


def build_state_composition(current):
    """
    Cơ cấu 5 nhóm:
    - Chỉ bất thường giá
    - Chỉ bất thường hoạt động
    - Đồng thời cả hai
    - Không có tín hiệu
    - Thiếu dữ liệu

    Nhóm bất thường lấy từ hai biến tín hiệu của mô hình.
    """

    level = current["alert_level"]

    missing = level == "THIEU_DU_LIEU"
    no_alert = level == "KHONG_CO_CANH_BAO"

    if {
        "price_anomaly",
        "trading_activity_anomaly",
    }.issubset(current.columns):

        price = bool_series(current, "price_anomaly")
        activity = bool_series(
            current,
            "trading_activity_anomaly",
        )

    elif "signal_group" in current.columns:

        price = current["signal_group"].isin([
            "Chỉ bất thường giá",
            "Đồng thời cả hai nhóm",
        ])

        activity = current["signal_group"].isin([
            "Chỉ bất thường hoạt động",
            "Đồng thời cả hai nhóm",
        ])

    else:
        return None

    # Không đưa các dòng thiếu dữ liệu vào các nhóm tín hiệu.
    price_only = price & ~activity & ~missing
    activity_only = activity & ~price & ~missing
    both = price & activity & ~missing

    counts = {
        "Chỉ bất thường giá": int(price_only.sum()),
        "Chỉ bất thường hoạt động": int(activity_only.sum()),
        "Đồng thời cả hai nhóm": int(both.sum()),
        "Không có tín hiệu": int(no_alert.sum()),
        "Thiếu dữ liệu": int(missing.sum()),
    }

    result = pd.DataFrame({
        "Nhóm": list(counts.keys()),
        "Số mã": list(counts.values()),
    })

    result["Tỷ trọng"] = (
        result["Số mã"] / max(len(current), 1) * 100
    )

    return result


def render_signal_composition(
    signal_table,
    state_table,
    summary,
):

    render_page_heading(
        "CƠ CẤU TÍN HIỆU VÀ TRẠNG THÁI",
        "Phân loại toàn bộ mã trong phiên theo nhóm bất thường "
        "và tình trạng chấm điểm",
    )

    if state_table is None:
        st.info(
            "Không thể xác định cơ cấu tín hiệu do thiếu dữ liệu "
            "price_anomaly và trading_activity_anomaly."
        )
        return

    if state_table.empty:
        show_empty_message("Không có dữ liệu để phân loại.")
        return

    # Donut: toàn bộ trạng thái
    fig = px.pie(
        state_table,
        names="Nhóm",
        values="Số mã",
        hole=0.55,
        color="Nhóm",
        color_discrete_map=COMPOSITION_COLORS,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        hovertemplate=(
            "%{label}<br>"
            "Số mã: %{value:,}<br>"
            "Tỷ trọng: %{percent}<extra></extra>"
        ),
    )

    fig.update_layout(showlegend=True)

    show_chart(fig, 340)

    display = state_table.rename(columns={
        "Nhóm": "Nhóm phân loại",
        "Số mã": "Số lượng",
        "Tỷ trọng": "Tỷ trọng (%)",
    })

    show_table(
        display,
        column_config={
            "Tỷ trọng (%)": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

    st.caption(
        "Tỷ trọng trong biểu đồ được tính trên tổng số mã trong "
        "phạm vi phiên đang xem, bao gồm cả mã thiếu dữ liệu. "
        "Thiếu dữ liệu được tách riêng, không gộp vào nhóm "
        "không có tín hiệu."
    )

    # Bảng chi tiết trạng thái Cảnh báo / Theo dõi
    if signal_table is not None and not signal_table.empty:

        st.markdown("**Chi tiết nhóm tín hiệu theo cấp độ**")

        detail = signal_table.reset_index().rename(
            columns={
                "signal_group": "Nhóm tín hiệu",
                "CANH_BAO": "Cảnh báo",
                "THEO_DOI": "Theo dõi",
                "Tổng": "Tổng số mã",
            }
        )

        show_table(detail)


# =========================================================
# 11. TOP 10 MÃ ĐÁNG CHÚ Ý
# =========================================================

def build_top_table(filtered, limit=10):

    if filtered is None or filtered.empty:
        return pd.DataFrame()

    data = filtered[
        bool_series(filtered, "is_signal")
    ].copy()

    if data.empty:
        return pd.DataFrame()

    data["_priority"] = (
        data["alert_level"]
        .map(LEVEL_PRIORITY)
        .fillna(9)
    )

    if "rank_mz" not in data.columns:
        data["rank_mz"] = np.nan

    data = data.sort_values(
        ["_priority", "rank_mz"],
        ascending=[True, False],
        na_position="last",
    ).head(limit)

    # Giá đóng cửa: ưu tiên close_summary, sau đó close_ohlcv.
    if "close_summary" in data.columns:
        data["display_close"] = data["close_summary"]
    elif "close_ohlcv" in data.columns:
        data["display_close"] = data["close_ohlcv"]
    else:
        data["display_close"] = np.nan

    return data


def render_top_anomalies(top, summary):

    render_page_heading(
        "TOP 10 MÃ ĐÁNG CHÚ Ý",
        "Xếp theo cấp độ tín hiệu, sau đó theo mức lệch lớn nhất "
        "so với lịch sử của từng cổ phiếu",
    )

    if top is None or top.empty:

        if summary["scorable"] == 0:
            show_empty_message(
                "Chưa có mã đủ điều kiện chấm điểm trong phiên này."
            )
        else:
            show_empty_message(
                "Không có mã Cảnh báo hoặc Theo dõi trong phạm vi lọc."
            )

        return

    columns = {
        "symbol": "Mã cổ phiếu",
        "board": "Sàn",
        "alert_level": "Trạng thái",
        "display_close": "Giá đóng cửa",
        "stock_return": "Biến động giá (%)",
        "volume": "Khối lượng giao dịch",
        "value": "Giá trị giao dịch",
        "mz_price": "MZ giá",
        "activity_max_mz": "MZ hoạt động",
        "volume_vs_median": "KL / trung vị (lần)",
        "value_vs_median": "GTGD / trung vị (lần)",
        "signal_group": "Nhóm tín hiệu",
    }

    available = [
        col for col in columns
        if col in top.columns
    ]

    display = top[available].copy()

    if "alert_level" in display.columns:
        display["alert_level"] = (
            display["alert_level"]
            .map(LEVEL_LABELS)
            .fillna(display["alert_level"])
        )

    display = display.rename(columns=columns)

    number_config = {}

    for column in [
        "Giá đóng cửa",
        "Giá trị giao dịch",
    ]:
        if column in display.columns:
            number_config[column] = (
                st.column_config.NumberColumn(
                    format="localized"
                )
            )

    if "Khối lượng giao dịch" in display.columns:
        number_config["Khối lượng giao dịch"] = (
            st.column_config.NumberColumn(
                format="localized"
            )
        )

    for column in [
        "Biến động giá (%)",
        "MZ giá",
        "MZ hoạt động",
        "KL / trung vị (lần)",
        "GTGD / trung vị (lần)",
    ]:
        if column in display.columns:
            number_config[column] = (
                st.column_config.NumberColumn(
                    format="%.2f"
                )
            )

    show_table(
        display,
        column_config=number_config,
    )

    st.caption(
        "Giá đóng cửa, khối lượng và giá trị giao dịch được lấy "
        "từ dữ liệu phiên tương ứng. MZ giá xét bất thường theo "
        "hai phía; tín hiệu hoạt động được xác định theo logic "
        "mô hình. Các tỷ lệ so với trung vị phản ánh mức độ khác "
        f"biệt so với lịch sử. Ngưỡng Modified Z-score: "
        f"{MODEL_THRESHOLD}. Đây không phải khuyến nghị đầu tư."
    )


# =========================================================
# 12. NHẬN ĐỊNH TỰ ĐỘNG
# =========================================================

def build_insights(
    current,
    summary,
    trend,
    selected_date,
    board_df,
    signal_table,
    top,
):

    items = []
    date_text = pd.Timestamp(selected_date).strftime("%d/%m/%Y")

    # 1. Mức độ tín hiệu
    if summary["scorable"] > 0:

        text = (
            f"Phiên {date_text} có {summary['warn']:,} mã Cảnh báo "
            f"và {summary['watch']:,} mã Theo dõi trong "
            f"{summary['scorable']:,} mã đủ điều kiện chấm điểm. "
            f"Tỷ lệ có tín hiệu là {fmt_pct(summary['signal_rate'])}."
        )

        previous = pd.Series(dtype=float)

        if trend is not None and len(trend) > 1:
            previous = trend.loc[
                trend["tradingDate"] < pd.Timestamp(selected_date),
                "signal_rate",
            ].dropna()

        if len(previous) >= 20:

            mean = previous.mean()
            std = previous.std()

            if pd.notna(std):

                if summary["signal_rate"] > mean + std:
                    position = "cao hơn mức trung bình lịch sử một độ lệch chuẩn"
                elif summary["signal_rate"] < mean - std:
                    position = "thấp hơn mức trung bình lịch sử một độ lệch chuẩn"
                else:
                    position = "nằm trong khoảng một độ lệch chuẩn quanh trung bình lịch sử"

                text += (
                    f" So với {len(previous)} phiên trước "
                    f"(trung bình {fmt_pct(mean)}), tỷ lệ này {position}."
                )

        items.append(("Mức độ bất thường", [text]))

    else:
        items.append((
            "Mức độ bất thường",
            [
                "Không có mã đủ điều kiện chấm điểm trong phạm vi "
                "đang chọn, vì vậy chưa thể đánh giá tỷ lệ bất thường."
            ],
        ))

    # 2. Cấu trúc tín hiệu
    if signal_table is not None and not signal_table.empty:

        counts = signal_table["Tổng"]
        total_signal = int(counts.sum())

        if total_signal > 0:

            structure = [
                f"Trong {total_signal:,} mã có tín hiệu: "
                f"{int(counts.get('Chỉ bất thường giá', 0)):,} mã "
                "chỉ bất thường giá; "
                f"{int(counts.get('Chỉ bất thường hoạt động', 0)):,} mã "
                "chỉ bất thường hoạt động; "
                f"{int(counts.get('Đồng thời cả hai nhóm', 0)):,} mã "
                "có đồng thời hai nhóm tín hiệu."
            ]

            dominant = counts.idxmax()
            structure.append(
                f"Nhóm xuất hiện nhiều nhất là: {dominant.lower()}."
            )

            items.append(("Cấu trúc tín hiệu", structure))

        else:
            items.append((
                "Cấu trúc tín hiệu",
                ["Không có mã Cảnh báo hoặc Theo dõi trong phiên."],
            ))

    # 3. So sánh sàn
    if board_df is not None and not board_df.empty:

        valid = board_df.dropna(
            subset=["signal_rate"]
        )

        valid = valid[valid["scorable"] >= 30]

        if len(valid) >= 2:

            high = valid.loc[valid["signal_rate"].idxmax()]
            low = valid.loc[valid["signal_rate"].idxmin()]

            items.append((
                "So sánh các sàn",
                [
                    f"Tỷ lệ có tín hiệu cao nhất trong các sàn có ít "
                    f"nhất 30 mã đủ điều kiện là {high['board']} "
                    f"({fmt_pct(high['signal_rate'])}); thấp nhất là "
                    f"{low['board']} ({fmt_pct(low['signal_rate'])}). "
                    "Đây là so sánh tỷ lệ mô tả, không phải kết luận "
                    "sàn nào có rủi ro cao hơn."
                ],
            ))

    # 4. Mã đáng chú ý
    if top is not None and not top.empty:

        names = []

        for _, row in top.head(3).iterrows():

            label = LEVEL_LABELS.get(
                row["alert_level"],
                row["alert_level"],
            )

            move = row.get("stock_return")

            move_text = (
                f", biến động giá {move:+.2f}%"
                if pd.notna(move)
                else ""
            )

            names.append(
                f"{row['symbol']} ({row['board']}, "
                f"{label}{move_text})"
            )

        items.append((
            "Mã đáng chú ý",
            [
                "Các mã đứng đầu danh sách: "
                + "; ".join(names)
                + ". Đây là các mã có độ lệch lớn so với lịch sử "
                "riêng, không xác định nguyên nhân biến động."
            ],
        ))

    # 5. Chất lượng và giới hạn
    limits = []

    if summary["total"] > 0:
        missing_rate = safe_rate(
            summary["missing"],
            summary["total"],
        )

        limits.append(
            f"Có {summary['missing']:,} mã thiếu dữ liệu "
            f"({fmt_pct(missing_rate)} tổng số mã trong phạm vi). "
            "Những mã này chưa được chấm điểm, không được xem là "
            "mã không có bất thường."
        )

    if "price_adjustment_suspect" in current.columns:

        flagged = int(
            bool_series(
                current,
                "price_adjustment_suspect",
            ).sum()
        )

        if flagged > 0:
            limits.append(
                f"Có {flagged:,} mã bị gắn cờ nghi ngờ điều chỉnh giá. "
                "Cần thận trọng khi diễn giải lợi suất của các mã này."
            )

    limits.append(
        "Tín hiệu cho biết dữ liệu phiên hiện tại khác biệt so với "
        "lịch sử của cổ phiếu. Mô hình không xác định nguyên nhân, "
        "không dự báo giá và không đưa ra khuyến nghị mua bán."
    )

    items.append(("Giới hạn khi diễn giải", limits))

    return items


def render_insights(items):

    render_page_heading(
        "NHẬN ĐỊNH TỪ DỮ LIỆU",
        "Nhận định được tổng hợp tự động từ số liệu đã lọc trên trang",
    )

    for title, sentences in items:

        st.markdown(f"**{title}**")

        for sentence in sentences:
            st.markdown(f"- {sentence}")


# =========================================================
# 13. GIẢI THÍCH PHƯƠNG PHÁP
# =========================================================

def render_method_explanation():

    with st.expander(
        "CÁCH ĐỌC TRANG TỔNG QUAN",
        expanded=False,
    ):

        st.markdown(
            f"""
            **Mã đủ điều kiện chấm điểm.** Mã có đủ lịch sử để mô hình
            tính điểm. Cửa sổ phân tích sử dụng tối đa {MODEL_WINDOW}
            phiên trước đó và yêu cầu tối thiểu 40 quan sát theo
            thiết kế mô hình.

            **Cảnh báo và Theo dõi.** Đây là hai trạng thái có tín hiệu
            của mô hình. Cảnh báo là cấp độ cao hơn Theo dõi.

            **Thiếu dữ liệu.** Mã chưa đủ điều kiện chấm điểm. Không
            được hiểu trạng thái này là không có bất thường.

            **Modified Z-score.**

            `MZ = 0,6745 × (x − trung vị) / MAD`

            Trong đó MAD là trung vị của độ lệch tuyệt đối so với
            trung vị. Ngưỡng mô hình là **{MODEL_THRESHOLD}**.

            **Bất thường giá.** Mô hình xem xét độ lệch giá theo
            hai phía tăng và giảm.

            **Bất thường hoạt động giao dịch.** Nhóm tín hiệu hoạt
            động được xác định theo logic mô hình từ dữ liệu hoạt
            động giao dịch, không suy ra chỉ từ cấp độ cảnh báo.

            **Tỷ lệ có tín hiệu.** Số mã Cảnh báo và Theo dõi chia
            cho số mã đủ điều kiện chấm điểm. Đây là tỷ lệ mô tả
            kết quả phân loại, không phải xác suất tăng giá hoặc
            giảm giá.

            **So sánh theo sàn.** Tỷ lệ được tính riêng trên số mã
            đủ điều kiện của từng sàn. Trung bình lịch sử chỉ lấy
            các phiên trước phiên đang xem.

            Dashboard phục vụ học tập và nghiên cứu. Công cụ không
            xác định nguyên nhân biến động, không dự báo giá và
            không đưa ra khuyến nghị đầu tư.
            """
        )


# =========================================================
# 14. TRANG CHÍNH
# =========================================================

def render_overview():

    render_page_heading(
        "TỔNG QUAN THỊ TRƯỜNG",
        "Giám sát hoạt động giao dịch bất thường của cổ phiếu "
        "HOSE, HNX và UPCOM",
    )

    df = load_overview_data()

    if df is None:
        return

    try:
        filtered = render_global_filters(
            df,
            show_symbol_search=False,
        )

    except Exception as exc:
        st.error(
            f"Không thể hiển thị bộ lọc dữ liệu: {exc}"
        )
        return

    selected = get_selected_filters()

    # Phạm vi dùng cho lịch sử:
    # giữ bộ lọc sàn và mã, không lọc ngày và cấp độ.
    scope_all = apply_scope(
        df,
        use_date=False,
        use_level=False,
        filters=selected,
    )

    if scope_all.empty:
        st.info(
            "Không có dữ liệu trong phạm vi sàn và mã cổ phiếu "
            "đang chọn."
        )
        return

    # Xác định phiên đang xem.
    if selected["date"] is not None:
        selected_ts = pd.Timestamp(selected["date"])
    else:
        selected_ts = scope_all["tradingDate"].max()

    current = scope_all[
        scope_all["tradingDate"] == selected_ts
    ].copy()

    if current.empty:
        st.info(
            f"Không có dữ liệu ngày {selected_ts:%d/%m/%Y} "
            "trong phạm vi đang chọn."
        )
        return

    summary = summarize_levels(current)

    st.caption(
        f"PHIÊN PHÂN TÍCH: {selected_ts:%d/%m/%Y} "
        f"| TỔNG SỐ MÃ: {summary['total']:,} "
        f"| NGUỒN: Snapshot dữ liệu đang được công bố"
    )

    # -----------------------------------------------------
    # KPI
    # -----------------------------------------------------

    render_page_heading(
        "CHỈ SỐ TỔNG QUAN",
        "Tình trạng cổ phiếu tại phiên đang chọn trong phạm vi lọc",
    )

    render_kpis(summary)

    render_market_banner(current)

    # -----------------------------------------------------
    # DIỄN BIẾN
    # -----------------------------------------------------

    trend, trend_rows = build_trend(
        scope_all,
        selected_ts,
    )

    render_alert_trend(
        trend,
        selected_ts,
        summary,
    )

    # -----------------------------------------------------
    # SO SÁNH SÀN VÀ CƠ CẤU TÍN HIỆU
    # -----------------------------------------------------

    board_df = build_board_table(
        current,
        trend_rows,
        selected_ts,
    )

    signal_table = build_signal_table(current)
    state_table = build_state_composition(current)

    col1, col2 = st.columns(2)

    with col1:
        render_board_comparison(board_df)

    with col2:
        render_signal_composition(
            signal_table,
            state_table,
            summary,
        )

    # -----------------------------------------------------
    # TOP 10
    # -----------------------------------------------------

    top = build_top_table(filtered)

    render_top_anomalies(
        top,
        summary,
    )

    # -----------------------------------------------------
    # NHẬN ĐỊNH
    # -----------------------------------------------------

    insights = build_insights(
        current,
        summary,
        trend,
        selected_ts,
        board_df,
        signal_table,
        top,
    )

    render_insights(insights)

    render_method_explanation()
