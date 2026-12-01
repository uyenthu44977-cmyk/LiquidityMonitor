
import streamlit as st
import pandas as pd
import numpy as np

from services.data_loader import get_data, get_dashboard_status


# =========================================================
# MODEL CONFIGURATION
# =========================================================

WINDOW = 60
MIN_OBSERVATIONS = 40
MZ_THRESHOLD = 3.5

BOARD_ORDER = ["HOSE", "HNX", "UPCOM"]


# =========================================================
# HELPERS
# =========================================================

def safe_text(value, default="Chưa có thông tin"):
    if value is None:
        return default

    text = str(value).strip()

    if not text or text.lower() in ["nan", "none"]:
        return default

    return text


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def format_number(value, decimals=0):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_pct(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}%"


def render_section_title(title, subtitle=None):
    st.markdown(f"### {title}")

    if subtitle:
        st.caption(subtitle)


def load_data(key):
    try:
        df = get_data(key)

        if df is None:
            return pd.DataFrame()

        return df.copy()

    except Exception:
        return pd.DataFrame()


def prepare_anomaly_data(df):
    if df.empty:
        return df

    df = df.copy()

    if "tradingDate" in df.columns:
        df["tradingDate"] = pd.to_datetime(
            df["tradingDate"],
            errors="coerce"
        )

    if "symbol" in df.columns:
        df["symbol"] = (
            df["symbol"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    if "board" in df.columns:
        df["board"] = (
            df["board"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

    if "is_stock" in df.columns:
        df["is_stock"] = (
            df["is_stock"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        df = df[df["is_stock"]].copy()

    return df


def get_dataset_statistics(df):
    if df.empty or "tradingDate" not in df.columns:
        return {}

    dates = pd.to_datetime(
        df["tradingDate"],
        errors="coerce"
    ).dropna()

    return {
        "rows": len(df),
        "symbols": (
            df["symbol"].nunique()
            if "symbol" in df.columns else 0
        ),
        "boards": (
            df["board"].nunique()
            if "board" in df.columns else 0
        ),
        "start_date": dates.min() if not dates.empty else None,
        "end_date": dates.max() if not dates.empty else None,
    }


def render_data_quality_table(df):
    if df.empty:
        st.info("Chưa có dữ liệu chất lượng để hiển thị.")
        return

    display = df.copy()

    if "flagged_pct" in display.columns:
        display["flagged_pct"] = numeric(
            display["flagged_pct"]
        ).map(
            lambda x: format_pct(x)
        )

    for col in ["total_rows", "flagged_rows"]:
        if col in display.columns:
            display[col] = numeric(
                display[col]
            ).map(
                lambda x: format_number(x)
            )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# MAIN PAGE
# =========================================================

def render_methodology():

    # =====================================================
    # HEADER
    # =====================================================

    st.markdown(
        """
        <div class="section-heading">
            <div>
                <div class="section-title">
                    PHƯƠNG PHÁP & GIỚI HẠN
                </div>
                <div class="section-subtitle">
                    Nguồn dữ liệu lịch sử, phương pháp phát hiện bất thường,
                    quy tắc cảnh báo và phương pháp kiểm chứng
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        status = get_dashboard_status() or {}
    except Exception:
        status = {}

    window = status.get("window", WINDOW)
    min_obs = status.get("min_observations", MIN_OBSERVATIONS)
    threshold = status.get("threshold", MZ_THRESHOLD)

    anomaly = prepare_anomaly_data(
        load_data("anomaly")
    )

    thresholds = load_data("thresholds")
    quality = load_data("backtest_quality")
    bootstrap = load_data("bootstrap_ci")
    control = load_data("control_group")
    signal_performance = load_data("signal_performance")
    missing_t1 = load_data("missing_t1")

    stats = get_dataset_statistics(anomaly)

    # =====================================================
    # 1. PRODUCT OVERVIEW
    # =====================================================

    render_section_title(
        "1. TỔNG QUAN HỆ THỐNG",
        "Mục tiêu, phạm vi và nguyên tắc hoạt động"
    )

    st.markdown(
        """
        **SMART STOCK ALERT** là hệ thống giám sát và phát hiện
        dấu hiệu giao dịch bất thường của cổ phiếu trên thị trường
        chứng khoán Việt Nam.

        Hệ thống đánh giá hành vi giao dịch của từng cổ phiếu
        so với lịch sử của chính cổ phiếu đó, thay vì chỉ so sánh
        các mã với nhau tại cùng một thời điểm.

        Mô hình tập trung vào hai nhóm tín hiệu:

        - **Bất thường giá:** Phát hiện biến động lợi suất điều chỉnh
          khác biệt đáng kể so với lịch sử của cổ phiếu.
        - **Bất thường hoạt động giao dịch:** Phát hiện khối lượng
          hoặc giá trị giao dịch khác biệt đáng kể so với lịch sử.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="content-card">
                <div class="content-card-title">
                    MỤC TIÊU
                </div>
                <div class="content-card-description">
                    Sàng lọc cổ phiếu có hành vi giao dịch khác thường,
                    hỗ trợ người dùng xác định đối tượng cần theo dõi
                    và nghiên cứu sâu hơn.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="content-card">
                <div class="content-card-title">
                    PHẠM VI
                </div>
                <div class="content-card-description">
                    Giám sát cổ phiếu thuộc HOSE, HNX và UPCOM.
                    Hệ thống không đưa ra khuyến nghị mua bán
                    và không dự báo giá cổ phiếu.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # =====================================================
    # 2. DATA SOURCE
    # =====================================================

    st.markdown("---")

    render_section_title(
        "2. NGUỒN DỮ LIỆU",
        "Nguồn cung cấp và cấu trúc dữ liệu đầu vào"
    )

    st.markdown(
        """
        Hệ thống sử dụng dữ liệu thị trường lịch sử từ
        **SSI FastConnect API**. Dữ liệu được thu thập,
        chuẩn hóa và lưu trữ trước khi đưa vào quy trình phân tích.

        **Các trường dữ liệu đầu vào chính**

        - Thông tin mã cổ phiếu và sàn giao dịch.
        - Giá mở cửa, giá cao nhất, giá thấp nhất và giá đóng cửa.
        - Lợi suất cổ phiếu và lợi suất điều chỉnh.
        - Khối lượng giao dịch.
        - Giá trị giao dịch.

        **Mục đích sử dụng:** Xây dựng dữ liệu lịch sử tham chiếu,
        tính toán các chỉ số bất thường và kiểm chứng mô hình.
        """
    )

    st.markdown("**Phạm vi dữ liệu lịch sử hiện tại**")

    if stats:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "SỐ QUAN SÁT",
            format_number(stats["rows"])
        )

        c2.metric(
            "SỐ MÃ CỔ PHIẾU",
            format_number(stats["symbols"])
        )

        c3.metric(
            "SỐ SÀN",
            format_number(stats["boards"])
        )

        date_range = "N/A"

        if stats["start_date"] is not None:
            date_range = (
                stats["start_date"].strftime("%d/%m/%Y")
                + " – "
                + stats["end_date"].strftime("%d/%m/%Y")
            )

        c4.metric(
            "GIAI ĐOẠN DỮ LIỆU",
            date_range
        )

    else:
        st.warning(
            "Không đọc được dữ liệu lịch sử từ snapshot hiện tại."
        )

    st.caption(
        "Các thống kê được tính trực tiếp từ bộ dữ liệu lịch sử "
        "mà dashboard đang sử dụng."
    )

    # =====================================================
    # 3. PROCESSING PIPELINE
    # =====================================================

    st.markdown("---")

    render_section_title(
        "3. QUY TRÌNH XỬ LÝ DỮ LIỆU",
        "Từ dữ liệu thị trường đến kết quả cảnh báo được công bố"
    )

    pipeline = [
        (
            "01",
            "Thu thập dữ liệu",
            "Lấy dữ liệu giao dịch lịch sử và thông tin cổ phiếu "
            "từ SSI FastConnect API."
        ),
        (
            "02",
            "Kiểm tra chất lượng",
            "Kiểm tra dữ liệu thiếu, dữ liệu không hợp lệ, "
            "mã cổ phiếu, sàn giao dịch và tính nhất quán của giá, khối lượng."
        ),
        (
            "03",
            "Tạo biến phân tích",
            "Xây dựng lợi suất điều chỉnh, log khối lượng "
            "và log giá trị giao dịch."
        ),
        (
            "04",
            "Xây dựng mức tham chiếu",
            "Sử dụng tối đa 60 phiên trước đó để tính median "
            "và MAD cho từng cổ phiếu."
        ),
        (
            "05",
            "Tính Modified Z-score",
            "Đánh giá mức độ lệch của quan sát hiện tại "
            "so với lịch sử tham chiếu."
        ),
        (
            "06",
            "Phân loại cảnh báo",
            "Kết hợp kết quả nhóm giá và nhóm hoạt động giao dịch "
            "để xác định trạng thái."
        ),
        (
            "07",
            "Kiểm chứng mô hình",
            "Đối chiếu các cảnh báo với biến động lớn tại phiên T+1 "
            "trên tập kiểm tra."
        ),
        (
            "08",
            "Công bố snapshot",
            "Kiểm tra kết quả đầu ra và công bố bộ dữ liệu "
            "đồng nhất để dashboard sử dụng."
        ),
    ]

    for number, title, description in pipeline:
        with st.container(border=True):
            col_number, col_content = st.columns([0.65, 5])

            with col_number:
                st.markdown(f"### {number}")

            with col_content:
                st.markdown(f"**{title}**")
                st.caption(description)

    # =====================================================
    # 4. MODIFIED Z-SCORE
    # =====================================================

    st.markdown("---")

    render_section_title(
        "4. PHƯƠNG PHÁP PHÁT HIỆN BẤT THƯỜNG",
        "Modified Z-score dựa trên median và Median Absolute Deviation"
    )

    st.markdown(
        """
        Modified Z-score đo lường mức độ khác biệt của quan sát
        hiện tại so với các quan sát lịch sử của cùng một cổ phiếu.

        Phương pháp sử dụng trung vị (median) và độ lệch tuyệt đối
        trung vị (MAD), giúp giảm ảnh hưởng của các giá trị cực đoan
        trong dữ liệu lịch sử.
        """
    )

    st.latex(
        r"MZ_i = 0.6745 \times "
        r"\frac{x_i - \operatorname{Median}(X)}{MAD(X)}"
    )

    st.markdown("**Trong đó:**")

    st.markdown(
        """
        - \(x_i\): Giá trị chỉ tiêu tại phiên đang đánh giá.
        - \(Median(X)\): Trung vị của các quan sát lịch sử.
        - \(MAD(X)\): Trung vị của độ lệch tuyệt đối so với trung vị.
        """
    )

    st.latex(
        r"MAD(X) = \operatorname{Median}"
        r"\left(|x_j-\operatorname{Median}(X)|\right)"
    )

    st.markdown("**Cấu hình phát hiện bất thường**")

    config1, config2, config3 = st.columns(3)

    config1.metric(
        "CỬA SỔ LỊCH SỬ",
        f"{window} phiên"
    )

    config2.metric(
        "QUAN SÁT TỐI THIỂU",
        f"{min_obs} phiên"
    )

    config3.metric(
        "NGƯỠNG MODIFIED Z-SCORE",
        format(threshold, ".1f")
    )

    st.markdown(
        """
        **Nguyên tắc tính toán**

        - Chỉ sử dụng dữ liệu của các phiên trước phiên đang đánh giá.
        - Không đưa quan sát hiện tại vào cửa sổ tham chiếu.
        - Chỉ tính điểm khi có đủ số quan sát hợp lệ tối thiểu.
        - Dữ liệu thiếu không được tự động thay thế bằng giá trị 0.
        """
    )

    st.latex(r"|MZ_i| > 3.5")

    st.caption(
        "Khi giá trị tuyệt đối của Modified Z-score vượt ngưỡng 3,5, "
        "quan sát được xem là có dấu hiệu lệch bất thường theo quy tắc."
    )

    st.warning(
        "Nếu MAD bằng 0 hoặc không đủ quan sát hợp lệ, "
        "điểm MZ có thể không được tính. Trường hợp này không "
        "được diễn giải thành MZ = 0 hoặc không có bất thường."
    )

    # =====================================================
    # 5. TWO ANOMALY GROUPS
    # =====================================================

    st.markdown("---")

    render_section_title(
        "5. HAI NHÓM CHỈ TIÊU BẤT THƯỜNG",
        "Đánh giá riêng hành vi giá và hoạt động giao dịch"
    )

    price_col, activity_col = st.columns(2)

    with price_col:
        st.markdown(
            """
            **NHÓM 1 – BẤT THƯỜNG GIÁ**

            **Biến đầu vào**

            - Lợi suất điều chỉnh (adjusted return).

            **Mục tiêu**

            Phát hiện phiên có biến động lợi suất khác biệt
            đáng kể so với lịch sử của cổ phiếu.

            **Các trường kết quả**

            - `adjusted_return`
            - `mz_price`
            - `price_anomaly`
            - `price_scorable`
            """
        )

    with activity_col:
        st.markdown(
            """
            **NHÓM 2 – BẤT THƯỜNG HOẠT ĐỘNG GIAO DỊCH**

            **Biến đầu vào**

            - Log khối lượng giao dịch.
            - Log giá trị giao dịch.

            **Mục tiêu**

            Phát hiện sự thay đổi bất thường của hoạt động giao dịch
            so với mức tham chiếu lịch sử.

            **Các trường kết quả**

            - `mz_volume`
            - `mz_value`
            - `volume_anomaly`
            - `value_anomaly`
            - `trading_activity_anomaly`
            """
        )

    st.info(
        "Nhóm hoạt động giao dịch được ghi nhận khi khối lượng "
        "hoặc giá trị giao dịch có dấu hiệu bất thường theo quy tắc "
        "của mô hình. Hai chỉ tiêu này không được xem là hai nhóm "
        "cảnh báo độc lập."
    )

    # =====================================================
    # 6. ALERT LEVELS
    # =====================================================

    st.markdown("---")

    render_section_title(
        "6. QUY TẮC PHÂN CẤP CẢNH BÁO",
        "Ý nghĩa của bốn trạng thái trên dashboard"
    )

    alert_data = [
        {
            "Mã trạng thái": "CANH_BAO",
            "Tên hiển thị": "Cảnh báo",
            "Điều kiện": (
                "Cả nhóm giá và nhóm hoạt động giao dịch "
                "đều có tín hiệu bất thường."
            ),
            "Diễn giải": "Ưu tiên xem xét và nghiên cứu thêm."
        },
        {
            "Mã trạng thái": "THEO_DOI",
            "Tên hiển thị": "Theo dõi",
            "Điều kiện": "Có tín hiệu bất thường ở một trong hai nhóm.",
            "Diễn giải": "Theo dõi thêm diễn biến giao dịch."
        },
        {
            "Mã trạng thái": "THIEU_DU_LIEU",
            "Tên hiển thị": "Thiếu dữ liệu",
            "Điều kiện": "Không đủ dữ liệu hợp lệ để đánh giá đầy đủ.",
            "Diễn giải": "Không thể kết luận cổ phiếu bình thường."
        },
        {
            "Mã trạng thái": "KHONG_CO_CANH_BAO",
            "Tên hiển thị": "Không cảnh báo",
            "Điều kiện": "Không ghi nhận tín hiệu vượt điều kiện cảnh báo.",
            "Diễn giải": (
                "Không đồng nghĩa với việc cổ phiếu không có rủi ro."
            )
        },
    ]

    st.dataframe(
        alert_data,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Cảnh báo là tín hiệu sàng lọc thống kê, không phải kết luận "
        "về nguyên nhân biến động giá, khối lượng hoặc giá trị giao dịch."
    )

    # =====================================================
    # 7. BACKTEST METHODOLOGY
    # =====================================================

    st.markdown("---")

    render_section_title(
        "7. PHƯƠNG PHÁP KIỂM CHỨNG",
        "Đánh giá tín hiệu trên tập kiểm tra theo trình tự thời gian"
    )

    st.markdown(
        """
        Dữ liệu được chia theo thời gian để hạn chế việc sử dụng
        thông tin tương lai trong quá trình kiểm chứng.

        - **Tập train:** Sử dụng để xác định ngưỡng biến động lớn T+1.
        - **Tập test:** Sử dụng để đánh giá kết quả trên giai đoạn
          chưa được dùng để xác định ngưỡng.

        Ngưỡng biến động lớn được xác định theo phân vị 95%
        của biến động T+1 trên tập train, riêng cho từng sàn.
        """
    )

    # -----------------------------------------------------
    # THRESHOLDS
    # -----------------------------------------------------

    if not thresholds.empty:
        threshold_display = thresholds.copy()

        columns = [
            "board",
            "large_move_threshold",
            "quantile",
            "threshold_source",
            "train_end",
            "test_start",
        ]

        columns = [
            col for col in columns
            if col in threshold_display.columns
        ]

        threshold_display = threshold_display[columns]

        if "large_move_threshold" in threshold_display.columns:
            threshold_display["large_move_threshold"] = numeric(
                threshold_display["large_move_threshold"]
            ).map(
                lambda x: format_pct(x)
            )

        if "quantile" in threshold_display.columns:
            threshold_display["quantile"] = numeric(
                threshold_display["quantile"]
            ).map(
                lambda x: format_pct(x * 100)
            )

        st.markdown("**Ngưỡng biến động lớn T+1 theo sàn**")

        st.dataframe(
            threshold_display,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Chưa có bảng ngưỡng kiểm chứng.")

    # -----------------------------------------------------
    # P1 / P0 CONTROL GROUP
    # -----------------------------------------------------

    st.markdown("**So sánh nhóm cảnh báo và nhóm không cảnh báo**")

    if not control.empty and "analysis" in control.columns:
        comparison = control.copy()

        comparison = comparison[
            comparison["analysis"].astype(str).str.upper() == "P1_P0"
        ].copy()

        if not comparison.empty:
            for col in [
                "confirmed_rate_pct",
                "observations",
                "confirmed_t1",
            ]:
                if col in comparison.columns:
                    comparison[col] = numeric(comparison[col])

            comparison["group_label"] = comparison["group"].map({
                "ALERT": "Nhóm cảnh báo",
                "NO_ALERT": "Nhóm không cảnh báo",
                "INSUFFICIENT_DATA": "Nhóm thiếu dữ liệu",
            }).fillna(comparison["group"])

            display_cols = [
                "board",
                "group_label",
                "observations",
                "confirmed_t1",
                "confirmed_rate_pct",
                "wilson_ci95_low_pct",
                "wilson_ci95_high_pct",
            ]

            display_cols = [
                col for col in display_cols
                if col in comparison.columns
            ]

            st.dataframe(
                comparison[display_cols].rename(
                    columns={
                        "board": "Sàn",
                        "group_label": "Nhóm",
                        "observations": "Số quan sát",
                        "confirmed_t1": "Xác nhận T+1",
                        "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
                        "wilson_ci95_low_pct": "Wilson thấp (%)",
                        "wilson_ci95_high_pct": "Wilson cao (%)",
                    }
                ),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "P1 là tỷ lệ xác nhận T+1 của nhóm cảnh báo; "
                "P0 là tỷ lệ xác nhận T+1 của nhóm không cảnh báo. "
                "Nhóm thiếu dữ liệu được trình bày riêng."
            )

    # -----------------------------------------------------
    # BOOTSTRAP CONFIDENCE INTERVAL
    # -----------------------------------------------------

    st.markdown("**Khoảng tin cậy Bootstrap**")

    if not bootstrap.empty and "metric" in bootstrap.columns:
        boot_display = bootstrap.copy()

        metric_labels = {
            "P1": "P1 – Tỷ lệ xác nhận nhóm cảnh báo",
            "P0": "P0 – Tỷ lệ xác nhận nhóm không cảnh báo",
            "RISK_RATIO": "Risk Ratio",
            "RISK_DIFFERENCE": "Risk Difference",
        }

        boot_display["metric_label"] = (
            boot_display["metric"]
            .map(metric_labels)
            .fillna(boot_display["metric"])
        )

        for col in [
            "estimate",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
        ]:
            if col in boot_display.columns:
                boot_display[col] = numeric(boot_display[col])

        display_cols = [
            "board",
            "metric_label",
            "estimate",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "bootstrap_repeats_used",
            "bootstrap_unit",
        ]

        display_cols = [
            col for col in display_cols
            if col in boot_display.columns
        ]

        st.dataframe(
            boot_display[display_cols].rename(
                columns={
                    "board": "Sàn",
                    "metric_label": "Chỉ tiêu",
                    "estimate": "Ước lượng",
                    "bootstrap_ci95_low": "Cận dưới 95%",
                    "bootstrap_ci95_high": "Cận trên 95%",
                    "bootstrap_repeats_used": "Số lần lặp",
                    "bootstrap_unit": "Đơn vị lấy mẫu",
                }
            ),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Khoảng tin cậy được ước lượng bằng Bootstrap "
            "với đơn vị lấy mẫu theo ngày giao dịch. "
            "Các chỉ tiêu P1, P0 được biểu diễn dưới dạng tỷ lệ; "
            "Risk Ratio và Risk Difference giữ nguyên thang đo."
        )

    # -----------------------------------------------------
    # SIGNAL PERFORMANCE
    # -----------------------------------------------------

    st.markdown("**Kết quả theo loại tín hiệu**")

    if not signal_performance.empty and "signal_type" in signal_performance.columns:
        signal_display = signal_performance.copy()

        signal_display["signal_label"] = (
            signal_display["signal_type"]
            .map({
                "PRICE_ONLY": "Chỉ bất thường giá",
                "ACTIVITY_ONLY": "Chỉ bất thường hoạt động",
                "BOTH": "Đồng thời cả hai nhóm",
            })
            .fillna(signal_display["signal_type"])
        )

        display_cols = [
            "board",
            "alert_level",
            "signal_label",
            "evaluated_episodes",
            "confirmed_t1",
            "confirmed_rate_pct",
            "wilson_ci95_low_pct",
            "wilson_ci95_high_pct",
        ]

        display_cols = [
            col for col in display_cols
            if col in signal_display.columns
        ]

        st.dataframe(
            signal_display[display_cols].rename(
                columns={
                    "board": "Sàn",
                    "alert_level": "Cấp cảnh báo",
                    "signal_label": "Loại tín hiệu",
                    "evaluated_episodes": "Số đợt đánh giá",
                    "confirmed_t1": "Xác nhận T+1",
                    "confirmed_rate_pct": "Tỷ lệ xác nhận (%)",
                    "wilson_ci95_low_pct": "Wilson thấp (%)",
                    "wilson_ci95_high_pct": "Wilson cao (%)",
                }
            ),
            use_container_width=True,
            hide_index=True
        )

    # -----------------------------------------------------
    # MISSING T+1
    # -----------------------------------------------------

    st.markdown("**Các nguyên nhân thiếu dữ liệu T+1**")

    if not missing_t1.empty:
        missing_display = missing_t1.rename(
            columns={
                "board": "Sàn",
                "missing_reason": "Nguyên nhân",
                "missing_episodes": "Số đợt",
            }
        )

        reason_labels = {
            "NEXT_RETURN_MISSING": "Thiếu lợi suất phiên kế tiếp",
            "NO_NEXT_MARKET_SESSION": "Không có phiên giao dịch kế tiếp",
            "NO_STOCK_RECORD_NEXT_SESSION": (
                "Không có bản ghi cổ phiếu tại T+1"
            ),
        }

        if "Nguyên nhân" in missing_display.columns:
            missing_display["Nguyên nhân"] = (
                missing_display["Nguyên nhân"]
                .map(reason_labels)
                .fillna(missing_display["Nguyên nhân"])
            )

        st.dataframe(
            missing_display,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Tỷ lệ xác nhận T+1 không phải độ chính xác tổng thể "
        "của mô hình. Đây là tỷ lệ quan sát được xác nhận trong "
        "nhóm có dữ liệu T+1 hợp lệ. P1/P0 và các khoảng tin cậy "
        "cần được diễn giải cùng nhau."
    )

    # =====================================================
    # 8. DATA QUALITY
    # =====================================================

    st.markdown("---")

    render_section_title(
        "8. CHẤT LƯỢNG DỮ LIỆU",
        "Các vấn đề dữ liệu có thể ảnh hưởng đến kết quả phân tích"
    )

    if not quality.empty:
        render_data_quality_table(quality)

        required_cols = {"metric", "board", "flagged_pct"}

        if required_cols.issubset(quality.columns):
            upcom_suspect = quality[
                (
                    quality["metric"].astype(str)
                    == "PRICE_ADJUSTMENT_SUSPECT"
                )
                &
                (
                    quality["board"].astype(str).str.upper()
                    == "UPCOM"
                )
            ]

            if not upcom_suspect.empty:
                pct = pd.to_numeric(
                    upcom_suspect.iloc[0]["flagged_pct"],
                    errors="coerce"
                )

                st.warning(
                    "Dữ liệu UPCOM có tỷ lệ quan sát bị gắn cờ "
                    f"PRICE_ADJUSTMENT_SUSPECT là {format_pct(pct)}. "
                    "Vì vậy, cần thận trọng khi diễn giải kết quả "
                    "bất thường giá trên sàn này."
                )

    else:
        st.info(
            "Chưa có báo cáo chất lượng dữ liệu kiểm chứng."
        )

    # =====================================================
    # 9. LIMITATIONS
    # =====================================================

    st.markdown("---")

    render_section_title(
        "9. GIỚI HẠN CỦA HỆ THỐNG",
        "Những điểm cần lưu ý khi sử dụng và diễn giải cảnh báo"
    )

    limitations = [
        (
            "Giới hạn dữ liệu",
            "Kết quả phụ thuộc vào độ đầy đủ, độ chính xác "
            "và thời điểm cập nhật của dữ liệu lịch sử đầu vào."
        ),
        (
            "Giới hạn phương pháp",
            "Modified Z-score phát hiện độ lệch thống kê, "
            "không xác định nguyên nhân kinh tế hoặc thông tin "
            "đứng sau biến động."
        ),
        (
            "Giới hạn thanh khoản",
            "Cổ phiếu có thanh khoản thấp hoặc giao dịch không liên tục "
            "có thể tạo ra các biến động thống kê khác biệt."
        ),
        (
            "Giới hạn ngưỡng",
            "Ngưỡng cố định có thể chưa phản ánh đầy đủ "
            "sự thay đổi của điều kiện thị trường."
        ),
        (
            "Giới hạn kiểm chứng",
            "Thiếu dữ liệu T+1 làm giảm số quan sát có thể đánh giá. "
            "Tỷ lệ xác nhận chỉ phản ánh nhóm có dữ liệu đánh giá được."
        ),
        (
            "Giới hạn nguyên nhân",
            "Tín hiệu thống kê không chứng minh quan hệ nhân quả, "
            "không xác định chắc chắn bên mua/bán và không giải thích "
            "được nguyên nhân của biến động."
        ),
        (
            "Không phải khuyến nghị đầu tư",
            "Hệ thống không dự báo giá, không xác định điểm mua/bán "
            "và không thay thế phân tích đầu tư độc lập."
        ),
    ]

    for title, description in limitations:
        with st.expander(title):
            st.write(description)

    
    # =====================================================
    # 10. REFERENCES
    # =====================================================

    st.markdown("---")

    st.subheader("10. TÀI LIỆU THAM KHẢO")

    st.caption(
        "Các tài liệu học thuật được sử dụng để xây dựng cơ sở lý thuyết "
        "và phương pháp phân tích của SMART STOCK ALERT."
    )

    references = [
        {
            "authors": "Iglewicz, B., & Hoaglin, D. C. (1993).",
            "title": "How to Detect and Handle Outliers.",
            "publication": "ASQC Quality Press.",
            "url": (
                "https://books.google.com/books?id=E4QK0QEACAAJ"
            ),
            "application": (
                "Cơ sở tham khảo về phương pháp phát hiện giá trị ngoại lệ "
                "và sử dụng Modified Z-score."
            ),
        },
        {
            "authors": (
                "Leys, C., Ley, C., Klein, O., Bernard, P., "
                "& Licata, L. (2013)."
            ),
            "title": (
                "Detecting outliers: Do not use standard deviation around "
                "the mean, use absolute deviation around the median."
            ),
            "publication": (
                "Journal of Experimental Social Psychology, 49(4), 764–766."
            ),
            "url": (
                "https://doi.org/10.1016/j.jesp.2013.03.013"
            ),
            "application": (
                "Cơ sở lựa chọn Median và Median Absolute Deviation (MAD) "
                "để hạn chế ảnh hưởng của các quan sát cực đoan."
            ),
        },
        {
            "authors": "Karpoff, J. M. (1987).",
            "title": (
                "The relation between price changes and trading volume: "
                "A survey."
            ),
            "publication": (
                "Journal of Financial and Quantitative Analysis, "
                "22(1), 109–126."
            ),
            "url": "https://doi.org/10.2307/2330874",
            "application": (
                "Cơ sở tham khảo về mối quan hệ giữa biến động giá cổ phiếu "
                "và khối lượng giao dịch."
            ),
        },
        {
            "authors": "Amihud, Y. (2002).",
            "title": (
                "Illiquidity and stock returns: Cross-section and "
                "time-series effects."
            ),
            "publication": (
                "Journal of Financial Markets, 5(1), 31–56."
            ),
            "url": (
                "https://doi.org/10.1016/S1386-4181(01)00024-6"
            ),
            "application": (
                "Cơ sở tham khảo về thanh khoản và mối liên hệ giữa "
                "hoạt động giao dịch với lợi suất cổ phiếu."
            ),
        },
        {
            "authors": "Efron, B., & Tibshirani, R. J. (1993).",
            "title": "An Introduction to the Bootstrap.",
            "publication": "Chapman & Hall.",
            "url": (
                "https://books.google.com/books?id=gLlpIUxRntoC"
            ),
            "application": (
                "Cơ sở phương pháp luận cho Bootstrap và đánh giá "
                "độ bất định của các chỉ tiêu kiểm chứng mô hình."
            ),
        },
        {
            "authors": "Wilson, E. B. (1927).",
            "title": (
                "Probable inference, the law of succession, "
                "and statistical inference."
            ),
            "publication": (
                "Journal of the American Statistical Association, "
                "22(158), 209–212."
            ),
            "url": (
                "https://doi.org/10.1080/01621459.1927.10502953"
            ),
            "application": (
                "Nguồn tham khảo cho phương pháp tính khoảng tin cậy Wilson "
                "đối với tỷ lệ xác nhận tín hiệu."
            ),
        },
    ]

    for index, ref in enumerate(references, start=1):
        with st.container(border=True):
            st.markdown(
                f"**[{index}] {ref['authors']}**"
            )

            st.markdown(f"*{ref['title']}*")

            st.write(ref["publication"])

            st.caption(
                f"Ứng dụng trong đề tài: {ref['application']}"
            )

            st.markdown(
                f"[Xem tài liệu gốc]({ref['url']})"
            )

    st.caption(
        "Lưu ý: Tài liệu tham khảo cung cấp cơ sở học thuật cho phương pháp "
        "nghiên cứu; không có nghĩa mọi nội dung trong tài liệu đều được "
        "áp dụng trực tiếp vào hệ thống."
    )
