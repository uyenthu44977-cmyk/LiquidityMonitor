
import streamlit as st
from textwrap import dedent

from services.data_loader import get_dashboard_status
from services.data_pipeline import (
    get_pipeline_status,
    start_pipeline,
    is_pipeline_running,
    get_pipeline_log,
)


def render_header():

    status = get_dashboard_status()
    pipeline = get_pipeline_status()

    latest_date = status.get("latest_trading_date")

    if latest_date is not None:
        latest_date_text = latest_date.strftime("%d/%m/%Y")
    else:
        latest_date_text = "Chưa có dữ liệu"

    anomaly_file = status.get("anomaly_file", {})
    updated_at = anomaly_file.get("updated_at")

    if updated_at is not None:
        updated_text = updated_at.strftime("%d/%m/%Y %H:%M")
    else:
        updated_text = "Không xác định"

    # ========================================================
    # 1. BRAND HEADER
    # ========================================================

    brand_html = dedent("""
    <div class="brand-container">
        <div>
            <div class="brand-eyebrow">FINTECH ANALYTICS</div>
            <div class="brand-title">SMART STOCK ALERT</div>
            <div class="brand-description">
                Hệ thống giám sát và phát hiện bất thường
                trong hoạt động giao dịch cổ phiếu
            </div>
        </div>
        <div class="brand-status">
            <span class="status-dot"></span>
            <span>Đang giám sát dữ liệu lịch sử</span>
        </div>
    </div>
    """)

    st.markdown(brand_html, unsafe_allow_html=True)

    # ========================================================
    # 2. HEADER METRICS
    # ========================================================

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="content-card">
                <div class="kpi-label">PHIÊN GIAO DỊCH MỚI NHẤT</div>
                <div style="color:#17324D;font-size:1.05rem;font-weight:750;">
                    {latest_date_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="content-card">
                <div class="kpi-label">CẬP NHẬT FILE KẾT QUẢ</div>
                <div style="color:#17324D;font-size:1.05rem;font-weight:750;">
                    {updated_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="content-card">
                <div class="kpi-label">CẤU HÌNH PHÁT HIỆN</div>
                <div style="color:#17324D;font-size:1.05rem;font-weight:750;">
                    {status.get("window", 60)} phiên ·
                    Min {status.get("min_observations", 40)} ·
                    MZ {status.get("threshold", 3.5)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ========================================================
    # 3. KIỂM TRA DỮ LIỆU
    # ========================================================

    if latest_date is None:
        st.warning("Chưa xác định được phiên giao dịch mới nhất.")

    if not anomaly_file.get("exists", False):
        st.error("Không tìm thấy daily_anomaly_results.csv.")

    st.markdown(
        "<div style='height:12px'></div>",
        unsafe_allow_html=True,
    )

    # ========================================================
    # 4. ĐIỀU KHIỂN CẬP NHẬT DỮ LIỆU
    # ========================================================

    pipeline_state = pipeline.get("status", "not_run")
    pipeline_message = pipeline.get("message", "")
    current_step = pipeline.get("current_step")
    progress = pipeline.get("progress", 0)

    running = (
        pipeline_state in ("queued", "running")
        or is_pipeline_running()
    )

    st.markdown("### QUẢN LÝ CẬP NHẬT DỮ LIỆU")

    control_col, refresh_col = st.columns([2, 1])

    with control_col:

        if st.button(
            "CẬP NHẬT DỮ LIỆU",
            key="start_data_pipeline",
            type="primary",
            use_container_width=True,
            disabled=running,
        ):

            result = start_pipeline(
                force_rebuild=False
            )

            st.session_state["pipeline_start_result"] = result

            st.rerun()

    with refresh_col:

        if st.button(
            "LÀM MỚI TRẠNG THÁI",
            key="refresh_pipeline_status",
            use_container_width=True,
        ):
            st.rerun()

    # ========================================================
    # 5. PHẢN HỒI SAU KHI NHẤN NÚT
    # ========================================================

    start_result = st.session_state.get(
        "pipeline_start_result"
    )

    if start_result:

        start_status = start_result.get("status")
        start_message = start_result.get("message", "")

        if start_status == "queued":
            st.success(start_message)

        elif start_status == "running":
            st.info(start_message)

        elif start_status == "failed":
            st.error(start_message)

    # ========================================================
    # 6. TRẠNG THÁI PIPELINE
    # ========================================================

    if running:

        st.info(
            "Pipeline đang chạy trong tiến trình nền. "
            "Dashboard tiếp tục sử dụng snapshot đã công bố "
            "cho đến khi snapshot mới hoàn tất."
        )

    elif pipeline_state == "completed":

        st.success(
            "Pipeline đã hoàn tất và công bố snapshot mới."
        )

    elif pipeline_state == "no_data_change":

        st.success(
            "Đã kiểm tra dữ liệu. Không có dữ liệu nguồn mới "
            "cần xử lý; snapshot hiện tại tiếp tục được sử dụng."
        )

    elif pipeline_state == "failed":

        st.error(
            "Pipeline cập nhật thất bại. "
            "Snapshot cũ được giữ nguyên."
        )

    elif pipeline_state == "interrupted":

        st.warning(
            "Pipeline lần trước bị gián đoạn. "
            "Snapshot đã công bố vẫn được giữ nguyên."
        )

    elif pipeline_state == "not_run":

        st.caption(
            "Chưa có thông tin về lần chạy pipeline."
        )

    elif pipeline_state == "disabled":

        st.caption(
            "Pipeline tự động đang tắt. "
            "Bạn có thể chủ động cập nhật bằng nút phía trên."
        )

    # ========================================================
    # 7. TIẾN ĐỘ VÀ CÔNG ĐOẠN
    # ========================================================

    if running or pipeline_state in (
        "completed",
        "no_data_change",
    ):

        progress_value = max(
            0,
            min(int(progress or 0), 100),
        )

        st.progress(
            progress_value,
            text=f"Tiến độ pipeline: {progress_value}%",
        )

    if current_step:
        st.caption(
            f"Công đoạn hiện tại: {current_step}"
        )

    if pipeline_message:
        st.caption(
            f"Thông tin: {pipeline_message}"
        )

    pending_rebuild = pipeline.get(
        "pending_rebuild",
        False,
    )

    if pending_rebuild:
        st.warning(
            "Dữ liệu nguồn đã thay đổi nhưng chưa hoàn tất "
            "phân tích. Cần chạy lại pipeline."
        )

    # ========================================================
    # 8. SNAPSHOT ĐANG SỬ DỤNG
    # ========================================================

    dataset_source = status.get(
        "dataset_source",
        "legacy",
    )

    snapshot_name = status.get("snapshot")
    published_at = status.get("published_at")

    if dataset_source == "published":

        st.caption(
            f"Snapshot đang sử dụng: {snapshot_name}"
        )

        if published_at:
            st.caption(
                f"Thời điểm công bố: {published_at}"
            )

    else:

        st.caption(
            "Nguồn dữ liệu: CSV hiện tại "
            "(chưa sử dụng snapshot)."
        )

    # ========================================================
    # 9. NHẬT KÝ PIPELINE
    # ========================================================

    with st.expander(
        "XEM NHẬT KÝ CẬP NHẬT DỮ LIỆU"
    ):

        logs = get_pipeline_log(
            max_lines=40
        )

        if logs:

            st.code(
                "".join(logs),
                language="text",
            )

        else:

            st.caption(
                "Chưa có nhật ký pipeline để hiển thị."
            )

    st.markdown(
        "<div style='height:12px'></div>",
        unsafe_allow_html=True,
    )
