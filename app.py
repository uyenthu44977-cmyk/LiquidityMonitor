import os
from pathlib import Path

import streamlit as st

# =========================================================
# IMPORT COMPONENTS
# =========================================================

from components.header import render_header
from components.navigation import render_navigation
from components.footer import render_footer

# =========================================================
# IMPORT VIEWS
# (views/intraday.py vẫn còn trong dự án nhưng không nằm
#  trong điều hướng chính của dashboard hiện tại.)
# =========================================================

from views.overview import render_overview
from views.alerts import render_alerts
from views.stock_detail import render_stock_detail
from views.validation import render_validation
from views.methodology import render_methodology

# =========================================================
# IMPORT DATA PIPELINE
# =========================================================

from services.data_pipeline import start_pipeline


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="SMART STOCK ALERT",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# BACKGROUND PIPELINE
#
# Mặc định TẮT để dashboard chỉ đọc snapshot đã công bố và
# không vô tình xử lý lại dữ liệu hoặc xuất bản snapshot mới.
# Muốn bật: đặt biến môi trường SSA_ENABLE_PIPELINE=1
# trước khi chạy streamlit.
# =========================================================

PIPELINE_ENABLED = os.environ.get("SSA_ENABLE_PIPELINE", "0") == "1"

if "pipeline_startup_checked" not in st.session_state:

    if PIPELINE_ENABLED:

        try:
            pipeline_result = start_pipeline(force_rebuild=False)

            st.session_state["pipeline_startup_result"] = pipeline_result

        except Exception as exc:

            st.session_state["pipeline_startup_result"] = {
                "status": "error",
                "message": str(exc),
            }

    else:

        st.session_state["pipeline_startup_result"] = {
            "status": "disabled",
            "message": (
                "Pipeline nền đang tắt; dashboard chỉ đọc snapshot "
                "đã công bố."
            ),
        }

    st.session_state["pipeline_startup_checked"] = True


# =========================================================
# LOAD CSS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
CSS_PATH = PROJECT_ROOT / "assets" / "style.css"

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True,
        )


# =========================================================
# HEADER
# =========================================================

render_header()


# =========================================================
# NAVIGATION
# =========================================================

selected_page = render_navigation()


# =========================================================
# PAGE ROUTING
# =========================================================

if selected_page == "Tổng quan":

    render_overview()

elif selected_page == "Danh sách cảnh báo":

    render_alerts()

elif selected_page == "Chi tiết cổ phiếu":

    render_stock_detail()

elif selected_page == "Kiểm chứng mô hình":

    render_validation()

elif selected_page == "Phương pháp & giới hạn":

    render_methodology()


# =========================================================
# FOOTER
# =========================================================

render_footer()
