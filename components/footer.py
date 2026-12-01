
from textwrap import dedent

import streamlit as st


def render_footer():
    st.markdown(
        dedent(
            """
        <div class="dashboard-footer">
            <strong>SMART STOCK ALERT</strong>
            <p>Hệ thống giám sát và phát hiện bất thường trong hoạt động giao dịch cổ phiếu.</p>
            <p>Công cụ phục vụ mục đích nghiên cứu và phân tích dữ liệu. Không đưa ra khuyến nghị mua bán, không dự báo giá và không thay thế quyết định đầu tư.</p>
            <p>Nguồn dữ liệu: SSI FastConnect API.</p>
        </div>
        """
        ).strip(),
        unsafe_allow_html=True,
    )
