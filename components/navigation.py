import streamlit as st


# Năm trang chính. Trang "Theo dõi trong phiên" không đưa vào
# điều hướng; file views/intraday.py vẫn được giữ nguyên.
PAGES = [
    "Tổng quan",
    "Danh sách cảnh báo",
    "Chi tiết cổ phiếu",
    "Kiểm chứng mô hình",
    "Phương pháp & giới hạn",
]


def render_navigation():

    # Nếu phiên làm việc còn lưu trang cũ (ví dụ trang đã bỏ),
    # quay về trang đầu tiên.
    if st.session_state.get("selected_page") not in PAGES:
        st.session_state["selected_page"] = PAGES[0]

    with st.container(key="top_navigation"):

        columns = st.columns(len(PAGES), gap="small")

        for i, page in enumerate(PAGES):

            is_selected = (
                st.session_state["selected_page"] == page
            )

            with columns[i]:

                if st.button(
                    page.upper(),
                    key=f"nav_button_{i}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_page"] = page
                    st.rerun()

    return st.session_state["selected_page"]
