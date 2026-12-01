
import streamlit as st
import pandas as pd


# ============================================================
# SMART STOCK ALERT - GLOBAL FILTERS
# Bo loc dung chung cho cac trang dashboard.
# ============================================================

ALERT_LEVELS = [
    "CANH_BAO",
    "THEO_DOI",
    "THIEU_DU_LIEU",
    "KHONG_CO_CANH_BAO",
]

ALERT_LABELS = {
    "CANH_BAO": "Cảnh báo",
    "THEO_DOI": "Theo dõi",
    "THIEU_DU_LIEU": "Thiếu dữ liệu",
    "KHONG_CO_CANH_BAO": "Không có cảnh báo",
}

LABEL_TO_LEVEL = {
    label: level
    for level, label in ALERT_LABELS.items()
}

ALL_BOARDS = "Tất cả sàn"
ALL_LEVELS = "Tất cả cấp độ"

BOARD_KEY = "global_boards"
DATE_KEY = "global_date"
LEVEL_KEY = "global_levels"
SYMBOL_KEY = "global_symbol_search"


# ============================================================
# 1. LAY BO LOC DANG DUOC CHON
# ============================================================

def get_selected_filters():
    """
    Tra ve bo loc toan cuc dang chon trong session_state.

    Cac trang co the dung chung ham nay de ap dung
    cung mot bo loc.
    """

    level_label = st.session_state.get(
        LEVEL_KEY,
        ALL_LEVELS,
    )

    keyword = st.session_state.get(
        SYMBOL_KEY,
        "",
    )

    return {
        "board": st.session_state.get(
            BOARD_KEY,
            ALL_BOARDS,
        ),

        "date": st.session_state.get(
            DATE_KEY,
            None,
        ),

        "level": LABEL_TO_LEVEL.get(
            level_label,
        ),

        "keyword": str(
            keyword or ""
        ).strip().upper(),
    }


# ============================================================
# 2. AP DUNG BO LOC
# ============================================================

def apply_scope(
    df,
    use_date=True,
    use_level=True,
    filters=None,
):
    """
    Ap dung bo loc toan cuc len DataFrame.

    Parameters
    ----------
    df:
        DataFrame dau vao.

    use_date:
        True  -> loc theo ngay dang chon.
        False -> bo qua bo loc ngay.

    use_level:
        True  -> loc theo cap do canh bao dang chon.
        False -> bo qua bo loc cap do.

    filters:
        Bo loc tu get_selected_filters().
        Neu khong truyen, tu lay session_state.

    Returns
    -------
    DataFrame da loc.

    Luu y:
    - Khong sua DataFrame dau vao.
    - Khong xem du lieu thieu la khong co canh bao.
    - Khong tu tao gia tri thay the cho cot bi thieu.
    """

    if df is None:
        return pd.DataFrame()

    if df.empty:
        return df

    selected = (
        get_selected_filters()
        if filters is None
        else filters
    )

    mask = pd.Series(
        True,
        index=df.index,
        dtype=bool,
    )

    # --------------------------------------------------------
    # Loc san giao dich
    # --------------------------------------------------------

    board = selected.get(
        "board",
        ALL_BOARDS,
    )

    if board not in (None, ALL_BOARDS):

        if "board" not in df.columns:
            raise ValueError(
                "Khong the loc theo san: "
                "DataFrame khong co cot 'board'."
            )

        mask &= (
            df["board"]
            .astype(str)
            .str.strip()
            .str.upper()
            ==
            str(board).strip().upper()
        )

    # --------------------------------------------------------
    # Loc ngay giao dich
    # --------------------------------------------------------

    selected_date = selected.get("date")

    if use_date and selected_date is not None:

        if "tradingDate" not in df.columns:
            raise ValueError(
                "Khong the loc theo ngay: "
                "DataFrame khong co cot 'tradingDate'."
            )

        date_series = pd.to_datetime(
            df["tradingDate"],
            errors="coerce",
        ).dt.normalize()

        target_date = pd.Timestamp(
            selected_date
        ).normalize()

        mask &= date_series.eq(target_date)

    # --------------------------------------------------------
    # Loc cap do canh bao
    # --------------------------------------------------------

    level = selected.get("level")

    if use_level and level is not None:

        if "alert_level" not in df.columns:
            raise ValueError(
                "Khong the loc theo cap do: "
                "DataFrame khong co cot 'alert_level'."
            )

        mask &= (
            df["alert_level"]
            .astype(str)
            .str.strip()
            .str.upper()
            == str(level).strip().upper()
        )

    # --------------------------------------------------------
    # Tim kiem ma co phieu
    # --------------------------------------------------------

    keyword = str(
        selected.get("keyword", "") or ""
    ).strip().upper()

    if keyword:

        if "symbol" not in df.columns:
            raise ValueError(
                "Khong the tim ma co phieu: "
                "DataFrame khong co cot 'symbol'."
            )

        mask &= (
            df["symbol"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.contains(
                keyword,
                regex=False,
                na=False,
            )
        )

    return df.loc[mask]


# ============================================================
# 3. CHUAN BI CAC LUA CHON BO LOC
# ============================================================

def _prepare_filter_options(df):
    """
    Tao danh sach ngay, san va cap do canh bao
    tu du lieu hien co.
    """

    required_columns = [
        "tradingDate",
        "board",
        "symbol",
        "alert_level",
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Du lieu khong du cot de tao bo loc: "
            + ", ".join(missing)
        )

    dates = pd.to_datetime(
        df["tradingDate"],
        errors="coerce",
    ).dropna()

    date_index = pd.DatetimeIndex(
        dates.dt.normalize().unique()
    ).sort_values(
        ascending=False
    )

    available_dates = [
        timestamp.date()
        for timestamp in date_index
    ]

    available_boards = sorted(
        df["board"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda x: x != ""]
        .str.upper()
        .unique()
        .tolist()
    )

    present_levels = set(
        df["alert_level"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
    )

    available_levels = [
        level
        for level in ALERT_LEVELS
        if level in present_levels
    ]

    return (
        available_dates,
        available_boards,
        available_levels,
    )


# ============================================================
# 4. DONG BO SESSION STATE VOI DU LIEU HIEN CO
# ============================================================

def _sync_filter_state(
    available_dates,
    available_boards,
    available_levels,
):
    """
    Dam bao cac gia tri dang luu trong session_state
    van nam trong danh sach lua chon hien tai.

    Neu ngay giao dich cu khong con trong du lieu,
    chuyen ve ngay moi nhat.
    """

    # --------------------------------------------------------
    # San giao dich
    # --------------------------------------------------------

    valid_board_options = [
        ALL_BOARDS
    ] + available_boards

    current_board = st.session_state.get(
        BOARD_KEY
    )

    if current_board not in valid_board_options:
        st.session_state[BOARD_KEY] = ALL_BOARDS

    # --------------------------------------------------------
    # Ngay giao dich
    # --------------------------------------------------------

    current_date = st.session_state.get(
        DATE_KEY
    )

    if current_date not in available_dates:

        st.session_state[DATE_KEY] = (
            available_dates[0]
            if available_dates
            else None
        )

    # --------------------------------------------------------
    # Cap do canh bao
    # --------------------------------------------------------

    valid_level_options = (
        [ALL_LEVELS]
        + [
            ALERT_LABELS[level]
            for level in available_levels
        ]
    )

    current_level = st.session_state.get(
        LEVEL_KEY
    )

    if current_level not in valid_level_options:
        st.session_state[LEVEL_KEY] = ALL_LEVELS

    # --------------------------------------------------------
    # Tu khoa tim kiem
    # --------------------------------------------------------

    if SYMBOL_KEY not in st.session_state:
        st.session_state[SYMBOL_KEY] = ""


# ============================================================
# 5. HIEN THI BO LOC TOAN CUC
# ============================================================

def render_global_filters(df, show_symbol_search=True):
    """
    Hien thi bo loc toan cuc:

    - San giao dich.
    - Ngay giao dich.
    - Cap do canh bao.
    - Tim ma co phieu, neu duoc bat.

    Tra ve DataFrame da ap dung day du bo loc.
    """

    if df is None or df.empty:

        st.warning(
            "Không có dữ liệu để tạo bộ lọc."
        )

        return pd.DataFrame()

    if not show_symbol_search:
        st.session_state[SYMBOL_KEY] = ""

    try:

        (
            available_dates,
            available_boards,
            available_levels,
        ) = _prepare_filter_options(df)

    except ValueError as error:

        st.error(str(error))

        return df

    # Dong bo state truoc khi tao widget.
    _sync_filter_state(
        available_dates,
        available_boards,
        available_levels,
    )

    # --------------------------------------------------------
    # Tieu de
    # --------------------------------------------------------

    st.markdown(
        '<div class="filter-title">BỘ LỌC DỮ LIỆU</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # Cac cot bo loc
    # --------------------------------------------------------

    columns = st.columns(
        [1.0, 1.2, 1.5, 1.2]
        if show_symbol_search
        else [1.0, 1.2, 1.5]
    )

    with columns[0]:

        st.selectbox(
            "Sàn giao dịch",
            options=[
                ALL_BOARDS
            ] + available_boards,
            key=BOARD_KEY,
        )

    with columns[1]:

        if available_dates:

            st.selectbox(
                "Ngày giao dịch",
                options=available_dates,
                format_func=lambda value: (
                    value.strftime("%d/%m/%Y")
                ),
                key=DATE_KEY,
            )

        else:

            st.selectbox(
                "Ngày giao dịch",
                options=[],
                placeholder="Không có ngày giao dịch",
                key=DATE_KEY,
                disabled=True,
            )

    with columns[2]:

        st.selectbox(
            "Cấp độ cảnh báo",
            options=[
                ALL_LEVELS
            ] + [
                ALERT_LABELS[level]
                for level in available_levels
            ],
            key=LEVEL_KEY,
        )

    if show_symbol_search:
        with columns[3]:

            st.text_input(
                "Tìm mã cổ phiếu",
                placeholder="Ví dụ: FPT, VCB, HPG...",
                key=SYMBOL_KEY,
            )

    # --------------------------------------------------------
    # Ap dung bo loc
    # --------------------------------------------------------

    filtered = apply_scope(
        df,
        use_date=True,
        use_level=True,
    )

    selected = get_selected_filters()

    keyword = selected["keyword"]

    # --------------------------------------------------------
    # Thong bao ket qua
    # --------------------------------------------------------

    if keyword and filtered.empty:

        st.warning(
            f"Không tìm thấy mã cổ phiếu chứa '{keyword}' "
            "với các điều kiện lọc hiện tại."
        )

    elif keyword:

        st.success(
            f"Tìm thấy {len(filtered):,} bản ghi "
            f"phù hợp với mã '{keyword}'."
        )

    else:

        st.caption(
            f"Số bản ghi phù hợp bộ lọc: "
            f"{len(filtered):,}"
        )

    return filtered.reset_index(drop=True)
