
import html

import streamlit as st


# ============================================================
# SMART STOCK ALERT - METRIC CARDS
# Hien thi cac chi so KPI tren dashboard.
# ============================================================


VALID_COLORS = {
    "teal": "",
    "gold": "gold",
    "warning": "warning",
    "danger": "danger",
    "info": "info",
}


# ============================================================
# 1. THE KPI DON
# ============================================================

def render_metric_card(
    label,
    value,
    description="",
    color="teal",
):
    """
    Hien thi mot the KPI.

    Parameters
    ----------
    label:
        Ten chi so.

    value:
        Gia tri KPI da duoc tinh tu du lieu.

    description:
        Mo ta, don vi hoac ghi chu.

    color:
        teal, gold, warning, danger, info.
    """

    color_class = VALID_COLORS.get(
        str(color).lower(),
        "",
    )

    safe_label = html.escape(
        str(label if label is not None else "")
    )

    safe_value = html.escape(
        str(value if value is not None else "—")
    )

    safe_description = html.escape(
        str(
            description
            if description is not None
            else ""
        )
    )

    st.markdown(
        f"""
        <div class="kpi-card {color_class}">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-description">{safe_description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 2. NHOM THE KPI
# ============================================================

def render_metric_row(metrics):
    """
    Hien thi mot hang KPI.

    Cau truc moi phan tu:

    {
        "label": "Tổng số cổ phiếu",
        "value": "1,476",
        "description": "Mã thuộc HOSE, HNX, UPCOM",
        "color": "teal"
    }

    Cac truong description va color khong bat buoc.
    """

    if metrics is None:
        return

    if not isinstance(metrics, (list, tuple)):
        raise TypeError(
            "metrics phai la list hoac tuple."
        )

    if len(metrics) == 0:
        return

    # Kiem tra cau truc truoc khi ve.
    for index, metric in enumerate(metrics):

        if not isinstance(metric, dict):
            raise TypeError(
                f"KPI thu {index + 1} phai la dictionary."
            )

        if "label" not in metric:
            raise ValueError(
                f"KPI thu {index + 1} thieu truong 'label'."
            )

        if "value" not in metric:
            raise ValueError(
                f"KPI thu {index + 1} thieu truong 'value'."
            )

    columns = st.columns(
        len(metrics)
    )

    for column, metric in zip(
        columns,
        metrics,
    ):

        with column:

            render_metric_card(
                label=metric["label"],
                value=metric["value"],
                description=metric.get(
                    "description",
                    "",
                ),
                color=metric.get(
                    "color",
                    "teal",
                ),
            )
