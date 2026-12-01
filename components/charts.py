from typing import Any

import plotly.graph_objects as go
import streamlit as st


def render_plotly_chart(fig: go.Figure, **kwargs: Any) -> None:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#000000"),
        title_font_color="#000000",
        legend=dict(font=dict(color="#000000")),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font=dict(color="#000000"),
        ),
    )
    fig.update_xaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
    )
    fig.update_yaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
    )
    fig.update_annotations(font_color="#000000")

    st.plotly_chart(fig, theme=None, **kwargs)
