
import pandas as pd


def safe_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def safe_percent(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}%"


def calculate_alert_summary(df):

    if df.empty:
        return {
            "total": 0,
            "alerts": 0,
            "follows": 0,
            "missing": 0,
            "alert_rate": 0.0,
        }

    total = len(df)

    alerts = int(
        (df["alert_level"] == "CANH_BAO").sum()
    )

    follows = int(
        (df["alert_level"] == "THEO_DOI").sum()
    )

    missing = int(
        (df["alert_level"] == "THIEU_DU_LIEU").sum()
    )

    alert_rate = (
        alerts / total * 100
        if total > 0 else 0.0
    )

    return {
        "total": total,
        "alerts": alerts,
        "follows": follows,
        "missing": missing,
        "alert_rate": alert_rate,
    }
