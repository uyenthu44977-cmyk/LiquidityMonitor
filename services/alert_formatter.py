
ALERT_LABELS = {
    "CANH_BAO": "Cảnh báo",
    "THEO_DOI": "Theo dõi",
    "THIEU_DU_LIEU": "Thiếu dữ liệu",
    "KHONG_CO_CANH_BAO": "Không có cảnh báo",
}

ALERT_COLORS = {
    "CANH_BAO": "danger",
    "THEO_DOI": "info",
    "THIEU_DU_LIEU": "warning",
    "KHONG_CO_CANH_BAO": "success",
}


def format_alert_level(value):
    if value is None:
        return "Không xác định"

    return ALERT_LABELS.get(str(value), str(value))


def get_alert_color(value):
    return ALERT_COLORS.get(str(value), "info")
