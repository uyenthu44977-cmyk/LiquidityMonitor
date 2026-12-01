# SMART STOCK ALERT

**Dashboard giám sát hoạt động giao dịch bất thường của cổ phiếu trên HOSE, HNX và UPCOM.**

SMART STOCK ALERT được xây dựng bằng Python và Streamlit, sử dụng dữ liệu thị trường lịch sử để phát hiện các dấu hiệu bất thường về giá và hoạt động giao dịch của cổ phiếu. Ứng dụng cung cấp các chức năng tổng quan thị trường, tra cứu cảnh báo, phân tích chi tiết cổ phiếu, kiểm chứng mô hình và trình bày phương pháp nghiên cứu.

Hệ thống sử dụng phương pháp Modified Z-score để sàng lọc các quan sát bất thường dựa trên lịch sử giao dịch của từng cổ phiếu. Kết quả chỉ phục vụ mục đích giám sát và nghiên cứu, không phải khuyến nghị đầu tư.

## 1. Yêu cầu hệ thống

- Windows 10/11.
- Python 3.12 trở lên.
- Dữ liệu CSV đã xử lý trong `data_processed/csv/` hoặc snapshot đã công bố trong `data_processed/published/`.
- Thông tin xác thực SSI FastConnect trong `.env` nếu muốn thu thập và cập nhật dữ liệu mới.

Các thư viện Python được khai báo trong [`requirements.txt`](requirements.txt).

## 2. Cài đặt

Mở PowerShell tại thư mục dự án và thực hiện:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kiểm tra phiên bản Python:

```powershell
python --version
```

Yêu cầu Python 3.12 trở lên.

## 3. Dữ liệu và cấu hình

Dashboard ưu tiên đọc snapshot đang hoạt động được khai báo trong:

```text
data_processed/published/active_dataset.json
```

Nếu chưa có snapshot đang hoạt động, ứng dụng sử dụng các tệp CSV trong:

```text
data_processed/csv/
```

Để hiển thị đầy đủ các trang, cần chuẩn bị các bộ dữ liệu được khai báo trong `services/data_loader.py`, bao gồm:

**Dữ liệu thị trường và phân tích**

- `daily_stock_data.csv`
- `daily_anomaly_results.csv`
- `securities.csv`
- `daily_market_anomaly_summary.csv`
- `backtest_market_wide_days.csv`
- `daily_data_quality_report.csv`
- `price_reconciliation.csv`

**Dữ liệu kiểm chứng mô hình**

- `backtest_alert_episodes.csv`
- `backtest_baseline_performance.csv`
- `backtest_board_performance.csv`
- `backtest_bootstrap_ci.csv`
- `backtest_control_group.csv`
- `backtest_data_quality.csv`
- `backtest_missing_t1.csv`
- `backtest_signal_performance.csv`
- `backtest_thresholds.csv`

Khi có snapshot đang hoạt động, ứng dụng yêu cầu các tệp dữ liệu nằm trong snapshot đó. Nếu thiếu tệp cần thiết, ứng dụng sẽ thông báo lỗi thay vì tự động chuyển sang sử dụng bộ CSV cũ.

### 3.1. Cấu hình SSI FastConnect (tùy chọn)

Nếu muốn thu thập dữ liệu lịch sử mới, tạo tệp `.env` tại thư mục gốc dự án và điền thông tin SSI FastConnect được cấp:

```dotenv
SSI_API_KEY=your_api_key
SSI_API_SECRET=your_api_secret
```

Thông tin xác thực phải được bảo mật và không đưa lên GitHub hoặc chia sẻ công khai.

Dashboard không yêu cầu cấu hình SSI nếu chỉ sử dụng các bộ dữ liệu CSV hoặc snapshot đã có.

## 4. Chạy dashboard

Sau khi kích hoạt môi trường ảo, chạy lệnh:

```powershell
python -m streamlit run app.py
```

Mở địa chỉ được Streamlit hiển thị trên PowerShell, thông thường là:

http://localhost:8501

Dừng ứng dụng bằng tổ hợp phím `Ctrl + C` trong cửa sổ PowerShell.

## 5. Cập nhật dữ liệu

Mặc định, pipeline tự động chạy khi khởi động được tắt:

```text
SSA_ENABLE_PIPELINE=0
```

Ở chế độ mặc định, dashboard chỉ đọc dữ liệu CSV hoặc snapshot đã được tạo trước đó. Người dùng có thể sử dụng ứng dụng mà không cần kết nối SSI FastConnect nếu dữ liệu đầu vào đã đầy đủ.

Để bật pipeline khi khởi động ứng dụng, thực hiện trong PowerShell:

```powershell
$env:SSA_ENABLE_PIPELINE = "1"
python -m streamlit run app.py
```

Pipeline thực hiện các bước thu thập dữ liệu từ SSI FastConnect, xử lý dữ liệu, phân tích và công bố snapshot mới.

Cần cấu hình thông tin SSI trong `.env` trước khi bật pipeline.

Để trở về chế độ mặc định trong cửa sổ PowerShell hiện tại:

```powershell
$env:SSA_ENABLE_PIPELINE = "0"
```

Dashboard cũng cung cấp chức năng cập nhật dữ liệu thông qua nút quản lý pipeline trên giao diện. Thao tác này sẽ khởi chạy quy trình cập nhật và yêu cầu thông tin SSI FastConnect hợp lệ.

## 6. Các chức năng chính

- **Tổng quan:** Hiển thị các chỉ số tổng hợp và diễn biến bất thường của thị trường theo phiên giao dịch.
- **Danh sách cảnh báo:** Tra cứu, lọc và phân loại các cổ phiếu có dấu hiệu bất thường.
- **Chi tiết cổ phiếu:** Theo dõi dữ liệu lịch sử, các chỉ tiêu phân tích và lịch sử cảnh báo của từng mã.
- **Kiểm chứng mô hình:** Trình bày kết quả backtest, tỷ lệ xác nhận T+1, các chỉ tiêu đánh giá và chất lượng dữ liệu.
- **Phương pháp & giới hạn:** Giải thích nguồn dữ liệu, phương pháp Modified Z-score, quy tắc phân loại cảnh báo, phương pháp kiểm chứng và các giới hạn của hệ thống.

## 7. Phương pháp phát hiện bất thường

Hệ thống sử dụng Modified Z-score với các nguyên tắc chính:

- Cửa sổ tham chiếu: 60 phiên giao dịch trước đó.
- Số quan sát hợp lệ tối thiểu: 40 phiên.
- Ngưỡng phát hiện bất thường: trị tuyệt đối Modified Z-score lớn hơn 3,5.
- Không sử dụng dữ liệu tương lai trong quá trình tính toán.

Hai nhóm tín hiệu được đánh giá:

1. **Bất thường giá:** Sử dụng lợi suất điều chỉnh của cổ phiếu.
2. **Bất thường hoạt động giao dịch:** Sử dụng log khối lượng và log giá trị giao dịch.

Các trạng thái cảnh báo gồm:

- `CANH_BAO`
- `THEO_DOI`
- `THIEU_DU_LIEU`
- `KHONG_CO_CANH_BAO`

Dữ liệu thiếu hoặc không đủ điều kiện tính toán không được mặc định xem là trạng thái bình thường.

## 8. Cấu trúc thư mục

```text
SMART STOCK ALERT/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
│
├── analytics/
│   └── Các module phân tích và kiểm chứng mô hình
│
├── components/
│   └── Các thành phần giao diện dùng chung
│
├── data/
│   └── Các module thu thập dữ liệu SSI
│
├── data_processed/
│   ├── csv/
│   │   └── Các bộ dữ liệu CSV đã xử lý
│   │
│   └── published/
│       ├── active_dataset.json
│       └── Các snapshot dữ liệu đã công bố
│
├── services/
│   └── Nạp dữ liệu và điều phối pipeline
│
├── views/
│   └── Nội dung các trang dashboard
│
└── assets/
    └── style.css
```

## 9. Giới hạn sử dụng

SMART STOCK ALERT là công cụ hỗ trợ giám sát và sàng lọc các dấu hiệu giao dịch bất thường dựa trên dữ liệu thị trường lịch sử và phương pháp thống kê.

Kết quả cảnh báo không chứng minh nguyên nhân biến động, không xác định chắc chắn hành vi của từng nhóm nhà đầu tư, không dự báo giá cổ phiếu và không bảo đảm hiệu quả đầu tư trong tương lai.

Người sử dụng cần kết hợp kết quả của hệ thống với các nguồn thông tin và phương pháp phân tích độc lập trước khi đưa ra quyết định đầu tư.