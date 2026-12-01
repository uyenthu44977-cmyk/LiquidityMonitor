import os
import time
import traceback
from pathlib import Path
from datetime import datetime, date, timedelta

import requests
import pandas as pd
from dotenv import load_dotenv


# ============================================================
# 1. CAU HINH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data_processed"
CSV_DIR = DATA_DIR / "csv"

load_dotenv(PROJECT_DIR / ".env")

API_KEY = os.getenv("SSI_API_KEY")
API_SECRET = os.getenv("SSI_API_SECRET")

BASE_URL = "https://api.ssi.com.vn/api/v3"
TOKEN_URL = f"{BASE_URL}/auth/token"

BOARDS = ["HOSE", "HNX", "UPCOM"]

FROM_DATE = "2025/01/01"
TO_DATE = date.today().strftime("%Y/%m/%d")

PAGE_SIZE = 1000
MAX_RETRIES = 5
REQUEST_DELAY = 0.25

ACCESS_TOKEN = None
SESSION = requests.Session()


# ============================================================
# 2. CAC HAM CSV
# ============================================================

def load_tables_from_csv():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}

    for csv_path in sorted(CSV_DIR.glob("*.csv")):
        tables[csv_path.stem] = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False
        )
        print(f"Da nap CSV: {csv_path}")

    return tables


def initialize_tables(tables):
    schemas = {
        "collection_status": [
            "board",
            "symbol",
            "data_type",
            "start_date",
            "next_page",
            "is_complete",
            "updated_at"
        ],
        "collection_errors": [
            "board",
            "symbol",
            "data_type",
            "error_message",
            "error_time"
        ]
    }

    for table_name, columns in schemas.items():
        if table_name not in tables:
            tables[table_name] = pd.DataFrame(columns=columns)


def ensure_columns(tables, table_name, dataframe):
    if table_name not in tables:
        tables[table_name] = pd.DataFrame(columns=dataframe.columns)
        return

    table = tables[table_name]
    for column in dataframe.columns:
        if column not in table.columns:
            table[column] = pd.NA


def _matches(table, board, symbol, data_type=None):
    mask = (
        table["board"].astype(str).eq(str(board))
        & table["symbol"].astype(str).eq(str(symbol))
    )
    if data_type is not None:
        mask &= table["data_type"].astype(str).eq(str(data_type))
    return mask


def _append_rows(tables, table_name, dataframe):
    ensure_columns(tables, table_name, dataframe)
    table = tables[table_name]
    columns = list(table.columns)
    tables[table_name] = pd.concat(
        [table, dataframe.reindex(columns=columns)],
        ignore_index=True
    )


# ============================================================
# 3. XAC THUC SSI
# ============================================================

def get_access_token():
    global ACCESS_TOKEN

    if not API_KEY or not API_SECRET:
        raise ValueError(
            "Khong tim thay SSI_API_KEY hoac SSI_API_SECRET trong file .env"
        )

    response = SESSION.post(
        TOKEN_URL,
        json={
            "apiKey": API_KEY,
            "apiSecret": API_SECRET
        },
        timeout=30
    )

    response.raise_for_status()

    result = response.json()
    ACCESS_TOKEN = result.get("accessToken")

    if not ACCESS_TOKEN:
        raise ValueError(
            f"SSI khong tra ve accessToken: {result}"
        )

    print("Lay Access Token thanh cong.")


def api_get(url, params=None):
    global ACCESS_TOKEN

    for attempt in range(1, MAX_RETRIES + 1):

        if not ACCESS_TOKEN:
            get_access_token()

        headers = {
            "Authorization": f"Bearer {ACCESS_TOKEN}",
            "Content-Type": "application/json"
        }

        try:
            response = SESSION.get(
                url,
                headers=headers,
                params=params,
                timeout=60
            )

            if response.status_code == 401:
                print("Token het han, dang lay token moi...")
                get_access_token()
                continue

            if response.status_code == 429:
                wait_time = min(attempt * 5, 30)
                print(f"SSI gioi han request. Cho {wait_time} giay...")
                time.sleep(wait_time)
                continue

            if response.status_code in [500, 502, 503, 504]:
                time.sleep(attempt * 3)
                continue

            response.raise_for_status()

            return response.json()

        except requests.RequestException:
            if attempt == MAX_RETRIES:
                raise

            time.sleep(attempt * 3)

    raise RuntimeError("Khong the ket noi SSI API sau nhieu lan thu.")


def extract_data(response):
    if isinstance(response, list):
        return response

    if isinstance(response, dict):
        data = response.get("data", [])

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            for key in ["items", "data", "records"]:
                if isinstance(data.get(key), list):
                    return data[key]

    return []


# ============================================================
# 4. LAY DANH SACH CO PHIEU
# ============================================================

def get_securities():
    all_securities = []

    for board in BOARDS:
        print(f"\nDang lay danh sach ma co phieu {board}...")

        url = f"{BASE_URL}/data/securitiesByBoard"

        response = api_get(
            url,
            params={"board": board}
        )

        records = extract_data(response)

        for item in records:
            stock_type = str(item.get("stockType", "")).strip()

            if stock_type.lower() != "stock":
                continue

            symbol = item.get("symbol")

            if not symbol:
                continue

            all_securities.append({
                "board": board,
                "symbol": str(symbol).strip(),
                "symbolNameVi": item.get("symbolNameVi"),
                "stockType": stock_type,
                "updated_at": datetime.now()
            })

        print(
            f"{board}: "
            f"{sum(1 for x in all_securities if x['board'] == board)} "
            "ma co phieu thuong"
        )

        time.sleep(REQUEST_DELAY)

    return pd.DataFrame(all_securities)


def save_securities(tables, dataframe):
    if dataframe.empty:
        return

    dataframe = dataframe.drop_duplicates(
        subset=["board", "symbol"]
    )

    ensure_columns(tables, "securities", dataframe)
    existing = tables["securities"]

    existing_keys = set(
        zip(
            existing["board"].astype(str),
            existing["symbol"].astype(str)
        )
    )
    new_data = dataframe[
        ~dataframe.apply(
            lambda row: (
                str(row["board"]),
                str(row["symbol"])
            ) in existing_keys,
            axis=1
        )
    ].copy()

    if not new_data.empty:
        _append_rows(tables, "securities", new_data)

    print(
        f"Da them {len(new_data):,} ma moi. "
        f"Tong danh sach: {len(dataframe):,} ma."
    )


# ============================================================
# 5. TRANG THAI THU THAP DU LIEU
# ============================================================

def get_status(tables, board, symbol, data_type):
    status_table = tables["collection_status"]
    matches = status_table.loc[
        _matches(status_table, board, symbol, data_type)
    ]

    if matches.empty:
        return None

    if "updated_at" in matches.columns:
        matches = matches.sort_values(
            "updated_at",
            ascending=False,
            kind="stable"
        )

    row = matches.iloc[0]
    return row["start_date"], row["next_page"], row["is_complete"]


def update_collection_status(
    tables,
    board,
    symbol,
    data_type,
    start_date,
    next_page,
    is_complete
):
    now = datetime.now().isoformat(sep=" ")

    status_table = tables["collection_status"]
    mask = _matches(status_table, board, symbol, data_type)

    if mask.any():
        status_table.loc[mask, "start_date"] = str(start_date)
        status_table.loc[mask, "next_page"] = str(next_page)
        status_table.loc[mask, "is_complete"] = str(is_complete).lower()
        status_table.loc[mask, "updated_at"] = now
    else:
        _append_rows(
            tables,
            "collection_status",
            pd.DataFrame([{
                "board": board,
                "symbol": symbol,
                "data_type": data_type,
                "start_date": str(start_date),
                "next_page": str(next_page),
                "is_complete": str(is_complete).lower(),
                "updated_at": now
            }])
        )


def get_last_date(tables, table_name, board, symbol):
    if table_name not in tables:
        return None

    table = tables[table_name]
    if "tradingDate" not in table.columns:
        return None

    matches = table.loc[_matches(table, board, symbol), "tradingDate"]
    dates = (
        matches.astype(str)
        .str.replace("-", "/", regex=False)
        .str[:10]
    )
    dates = dates[dates.ne("")]

    if dates.empty:
        return None

    value = dates.max()

    try:
        return datetime.strptime(value, "%Y/%m/%d").date()
    except ValueError:
        return None


def get_collection_task(tables, board, symbol, data_type, table_name):
    status = get_status(
        tables,
        board,
        symbol,
        data_type
    )

    # Neu lan truoc bi gian doan thi tiep tuc tu trang dang do
    is_complete = (
        str(status[2]).strip().lower() in {"true", "1", "yes"}
        if status
        else True
    )
    if status and not is_complete:
        return status[0], max(int(status[1] or 1), 1)

    # Neu da hoan tat hoac chua co trang thai:
    # lay ngay cuoi cung da luu trong CSV
    last_date = get_last_date(
        tables,
        table_name,
        board,
        symbol
    )

    if last_date:
        start_date = (
            last_date + timedelta(days=1)
        ).strftime("%Y/%m/%d")
    else:
        start_date = FROM_DATE

    return start_date, 1


# ============================================================
# 6. LUU DU LIEU THEO NGUYEN TAC CHI THEM BAN GHI MOI
# ============================================================

def save_page(tables, table_name, dataframe, board, symbol):
    if dataframe.empty:
        return 0

    dataframe = dataframe.copy()

    dataframe["board"] = board
    dataframe["symbol"] = symbol

    if "tradingDate" not in dataframe.columns:
        raise ValueError(
            f"Du lieu {table_name} khong co cot tradingDate."
        )

    dataframe["tradingDate"] = (
        dataframe["tradingDate"]
        .astype(str)
        .str.replace("-", "/", regex=False)
        .str[:10]
    )

    dataframe = dataframe.drop_duplicates(
        subset=["board", "symbol", "tradingDate"]
    )

    ensure_columns(tables, table_name, dataframe)
    existing = tables[table_name]

    existing_mask = _matches(existing, board, symbol)
    existing_dates = (
        existing.loc[existing_mask, "tradingDate"]
        .astype(str)
        .str.replace("-", "/", regex=False)
        .str[:10]
    )
    existing_set = set(existing_dates)

    new_data = dataframe[
        ~dataframe["tradingDate"].isin(existing_set)
    ].copy()

    if new_data.empty:
        return 0

    _append_rows(tables, table_name, new_data)
    return len(new_data)


# ============================================================
# 7. LAY SUMMARY VA OHLC
# ============================================================

def get_summary_page(symbol, start_date, end_date, page):
    url = f"{BASE_URL}/data/securitiesSummary"

    params = {
        "symbol": symbol,
        "from": start_date,
        "to": end_date,
        "pageNumber": page,
        "pageSize": PAGE_SIZE
    }

    return api_get(url, params)


def get_ohlcv_page(symbol, start_date, end_date, page):
    url = f"{BASE_URL}/data/ohlc"

    params = {
        "symbol": symbol,
        "from": f"{start_date} 00:00:00",
        "to": f"{end_date} 23:59:59",
        "timeFrame": "1d",
        "pageIndex": page,
        "pageSize": PAGE_SIZE
    }

    return api_get(url, params)


def get_page_count(response):
    if not isinstance(response, dict):
        return None

    for key in ["pageCount", "totalPages", "totalPage"]:
        value = response.get(key)

        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass

    return None


def collect_data_type(
    tables,
    board,
    symbol,
    data_type,
    table_name,
    start_date
):
    task_start, page = get_collection_task(
        tables,
        board,
        symbol,
        data_type,
        table_name
    )

    # Neu co ngay bat dau moi tu CSV thi uu tien ngay do
    if task_start:
        start_date = task_start

    if datetime.strptime(start_date, "%Y/%m/%d").date() > date.today():
        print(f"{data_type}: da cap nhat den ngay hien tai.")
        return

    print(
        f"{data_type}: tu {start_date}, trang {page}"
    )

    while True:
        if data_type == "summary":
            response = get_summary_page(
                symbol,
                start_date,
                TO_DATE,
                page
            )
        else:
            response = get_ohlcv_page(
                symbol,
                start_date,
                TO_DATE,
                page
            )

        records = extract_data(response)

        if not records:
            update_collection_status(
                tables,
                board,
                symbol,
                data_type,
                start_date,
                page,
                True
            )
            print(f"{data_type}: khong con du lieu.")
            break

        dataframe = pd.DataFrame(records)

        inserted = save_page(
            tables,
            table_name,
            dataframe,
            board,
            symbol
        )

        print(
            f"{data_type}: trang {page}, "
            f"nhan {len(records)} dong, "
            f"them moi {inserted} dong"
        )

        page_count = get_page_count(response)

        # Cap nhat tien do sau moi trang
        if page_count is not None:
            is_last_page = page >= page_count
        else:
            is_last_page = len(records) < PAGE_SIZE

        if is_last_page:
            update_collection_status(
                tables,
                board,
                symbol,
                data_type,
                start_date,
                page,
                True
            )
            break

        update_collection_status(
            tables,
            board,
            symbol,
            data_type,
            start_date,
            page + 1,
            False
        )

        page += 1
        time.sleep(REQUEST_DELAY)


# ============================================================
# 8. GHI NHAN LOI
# ============================================================

def record_error(tables, board, symbol, data_type, error):
    _append_rows(
        tables,
        "collection_errors",
        pd.DataFrame([{
            "board": board,
            "symbol": symbol,
            "data_type": data_type,
            "error_message": str(error)[:5000],
            "error_time": datetime.now()
        }])
    )


# ============================================================
# 9. THONG KE DU LIEU
# ============================================================

def export_tables_to_csv(tables):
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    for table_name, dataframe in tables.items():
        csv_path = CSV_DIR / f"{table_name}.csv"
        temporary_path = CSV_DIR / f".{table_name}.csv.tmp"
        dataframe.to_csv(temporary_path, index=False)
        temporary_path.replace(csv_path)
        print(f"Da luu CSV: {csv_path}")


def show_statistics(tables):
    print("\n" + "=" * 60)
    print("THONG KE DU LIEU")
    print("=" * 60)

    for table_name in [
        "securities",
        "summary",
        "ohlcv",
        "collection_status",
        "collection_errors"
    ]:
        if table_name in tables:
            print(f"{table_name}: {len(tables[table_name]):,} dong")
        else:
            print(f"{table_name}: chua co du lieu")

    print("\nThu muc CSV:", CSV_DIR)


# ============================================================
# 10. CHUONG TRINH CHINH
# ============================================================

def main():
    print("=" * 65)
    print("STOCK MARKET DATA COLLECTOR - SSI FASTCONNECT V3")
    print("=" * 65)

    if not API_KEY or not API_SECRET:
        raise ValueError(
            "Vui long kiem tra SSI_API_KEY va SSI_API_SECRET trong .env"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tables = load_tables_from_csv()
    initialize_tables(tables)

    try:
        get_access_token()

        # Lay danh sach ma co phieu tren ca 3 san
        securities = get_securities()

        if securities.empty:
            print("Khong lay duoc danh sach co phieu.")
            return

        # Chi them ma moi, khong xoa danh sach cu
        save_securities(tables, securities)

        total = len(securities)

        print("\nTong so ma:", total)

        for index, row in securities.iterrows():
            board = row["board"]
            symbol = row["symbol"]

            print("\n" + "-" * 65)
            print(
                f"[{index + 1}/{total}] {symbol} - {board}"
            )
            print("-" * 65)

            # SUMMARY
            try:
                collect_data_type(
                    tables,
                    board,
                    symbol,
                    "summary",
                    "summary",
                    FROM_DATE
                )

            except KeyboardInterrupt:
                raise

            except Exception as error:
                print(f"LOI Summary {symbol}: {error}")
                traceback.print_exc()

                record_error(
                    tables,
                    board,
                    symbol,
                    "summary",
                    error
                )

            # OHLCV
            try:
                collect_data_type(
                    tables,
                    board,
                    symbol,
                    "ohlcv",
                    "ohlcv",
                    FROM_DATE
                )

            except KeyboardInterrupt:
                raise

            except Exception as error:
                print(f"LOI OHLCV {symbol}: {error}")
                traceback.print_exc()

                record_error(
                    tables,
                    board,
                    symbol,
                    "ohlcv",
                    error
                )

            time.sleep(REQUEST_DELAY)

        print("\nDA HOAN THANH QUA TRINH THU THAP DU LIEU.")

    except KeyboardInterrupt:
        print("\nDa nhan Ctrl+C. Dung chuong trinh.")
        print("Dang luu du lieu vao cac file CSV.")

    finally:
        try:
            show_statistics(tables)
        finally:
            export_tables_to_csv(tables)


if __name__ == "__main__":
    main()