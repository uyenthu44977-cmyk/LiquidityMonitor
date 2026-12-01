
import os
import asyncio
import pandas as pd
from dotenv import load_dotenv

from ssi_sdk import AsyncAuth, AsyncData


# =========================================================
# 1. CAU HINH
# =========================================================

load_dotenv()

DATES = [
    "2026/11/23",
    "2026/07/28",
    "2025/10/27",
]

TARGETS = {"FOX", "MVN", "VGI", "VNX"}

SUMMARY_FILE = "data_processed/csv/summary.csv"
OUTPUT_FILE = "data_processed/csv/master_data_reconciliation.csv"


# =========================================================
# 2. LAY DU LIEU VA DOI CHIEU
# =========================================================

async def main():

    # Doc du lieu Summary
    summary = pd.read_csv(SUMMARY_FILE)

    summary["tradingDate"] = pd.to_datetime(
        summary["tradingDate"],
        errors="coerce"
    ).dt.strftime("%Y/%m/%d")

    # Lay thong tin xac thuc SSI tu file .env
    api_key = os.getenv("SSI_API_KEY")
    api_secret = os.getenv("SSI_API_SECRET")

    if not api_key or not api_secret:
        raise ValueError(
            "Thieu SSI_API_KEY hoac SSI_API_SECRET trong file .env"
        )

    results = []

    # =====================================================
    # 3. KET NOI SSI VA LAY MASTER DATA LICH SU
    # =====================================================

    async with AsyncAuth(
        api_key=api_key,
        api_secret=api_secret
    ) as auth:

        await auth.authenticate()

        async with AsyncData(auth) as client:

            for date in DATES:

                print(f"\nDang lay master data: {date}")

                master = await client.market_data.get_master_data_historical(
                    date,
                    date
                )

                print("So ban ghi SSI tra ve:", len(master))

                for item in master:

                    if item.symbol not in TARGETS:
                        continue

                    results.append({
    "symbol": item.symbol,
    "tradingDate": item.trading_date,
    "ref_price": item.ref_price,
    "ceiling": item.ceiling,
    "floor": item.floor,
})

    # =====================================================
    # 4. CHUYEN DU LIEU SSI THANH DATAFRAME
    # =====================================================

    master_df = pd.DataFrame(results)

    if master_df.empty:
        print("\nKhong lay duoc du lieu cua cac ma can kiem tra.")
        return

    # Loai bo ban ghi trung neu co
    master_df = master_df.drop_duplicates(
        subset=["symbol", "tradingDate"],
        keep="last"
    )

    # =====================================================
    # 5. GHEP VOI SUMMARY.CSV
    # =====================================================

    merged = summary.merge(
        master_df,
        on=["symbol", "tradingDate"],
        how="inner"
    )

    # =====================================================
    # 6. TINH TY SUAT SINH LOI THEO GIA THAM CHIEU SSI
    # =====================================================

    merged["calc_pct_from_ref"] = (
        (merged["close"] / merged["ref_price"] - 1) * 100
    )

    merged["pct_difference"] = (
        merged["calc_pct_from_ref"]
        - merged["priceChangePercentage"]
    )

    merged["abs_pct_difference"] = (
        merged["pct_difference"].abs()
    )

    # =====================================================
    # 7. XUAT KET QUA
    # =====================================================

    columns = [
        "symbol",
        "tradingDate",
        "board",
        "close",
        "priceChange",
        "priceChangePercentage",
        "ref_price",
        "calc_pct_from_ref",
        "pct_difference",
        "abs_pct_difference",
        "ceiling",
        "floor",
    ]

    print("\n===== KET QUA DOI CHIEU =====")

    if merged.empty:

        print("Khong co ban ghi trung khop.")

    else:

        print(
            merged[columns]
            .sort_values(["symbol", "tradingDate"])
            .to_string(index=False)
        )

        print("\n===== THONG KE SAI LECH =====")

        print(
            "So ban ghi doi chieu:",
            len(merged)
        )

        print(
            "Sai lech tuyet doi trung binh:",
            round(merged["abs_pct_difference"].mean(), 6),
            "diem phan tram"
        )

        print(
            "Sai lech tuyet doi lon nhat:",
            round(merged["abs_pct_difference"].max(), 6),
            "diem phan tram"
        )

        print(
            "So ban ghi sai lech <= 0.1 diem phan tram:",
            (merged["abs_pct_difference"] <= 0.1).sum()
        )

    merged.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDa luu:", OUTPUT_FILE)


# =========================================================
# 8. CHAY CHUONG TRINH
# =========================================================

if __name__ == "__main__":
    asyncio.run(main())
