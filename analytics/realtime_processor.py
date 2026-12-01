
import json
from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data_processed" / "csv"

STREAM_FILE = DATA_DIR / "streaming_market_data_structured.jsonl"
SECURITIES_FILE = DATA_DIR / "securities.csv"

# Replay outputs: separate from raw and live data
TRADE_OUTPUT = DATA_DIR / "replay_trades.csv"
QUOTE_OUTPUT = DATA_DIR / "replay_quotes.csv"

BATCH_SIZE = 20_000

TRADE_COLUMNS = [
    "data_mode",
    "received_at",
    "trading_time",
    "symbol",
    "board",
    "instrument_type",
    "price",
    "quantity",
    "value",
    "side",
    "total_volume",
]

QUOTE_COLUMNS = [
    "data_mode",
    "received_at",
    "trading_time",
    "symbol",
    "board",
    "instrument_type",
    "best_bid_price",
    "best_bid_volume",
    "best_ask_price",
    "best_ask_volume",
    "spread",
    "bid_depth_3",
    "ask_depth_3",
    "order_book_imbalance",
    "bid_levels_valid",
    "ask_levels_valid",
    "quote_quality",
]


# ============================================================
# 2. BASIC HELPERS
# ============================================================

def to_number(value):
    """
    Convert value to float.
    Missing or invalid values remain None.
    """

    if value is None:
        return None

    try:
        result = float(value)

        if pd.isna(result):
            return None

        return result

    except (TypeError, ValueError, OverflowError):
        return None


def clean_symbol(value):
    """Normalize stock symbol."""

    if value is None:
        return None

    symbol = str(value).strip().upper()

    if not symbol or symbol.lower() in {"none", "nan"}:
        return None

    return symbol


# ============================================================
# 3. LOAD STOCK UNIVERSE
# ============================================================

def load_security_universe():
    """
    Load only common stocks from securities.csv.

    This project only processes symbols that belong to
    the stock universe in securities.csv.
    """

    if not SECURITIES_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay danh muc co phieu: {SECURITIES_FILE}"
        )

    securities = pd.read_csv(
        SECURITIES_FILE,
        dtype=str,
        encoding="utf-8-sig",
    )

    required = {"symbol", "board", "stockType"}
    missing = required - set(securities.columns)

    if missing:
        raise ValueError(
            f"securities.csv thieu cot: {sorted(missing)}"
        )

    securities["symbol"] = (
        securities["symbol"].map(clean_symbol)
    )

    securities["board"] = (
        securities["board"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    securities["stockType"] = (
        securities["stockType"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Keep only common stocks.
    securities = securities[
        securities["stockType"].str.casefold() == "stock"
    ].copy()

    securities = securities.dropna(subset=["symbol"])

    securities = securities[
        securities["symbol"].ne("")
    ]

    securities = securities.drop_duplicates(
        subset=["symbol"],
        keep="last",
    )

    security_map = (
        securities
        .set_index("symbol")
        .to_dict("index")
    )

    if not security_map:
        raise ValueError(
            "Danh muc co phieu rong. Kiem tra securities.csv."
        )

    return security_map


def resolve_board(symbol, raw_board, security_map):
    """
    Prefer board from original WebSocket message.
    If missing, recover board from securities.csv.
    """

    board = None

    if raw_board is not None:
        candidate = str(raw_board).strip().upper()

        if candidate not in {"", "NONE", "NAN"}:
            board = candidate

    if board is None:
        security = security_map.get(symbol)

        if security:
            candidate = str(
                security.get("board", "")
            ).strip().upper()

            if candidate not in {"", "NONE", "NAN"}:
                board = candidate

    return board


# ============================================================
# 4. QUOTE LEVEL VALIDATION
# ============================================================

def read_level(prices, volumes, index):
    """
    Return (price, volume).

    None means missing or invalid data.
    (0, 0) means an empty order-book level.
    """

    if not isinstance(prices, list):
        return None

    if not isinstance(volumes, list):
        return None

    if index >= len(prices) or index >= len(volumes):
        return None

    price = to_number(prices[index])
    volume = to_number(volumes[index])

    if price is None or volume is None:
        return None

    if price < 0 or volume < 0:
        return None

    # A volume without a price is invalid.
    if price == 0 and volume > 0:
        return None

    return price, volume


# ============================================================
# 5. QUOTE PROCESSING
# ============================================================

def process_quote(raw):
    data = raw.get("data")

    if not isinstance(data, dict):
        return None

    symbol = clean_symbol(
        raw.get("symbol") or data.get("symbol")
    )

    if not symbol:
        return None

    bid_prices = data.get("bid_prices")
    bid_volumes = data.get("bid_volumes")

    ask_prices = data.get("ask_prices")
    ask_volumes = data.get("ask_volumes")

    # Read first 3 bid and ask levels.
    bid_levels = [
        read_level(bid_prices, bid_volumes, i)
        for i in range(3)
    ]

    ask_levels = [
        read_level(ask_prices, ask_volumes, i)
        for i in range(3)
    ]

    valid_bid_levels = [
        level for level in bid_levels
        if level is not None
    ]

    valid_ask_levels = [
        level for level in ask_levels
        if level is not None
    ]

    # Best bid: first non-empty valid bid level.
    best_bid = next(
        (
            level for level in valid_bid_levels
            if level[0] > 0
        ),
        None,
    )

    # Best ask: first non-empty valid ask level.
    best_ask = next(
        (
            level for level in valid_ask_levels
            if level[0] > 0
        ),
        None,
    )

    best_bid_price = best_bid[0] if best_bid else None
    best_bid_volume = best_bid[1] if best_bid else None

    best_ask_price = best_ask[0] if best_ask else None
    best_ask_volume = best_ask[1] if best_ask else None

    # Total depth of first 3 levels.
    bid_depth_3 = (
        sum(level[1] for level in valid_bid_levels)
        if valid_bid_levels
        else None
    )

    ask_depth_3 = (
        sum(level[1] for level in valid_ask_levels)
        if valid_ask_levels
        else None
    )

    # Check whether all first 3 levels on both sides
    # are represented and valid.
    complete_bid = all(
        level is not None for level in bid_levels
    )

    complete_ask = all(
        level is not None for level in ask_levels
    )

    # Order Book Imbalance (OBI-3).
    imbalance = None

    if (
        complete_bid
        and complete_ask
        and bid_depth_3 is not None
        and ask_depth_3 is not None
    ):
        total_depth = bid_depth_3 + ask_depth_3

        if total_depth > 0:
            imbalance = (
                bid_depth_3 - ask_depth_3
            ) / total_depth

    # Bid-Ask Spread.
    spread = None

    if (
        best_bid_price is not None
        and best_ask_price is not None
        and best_bid_price > 0
        and best_ask_price > 0
    ):
        spread = best_ask_price - best_bid_price

    # Quote data quality.
    if complete_bid and complete_ask:
        quote_quality = "COMPLETE_TOP3"

    elif valid_bid_levels or valid_ask_levels:
        quote_quality = "PARTIAL"

    else:
        quote_quality = "INVALID"

    return {
        "data_mode": "REPLAY",
        "received_at": raw.get("received_at"),
        "trading_time": data.get("trading_time"),
        "symbol": symbol,
        "board": raw.get("board"),
        "instrument_type": "STOCK",
        "best_bid_price": best_bid_price,
        "best_bid_volume": best_bid_volume,
        "best_ask_price": best_ask_price,
        "best_ask_volume": best_ask_volume,
        "spread": spread,
        "bid_depth_3": bid_depth_3,
        "ask_depth_3": ask_depth_3,
        "order_book_imbalance": imbalance,
        "bid_levels_valid": len(valid_bid_levels),
        "ask_levels_valid": len(valid_ask_levels),
        "quote_quality": quote_quality,
    }


# ============================================================
# 6. TRADE PROCESSING
# ============================================================

def process_trade(raw):
    data = raw.get("data")

    if not isinstance(data, dict):
        return None

    symbol = clean_symbol(
        raw.get("symbol") or data.get("symbol")
    )

    if not symbol:
        return None

    price = to_number(data.get("price"))
    quantity = to_number(data.get("quantity"))

    if price is None or quantity is None:
        return None

    if price <= 0 or quantity <= 0:
        return None

    return {
        "data_mode": "REPLAY",
        "received_at": raw.get("received_at"),
        "trading_time": data.get("trading_time"),
        "symbol": symbol,
        "board": raw.get("board"),
        "instrument_type": "STOCK",
        "price": price,
        "quantity": quantity,
        "value": price * quantity,
        "side": data.get("side"),
        "total_volume": to_number(
            data.get("total_volume")
        ),
    }


# ============================================================
# 7. BATCH WRITING
# ============================================================

def flush_batch(records, output_path, columns, write_header):
    """Write records in batches to avoid high memory usage."""

    if not records:
        return write_header

    df = pd.DataFrame(
        records,
        columns=columns,
    )

    df.to_csv(
        output_path,
        mode="a",
        header=write_header,
        index=False,
        encoding="utf-8-sig" if write_header else "utf-8",
    )

    return False


# ============================================================
# 8. STREAM PROCESSING
# ============================================================

def process_stream():

    if not STREAM_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay file streaming: {STREAM_FILE}"
        )

    # Load the project's stock universe.
    security_map = load_security_universe()

    print(
        f"So ma co phieu trong securities.csv: "
        f"{len(security_map):,}"
    )

    # Rebuild derived Replay outputs.
    # The original JSONL file is never modified.
    for output in [TRADE_OUTPUT, QUOTE_OUTPUT]:
        if output.exists():
            output.unlink()

    trade_batch = []
    quote_batch = []

    trade_header = True
    quote_header = True

    stats = {
        "total_messages": 0,
        "invalid_json": 0,
        "invalid_messages": 0,
        "outside_universe": 0,
        "stock_messages": 0,
        "trades": 0,
        "quotes": 0,
        "board_recovered": 0,
        "board_missing": 0,
        "quote_complete": 0,
        "quote_partial": 0,
        "quote_invalid": 0,
    }

    print("Dang doc va xu ly JSONL theo tung dong...")

    with STREAM_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            stats["total_messages"] += 1

            # ------------------------------------------------
            # Parse JSON
            # ------------------------------------------------

            try:
                raw = json.loads(line)

            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue

            if not isinstance(raw, dict):
                stats["invalid_messages"] += 1
                continue

            # ------------------------------------------------
            # Get message type
            # ------------------------------------------------

            message_type = str(
                raw.get("message_type", "")
            ).strip().upper()

            if message_type not in {"TRADE", "QUOTE"}:
                stats["invalid_messages"] += 1
                continue

            # ------------------------------------------------
            # Get symbol
            # ------------------------------------------------

            raw_data = raw.get("data")

            data_symbol = (
                raw_data.get("symbol")
                if isinstance(raw_data, dict)
                else None
            )

            symbol = clean_symbol(
                raw.get("symbol") or data_symbol
            )

            if not symbol:
                stats["invalid_messages"] += 1
                continue

            # ------------------------------------------------
            # FILTER STOCK UNIVERSE
            # ------------------------------------------------

            security = security_map.get(symbol)

            # Ignore symbols not included in securities.csv.
            # This excludes ETFs, warrants and other instruments
            # outside the scope of this project.
            if security is None:
                stats["outside_universe"] += 1
                continue

            # Extra validation: only common stocks.
            if (
                str(security.get("stockType", ""))
                .strip()
                .casefold()
                != "stock"
            ):
                stats["outside_universe"] += 1
                continue

            stats["stock_messages"] += 1

            # ------------------------------------------------
            # Resolve board
            # ------------------------------------------------

            raw_board = raw.get("board")

            board = resolve_board(
                symbol,
                raw_board,
                security_map,
            )

            has_raw_board = (
                raw_board is not None
                and str(raw_board).strip().upper()
                not in {"", "NONE", "NAN"}
            )

            if not has_raw_board and board:
                stats["board_recovered"] += 1

            elif not board:
                stats["board_missing"] += 1

            # ------------------------------------------------
            # Process TRADE
            # ------------------------------------------------

            if message_type == "TRADE":

                record = process_trade(raw)

                if record is None:
                    stats["invalid_messages"] += 1
                    continue

                record["board"] = board
                record["instrument_type"] = "STOCK"

                trade_batch.append(record)
                stats["trades"] += 1

            # ------------------------------------------------
            # Process QUOTE
            # ------------------------------------------------

            elif message_type == "QUOTE":

                record = process_quote(raw)

                if record is None:
                    stats["invalid_messages"] += 1
                    continue

                record["board"] = board
                record["instrument_type"] = "STOCK"

                quote_batch.append(record)
                stats["quotes"] += 1

                if record["quote_quality"] == "COMPLETE_TOP3":
                    stats["quote_complete"] += 1

                elif record["quote_quality"] == "PARTIAL":
                    stats["quote_partial"] += 1

                else:
                    stats["quote_invalid"] += 1

            # ------------------------------------------------
            # Flush batches
            # ------------------------------------------------

            if len(trade_batch) >= BATCH_SIZE:

                trade_header = flush_batch(
                    trade_batch,
                    TRADE_OUTPUT,
                    TRADE_COLUMNS,
                    trade_header,
                )

                trade_batch.clear()

            if len(quote_batch) >= BATCH_SIZE:

                quote_header = flush_batch(
                    quote_batch,
                    QUOTE_OUTPUT,
                    QUOTE_COLUMNS,
                    quote_header,
                )

                quote_batch.clear()

    # ========================================================
    # FLUSH REMAINING RECORDS
    # ========================================================

    trade_header = flush_batch(
        trade_batch,
        TRADE_OUTPUT,
        TRADE_COLUMNS,
        trade_header,
    )

    quote_header = flush_batch(
        quote_batch,
        QUOTE_OUTPUT,
        QUOTE_COLUMNS,
        quote_header,
    )

    # Create empty CSVs with headers if no records were found.
    if trade_header:

        pd.DataFrame(
            columns=TRADE_COLUMNS
        ).to_csv(
            TRADE_OUTPUT,
            index=False,
            encoding="utf-8-sig",
        )

    if quote_header:

        pd.DataFrame(
            columns=QUOTE_COLUMNS
        ).to_csv(
            QUOTE_OUTPUT,
            index=False,
            encoding="utf-8-sig",
        )

    return stats


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SMART STOCK ALERT")
    print("INTRADAY STREAM PROCESSOR - REPLAY MODE")
    print("STOCK UNIVERSE FILTER ENABLED")
    print("=" * 60)

    stats = process_stream()

    print("\n========== PROCESSING SUMMARY ==========")

    for key, value in stats.items():
        print(f"{key:25s}: {value:,}")

    print("\n========== OUTPUT FILES ==========")
    print("TRADE:", TRADE_OUTPUT)
    print("QUOTE:", QUOTE_OUTPUT)

    print("\n========== SAMPLE TRADE ==========")

    trade_df = pd.read_csv(
        TRADE_OUTPUT,
        nrows=5,
    )

    if not trade_df.empty:
        print(trade_df.to_string(index=False))
    else:
        print("Khong co ban tin Trade hop le.")

    print("\n========== SAMPLE QUOTE ==========")

    quote_df = pd.read_csv(
        QUOTE_OUTPUT,
        nrows=5,
    )

    if not quote_df.empty:
        print(quote_df.to_string(index=False))
    else:
        print("Khong co ban tin Quote hop le.")

    print("\nHOAN TAT REPLAY PROCESSING.")


if __name__ == "__main__":
    main()
