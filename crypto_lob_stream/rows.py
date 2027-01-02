"""What the recorder saves from a parsed record, and whether it is fit to save.

A parser turns an exchange's message into records (dicts with a "type"). clean_row() maps one
record to the row its table stores, field for field as the recorder does; row_problem() says why a
record can't be saved, or None. The recorder skips and counts a record with a problem instead of
saving it, and an unexpected record never reaches the code that could drop the connection.

The checks are those a saved row must pass to be both writable and believable: every field the
table needs is there with the type it is stored as, numbers are finite, prices are positive and
quantities not negative, a book side is "bid" or "ask", and times and update ids are positive
integers within int64. They say nothing about whether a value is the exchange's: that is the
checksums', the gap detector's and the audits' job.
"""
from __future__ import annotations

import math
from typing import Optional

from .schemas import (BOOK_TICKER_SCHEMA, DEPTH_SCHEMA, FUNDING_SCHEMA, LIQUIDATION_SCHEMA,
                      OPEN_INTEREST_SCHEMA, TRADE_SCHEMA)

INT32_MAX = 2**31 - 1
INT64_MAX = 2 ** 63 - 1

# the record fields each type's row is made from: (row field, record field, required)
_FIELDS = {
    "trade": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
              ("trade_id", "trade_id", True), ("price", "price", True), ("quantity", "quantity", True),
              ("buyer_maker", "buyer_maker", True), ("fill_count", "fill_count", False)],
    "depth": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
              ("side", "side", True), ("price", "price", True), ("quantity", "quantity", True),
              ("first_update_id", "first_update_id", True), ("last_update_id", "last_update_id", True)],
    "funding": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
                ("mark_price", "mark_price", True), ("funding_rate", "funding_rate", True),
                ("next_funding_ms", "next_funding_ms", True)],
    "liquidation": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
                    ("side", "side", True), ("price", "price", True), ("quantity", "quantity", True),
                    ("order_type", "order_type", False), ("time_in_force", "time_in_force", False),
                    ("order_status", "order_status", False), ("avg_price", "avg_price", False),
                    ("last_filled_qty", "last_filled_qty", False), ("filled_qty_cum", "filled_qty_cum", False)],
    "open_interest": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
                      ("open_interest", "open_interest", True), ("open_interest_value", "open_interest_value", True)],
    "book_ticker": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", False),
                    ("update_id", "update_id", True), ("bid_price", "bid_price", True), ("bid_qty", "bid_qty", True),
                    ("ask_price", "ask_price", True), ("ask_qty", "ask_qty", True)],
    "funding_settlement": [("timestamp_ms", "timestamp_ms", True), ("exchange_ts", "exchange_ts", True),
                           ("funding_rate", "funding_rate", True), ("mark_price", "mark_price", False)],
}

SCHEMAS = {"trade": TRADE_SCHEMA, "depth": DEPTH_SCHEMA, "funding": FUNDING_SCHEMA,
           "liquidation": LIQUIDATION_SCHEMA, "open_interest": OPEN_INTEREST_SCHEMA,
           "book_ticker": BOOK_TICKER_SCHEMA}

# a value of None is allowed here even where the record must carry the field: the exchange sent it
# empty, or doesn't send it (OKX's funding channel has no mark price)
_NULLABLE = {"next_funding_ms", "open_interest_value", "fill_count", "mark_price"}
_POSITIVE = {"price", "mark_price", "bid_price", "ask_price", "avg_price"}
_NOT_NEGATIVE = {"quantity", "bid_qty", "ask_qty", "open_interest", "open_interest_value",
                 "last_filled_qty", "filled_qty_cum"}
_TIMES = {"timestamp_ms", "exchange_ts", "next_funding_ms"}
_IDS = {"first_update_id", "last_update_id", "update_id", "trade_id"}
_FLOATS = {"price", "quantity", "mark_price", "funding_rate", "open_interest", "open_interest_value",
           "bid_price", "bid_qty", "ask_price", "ask_qty", "avg_price", "last_filled_qty", "filled_qty_cum"}
_STRINGS = {"side", "order_type", "time_in_force", "order_status"}


def clean_row(exchange: str, record: dict) -> dict:
    """The row the recorder stores for a record that row_problem() accepts."""
    row = {"timestamp_ms": record["timestamp_ms"], "exchange": exchange, "asset": record["asset"]}
    for field, source, required in _FIELDS[record["type"]]:
        row[field] = record[source] if required else record.get(source)
    return row


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _value_problem(field: str, v) -> Optional[str]:
    if field in _TIMES or field in _IDS or field == "fill_count":
        if not _int(v):
            return f"{field} is {type(v).__name__}, not an integer"
        top = INT32_MAX if field == "fill_count" else INT64_MAX     # fill_count is an int32 column
        if not (0 <= v <= top):
            return f"{field} {v} is outside 0..{top}"
        if field in _TIMES and v == 0:
            return f"{field} is 0"
        return None
    if field in _FLOATS:
        if not (_int(v) or isinstance(v, float)):
            return f"{field} is {type(v).__name__}, not a number"
        if not math.isfinite(v):
            return f"{field} is {v}"
        if field in _POSITIVE and v <= 0:
            return f"{field} {v} is not positive"
        if field in _NOT_NEGATIVE and v < 0:
            return f"{field} {v} is negative"
        return None
    if field == "buyer_maker":
        return None if isinstance(v, bool) else f"buyer_maker is {type(v).__name__}, not a bool"
    if field in _STRINGS:
        return None if isinstance(v, str) and v else f"{field} is {v!r}, not a non-empty string"
    return None


def row_problem(record) -> Optional[str]:
    """Why the recorder can't save this record, or None if it can."""
    if not isinstance(record, dict):
        return f"a {type(record).__name__}, not a record"
    rtype = record.get("type")
    if rtype not in _FIELDS:
        return f"unknown type {rtype!r}"
    asset = record.get("asset")
    if not isinstance(asset, str) or not asset:
        return f"asset is {asset!r}"
    for field, source, required in _FIELDS[rtype]:
        if source not in record:
            if required:
                return f"{rtype} without {source}"
            continue
        v = record[source]
        if v is None:
            if required and field not in _NULLABLE:
                return f"{rtype} with {source} empty"
            continue
        problem = _value_problem(field, v)
        if problem:
            return problem
    # first_update_id can be after last_update_id: OKX's counter reset (seqId below prevSeqId) is a
    # real message, whose levels are kept and whose reset the sequence check records.
    if rtype == "depth" and record["side"] not in ("bid", "ask"):
        return f"depth side {record['side']!r}"
    return None
