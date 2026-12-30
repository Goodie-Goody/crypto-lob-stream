"""arrival_us: one arrival per book message or snapshot, which never goes back (issue #59). Two
Kraken messages in one millisecond are told apart, and a clock set back reorders nothing."""
import sys
from pathlib import Path
from unittest.mock import patch

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crypto_lob_stream import LOBStreamer  # noqa: E402
from crypto_lob_stream.export import _read_hour, book_rows  # noqa: E402
from crypto_lob_stream.reconstruct import BookReconstructor  # noqa: E402
from crypto_lob_stream.schemas import DEPTH_SCHEMA, SNAPSHOT_SCHEMA  # noqa: E402


def test_both_tables_have_the_column():
    assert DEPTH_SCHEMA.field("arrival_us").type == SNAPSHOT_SCHEMA.field("arrival_us").type


def test_the_arrival_clock_never_goes_back_and_never_repeats(tmp_path):
    s = LOBStreamer(assets=["BTCUSDT"], exchange="binance", output="local", output_dir=str(tmp_path),
                    log_dir=str(tmp_path / "logs"))
    clock = iter([5_000_000_000, 5_000_000_000, 4_000_000_000, 6_000_000_000])     # ns; set back once
    with patch("crypto_lob_stream.streamer.time.time_ns", lambda: next(clock)):
        got = [s._next_arrival() for _ in range(4)]
    assert got == [5_000_000, 5_000_001, 5_000_002, 6_000_000]


def test_every_level_of_one_message_has_its_arrival(tmp_path):
    s = LOBStreamer(assets=["BTCUSDT"], exchange="binance", output="local", output_dir=str(tmp_path),
                    log_dir=str(tmp_path / "logs"))
    rec = {"type": "depth", "asset": "BTCUSDT", "timestamp_ms": 2, "exchange_ts": 1, "price": 100.0,
           "quantity": 1.0, "first_update_id": 5, "last_update_id": 6}
    for side in ("bid", "ask"):
        s._ingest("binance", s.feeds[0].exchange, {**rec, "side": side}, 77)
    s._ingest("binance", s.feeds[0].exchange, {**rec, "side": "bid"})        # without one: a new one
    a = [r["arrival_us"] for r in s._depth_buffer["binance:BTCUSDT"]]
    assert a[:2] == [77, 77] and a[2] > 77


def _kraken(arrival, price, qty):
    return {"side": "bid", "price": price, "quantity": qty, "first_update_id": 1000, "last_update_id": 1000,
            "timestamp_ms": 2000, "arrival_us": arrival}


def test_two_kraken_messages_in_one_millisecond_leave_no_ghost():
    """Depth 2, bids 100 and 99. One message adds 101 (99 falls out of the top two), the next, in
    the same millisecond with the same ids, removes 101. The book is 100 alone: read as one message,
    99 would survive as a ghost."""
    rows = [_kraken(1, 101.0, 1.0), _kraken(2, 101.0, 0.0)]
    book = BookReconstructor(max_depth=2, exchange="kraken")
    book.load_snapshot([{"side": "bid", "price": p, "quantity": 1.0} for p in (100.0, 99.0)])
    book.apply_diffs(rows)
    assert sorted(book.bids) == [100.0]
    old = BookReconstructor(max_depth=2, exchange="kraken")          # an older file, no arrival_us
    old.load_snapshot([{"side": "bid", "price": p, "quantity": 1.0} for p in (100.0, 99.0)])
    old.apply_diffs([{k: v for k, v in r.items() if k != "arrival_us"} for r in rows])
    assert sorted(old.bids) == [99.0, 100.0]                         # what #59 was about


def _depth(t, arrival, price, qty):
    return {"timestamp_ms": t, "exchange_ts": None, "side": "bid", "price": price, "quantity": qty,
            "first_update_id": None, "last_update_id": None, "arrival_us": arrival}


def test_a_clock_set_back_reorders_nothing_in_export():
    """Coinbase updates received at 900, 100, 300 ms (the clock set back after the first), and a
    snapshot received at 200 ms that arrived after the second. Applied in arrival order, the
    snapshot's quantity is replaced only by the update after it."""
    T = 1_766_000_000_000
    depth = pl.DataFrame([_depth(T + 900, (T + 900) * 1000, 50.0, 1.0),
                          _depth(T + 100, (T + 900) * 1000 + 1, 50.0, 3.0),
                          _depth(T + 300, (T + 900) * 1000 + 3, 50.0, 4.0)])
    snap = pl.DataFrame([{"timestamp_ms": T + 200, "side": "bid", "price": 50.0, "quantity": 2.0,
                          "last_update_id": None, "arrival_us": (T + 900) * 1000 + 2}])
    out = book_rows("coinbase", depth, snap)
    assert out["quantity"].to_list() == [1.0, 3.0, 2.0, 4.0]
    assert out["event_type"].to_list() == ["update", "update", "snapshot", "update"]


def test_export_takes_each_row_in_the_slice_it_arrived_in(tmp_path):
    """A row received at 00:14:59.900 by a clock set back, but arriving after one at 00:15:00.100:
    it goes in the quarter from 00:15, after that one, not in the quarter before."""
    from datetime import datetime, timezone
    q1 = datetime(2026, 12, 18, 0, 15, tzinfo=timezone.utc)
    t1 = int(q1.timestamp() * 1000)
    f = tmp_path / "2026-12-18.parquet"
    pl.DataFrame([_depth(t1 + 100, (t1 + 100) * 1000, 50.0, 1.0),
                  _depth(t1 - 100, (t1 + 100) * 1000 + 1, 50.0, 2.0)]).write_parquet(f)
    cols = ["timestamp_ms", "exchange_ts", "side", "price", "quantity", "first_update_id", "last_update_id"]
    before = _read_hour([f], q1.replace(minute=0), cols, 0.25, by_arrival=True)
    after = _read_hour([f], q1, cols, 0.25, by_arrival=True)
    assert before.height == 0
    assert book_rows("coinbase", after, pl.DataFrame())["quantity"].to_list() == [1.0, 2.0]


def test_a_saved_depth_file_carries_arrival_us(tmp_path):
    import pyarrow.parquet as pq
    from crypto_lob_stream.writers import write_local
    row = {**_depth(2, 7, 50.0, 1.0), "exchange": "coinbase", "asset": "BTC-USD", "exchange_ts": 1}
    write_local([row], DEPTH_SCHEMA, str(tmp_path), "depth", "coinbase", "BTC-USD", "2026-12-18-000000")
    f, = tmp_path.rglob("*.parquet")
    assert pq.read_table(f)["arrival_us"].to_pylist() == [7]
