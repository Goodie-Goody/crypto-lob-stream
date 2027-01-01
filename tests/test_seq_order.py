"""seq and recorder (0.16.0): the order book messages arrived in, kept apart from the receive time,
followed by the recorder, replay, compaction and export, whatever the clock did. Older files, without
seq, are read as before."""
import asyncio
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pl = pytest.importorskip("polars")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crypto_lob_stream import LOBStreamer  # noqa: E402
from crypto_lob_stream.compaction import compact  # noqa: E402
from crypto_lob_stream.export import export_series  # noqa: E402
from crypto_lob_stream.reconstruct import BookReconstructor, reconstruct  # noqa: E402
from crypto_lob_stream.schemas import DEPTH_SCHEMA, SNAPSHOT_SCHEMA  # noqa: E402
from crypto_lob_stream.sequence import UNKNOWN, UNNUMBERED, file_numbering, file_seq_range, seq_after  # noqa: E402

REC = "lob-test"
D = date(2026, 12, 19)
T = int(datetime(2026, 12, 19, tzinfo=timezone.utc).timestamp() * 1000)
M = 60_000


def _snap(base, exchange, asset, name, ts, seq, levels, uid=0):
    rows = [{"timestamp_ms": ts, "exchange": exchange, "asset": asset, "side": s, "price": p, "quantity": q,
             "last_update_id": uid, "seq": seq, "recorder": REC if seq is not None else None} for s, p, q in levels]
    out = base / "snapshots" / exchange / asset / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SNAPSHOT_SCHEMA), str(out))


def _depth(base, exchange, asset, name, rows):
    full = [{"exchange": exchange, "asset": asset, "first_update_id": r.get("uid"), "last_update_id": r.get("uid"),
             "exchange_ts": r.get("ex"), "timestamp_ms": r["ts"], "side": r.get("side", "bid"), "price": r["price"],
             "quantity": r.get("qty", 1.0), "seq": r.get("seq"),
             "recorder": (r.get("rec", REC) if r.get("seq") is not None else None)} for r in rows]
    out = base / "depth" / exchange / asset / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(full, schema=DEPTH_SCHEMA), str(out))


# ── the recorder ─────────────────────────────────────────────────────────────────────────────────

def _streamer(tmp_path, **kw):
    return LOBStreamer(assets=["BTCUSDT"], exchange="binance", output="local", output_dir=str(tmp_path / "out"),
                       log_dir=str(tmp_path / "logs"), state_dir=str(tmp_path / "state"), recorder=REC, **kw)


def test_both_tables_carry_seq_and_recorder():
    for schema in (DEPTH_SCHEMA, SNAPSHOT_SCHEMA):
        assert schema.field("seq").type == pa.int64() and schema.field("recorder").type == pa.string()


def test_every_level_of_one_message_shares_its_seq_and_the_next_message_gets_the_next(tmp_path):
    s = _streamer(tmp_path)
    rec = {"type": "depth", "asset": "BTCUSDT", "timestamp_ms": 2, "exchange_ts": 1, "price": 100.0,
           "quantity": 1.0, "first_update_id": 5, "last_update_id": 6}
    first = s._seq.next()
    for side in ("bid", "ask"):
        s._ingest("binance", s.feeds[0].exchange, {**rec, "side": side}, first)
    s._ingest("binance", s.feeds[0].exchange, {**rec, "side": "bid"})
    rows = s._depth_buffer["binance:BTCUSDT"]
    assert [r["seq"] for r in rows] == [first, first, first + 1]
    assert {r["recorder"] for r in rows} == {s.recorder} and s.recorder.startswith(f"{REC}:")


def test_numbering_survives_a_restart_after_the_clock_went_back(tmp_path):
    with patch("crypto_lob_stream.sequence.time.time_ns", lambda: 9_000_000_000_000_000):
        a = _streamer(tmp_path)
        used = [a._seq.next() for _ in range(3)]
        a._seq.close()                                          # the recorder stops
    with patch("crypto_lob_stream.sequence.time.time_ns", lambda: 1_000_000_000):
        b = _streamer(tmp_path)
        assert b._seq.next() > max(used)


def test_the_recorder_name_defaults_to_the_hostname(tmp_path):
    import socket
    s = LOBStreamer(assets=["BTCUSDT"], exchange="binance", output="local", output_dir=str(tmp_path / "o"),
                    log_dir=str(tmp_path / "logs"))
    assert s.recorder.startswith(socket.gethostname() + ":")
    assert (tmp_path / "logs" / "state").is_dir()                 # the state folder's default


def test_each_checkpoint_book_is_numbered_as_it_arrives(tmp_path):
    """Two REST books, a live message numbered after the first arrives and before the second does
    (the order fixed by events): the first book's seq is below the live message's, the second's
    above. Numbering both books once both had arrived would put the live message below both."""
    s = LOBStreamer(assets=["BTCUSDT", "ETHUSDT"], exchange="binance", output="local",
                    output_dir=str(tmp_path / "o"), log_dir=str(tmp_path / "logs"), recorder=REC)
    live = {}

    async def run():
        btc_arrived, live_numbered = asyncio.Event(), asyncio.Event()

        async def fake(exch, asset):
            if asset == "ETHUSDT":
                await live_numbered.wait()
            else:
                btc_arrived.set()
            return [{"side": "bid", "price": 1.0, "quantity": 1.0, "last_update_id": 1, "timestamp_ms": 1}]

        async def live_message():
            await btc_arrived.wait()
            live["seq"] = s._seq.next()
            live_numbered.set()
        with patch.object(s, "_get_snapshot", fake):
            await asyncio.wait_for(asyncio.gather(s._take_checkpoint(s.feeds[0]), live_message()), 10)
    asyncio.run(run())
    btc = s._checkpoint_buffer["binance:BTCUSDT"][0]["seq"]
    eth = s._checkpoint_buffer["binance:ETHUSDT"][0]["seq"]
    assert btc < live["seq"] < eth     # numbered on arrival, not all at the end


# ── replay ───────────────────────────────────────────────────────────────────────────────────────

def test_coinbase_replay_starts_after_the_snapshot_by_seq(tmp_path):
    """An update numbered before the snapshot whose exchange time is after the snapshot's receive
    time (their clocks differ) isn't applied; by the clocks alone it would be."""
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000100", 1000, 10, [("bid", 100.0, 1.0), ("ask", 101.0, 1.0)])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", [
        {"ts": 990, "ex": 1005, "seq": 9, "price": 99.0, "qty": 5.0},
        {"ts": 1010, "ex": 1012, "seq": 11, "price": 98.0, "qty": 1.0}])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert dict(bids) == {100.0: 1.0, 98.0: 1.0}


def test_without_seq_coinbase_replay_keeps_its_old_rule(tmp_path):
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000100", 1000, None, [("bid", 100.0, 1.0)])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", [{"ts": 990, "ex": 1005, "price": 99.0, "qty": 5.0}])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert dict(bids) == {100.0: 1.0, 99.0: 5.0}                    # either clock after the snapshot


def test_a_kraken_update_in_the_snapshots_millisecond_is_applied_only_if_it_arrived_after(tmp_path):
    _snap(tmp_path, "kraken", "BTC/USD", "2026-12-19-000100", 5003, 20,
          [("bid", 100.0, 1.0), ("ask", 101.0, 1.0)], uid=5000)
    _depth(tmp_path, "kraken", "BTC/USD", "2026-12-19-000200", [
        {"ts": 5002, "seq": 19, "uid": 5000, "price": 99.0, "qty": 5.0},
        {"ts": 5004, "seq": 21, "uid": 5000, "price": 98.0, "qty": 1.0}])
    bids, _ = reconstruct(str(tmp_path), "kraken", "BTC/USD").top(10)
    assert dict(bids) == {100.0: 1.0, 98.0: 1.0}


def test_depth_files_are_read_in_seq_order_when_a_clock_step_named_a_later_one_earlier(tmp_path):
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000000", 1000, 29, [("bid", 100.0, 1.0)])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000500", [{"ts": 2000, "seq": 30, "price": 98.0, "qty": 1.0}])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000400", [{"ts": 1500, "seq": 31, "price": 98.0, "qty": 7.0}])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert dict(bids)[98.0] == 7.0


def test_the_latest_snapshot_is_the_latest_by_seq(tmp_path):
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000100", 3000, 40, [("bid", 100.0, 1.0)])
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", 2500, 50, [("bid", 200.0, 1.0)])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert bids[0][0] == 200.0


def test_messages_are_told_apart_by_seq_in_a_fixed_depth_book():
    rows = [{"side": "bid", "price": 101.0, "quantity": q, "first_update_id": 9, "last_update_id": 9,
             "timestamp_ms": 2000, "seq": n, "recorder": REC} for n, q in ((1, 1.0), (2, 0.0))]
    book = BookReconstructor(max_depth=2, exchange="kraken")
    book.load_snapshot([{"side": "bid", "price": p, "quantity": 1.0} for p in (100.0, 99.0)])
    book.apply_diffs(rows)
    assert sorted(book.bids) == [100.0]                 # cut after the first message: 99 fell out


def test_two_recorders_numbers_say_nothing_about_each_other():
    assert seq_after({"seq": 5, "recorder": "a"}, {"seq": 1, "recorder": "a"}) is True
    assert seq_after({"seq": 5, "recorder": "a"}, {"seq": 1, "recorder": "b"}) is None
    assert seq_after({"seq": None}, {"seq": 1, "recorder": "a"}) is None


def test_a_file_is_placed_by_seq_only_when_one_recorder_numbered_all_of_it(tmp_path):
    _depth(tmp_path, "coinbase", "X", "a", [{"ts": 1, "seq": 3, "price": 1.0}, {"ts": 2, "seq": 8, "price": 1.0}])
    _depth(tmp_path, "coinbase", "X", "b", [{"ts": 1, "seq": 3, "price": 1.0}, {"ts": 2, "price": 1.0}])
    _depth(tmp_path, "coinbase", "X", "c", [{"ts": 1, "seq": 3, "price": 1.0}, {"ts": 2, "seq": 4, "rec": "z", "price": 1.0}])
    d = tmp_path / "depth" / "coinbase" / "X"
    assert file_seq_range(d / "a.parquet") == (REC, 3, 8)
    assert file_seq_range(d / "b.parquet") == (REC, 3, 3)       # placed by its numbered rows
    assert file_seq_range(d / "c.parquet") is None              # two recorders: not placed by seq
    assert file_numbering(d / "c.parquet") == UNKNOWN            # and not taken for a file from before seq
    _depth(tmp_path, "coinbase", "X", "old", [{"ts": 1, "price": 1.0}])
    assert file_numbering(d / "old.parquet") == UNNUMBERED


# ── compaction ───────────────────────────────────────────────────────────────────────────────────

def test_compaction_keeps_seq_order_through_a_clock_step(tmp_path):
    src = tmp_path / "src"
    _depth(src, "coinbase", "BTC-USD", "2026-12-19-000500", [{"ts": T + 5 * M, "seq": 1, "price": 1.0}])
    _depth(src, "coinbase", "BTC-USD", "2026-12-19-000400", [{"ts": T + 4 * M, "seq": 2, "price": 2.0}])   # set back
    folder = src / "depth" / "coinbase" / "BTC-USD"
    compact(str(folder), str(tmp_path / "out"), granularity="day")
    got = pq.read_table(str(tmp_path / "out" / "2026-12-19.parquet"))["seq"].to_pylist()
    assert got == [1, 2]


# ── export ───────────────────────────────────────────────────────────────────────────────────────

def _export(tmp_path, series="coinbase.BTCUSD"):
    st = export_series(tmp_path / "cap", tmp_path / "out", series, D, D)
    files = sorted((tmp_path / "out").rglob("orderbook/*/2026-12-19/*.parquet"))
    book = pl.concat([pl.read_parquet(f) for f in files]) if files else pl.DataFrame()
    return st, book


def test_export_keeps_arrival_order_when_the_clock_goes_back_across_a_quarter(tmp_path):
    """Updates 1 to 6 (their price says which): 3 is received at 00:15:00.2, then the clock goes back 2 s,
    so 4 and 5 get receive times before 00:15 and a file named earlier. By receive time they'd be
    exported as 4, 1, 2, 5, 3, 6."""
    cap, q = tmp_path / "cap", T + 15 * M
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-001458", q - 2000, 0, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-001500", [
        {"ts": q - 1000, "seq": 1, "price": 1.0}, {"ts": q - 500, "seq": 2, "price": 2.0},
        {"ts": q + 200, "seq": 3, "price": 3.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-001459", [
        {"ts": q - 1700, "seq": 4, "price": 4.0}, {"ts": q - 200, "seq": 5, "price": 5.0},
        {"ts": q + 1000, "seq": 6, "price": 6.0}])
    st, book = _export(tmp_path)
    updates = book.filter(pl.col("event_type") == "update")["price"].to_list()
    assert updates == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert book["event_type"][0] == "snapshot" and st["clock_beyond_margin"] == 0


def test_a_restart_gap_in_seq_changes_nothing(tmp_path):
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000100", T + 60_000, 7, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-000200", [
        {"ts": T + 61_000, "seq": 8, "price": 1.0}, {"ts": T + 62_000, "seq": 1_000_000_008, "price": 2.0}])
    _, book = _export(tmp_path)
    assert book.filter(pl.col("event_type") == "update")["price"].to_list() == [1.0, 2.0]


def test_older_rows_come_first_by_receive_time_then_numbered_rows_by_seq(tmp_path):
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000100", T + 60_000, None, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-000200", [        # the recorder upgraded at 00:01:30
        {"ts": T + 62_000, "price": 2.0}, {"ts": T + 61_000, "price": 1.0},
        {"ts": T + 95_000, "seq": 1, "price": 3.0}, {"ts": T + 91_000, "seq": 2, "price": 4.0}])   # set back
    _, book = _export(tmp_path)
    assert book.filter(pl.col("event_type") == "update")["price"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_rows_beyond_the_clock_margin_are_counted_not_silently_dropped(tmp_path):
    """Message 3 was received after 1 and 2, but the clock had gone back 2 hours: its file is named
    22:00 the day before, outside the day's read."""
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000500", T + 5 * M, 0, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-000600", [
        {"ts": T + 6 * M, "seq": 1, "price": 1.0}, {"ts": T + 6 * M + 1, "seq": 2, "price": 2.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-18-220000", [{"ts": T - 2 * 60 * M, "seq": 3, "price": 3.0}])
    st, _ = _export(tmp_path)
    assert st["clock_beyond_margin"] == 1


def test_kraken_export_cuts_the_book_per_message_by_seq(tmp_path):
    """A 25-level book (the depth is told from the snapshot). Two messages in one millisecond with the
    same ids: the first adds 101, so 76 falls out (a quantity-0 row is added for it); the second removes
    101. Read as one message, nothing would be cut."""
    cap = tmp_path / "cap"
    bids = [("bid", 100.0 - i, 1.0) for i in range(25)]
    _snap(cap, "kraken", "BTC/USD", "2026-12-19-000000", T + 1000, 1, bids + [("ask", 200.0, 1.0)], uid=T)
    _depth(cap, "kraken", "BTC/USD", "2026-12-19-000100", [
        {"ts": T + 2000, "seq": 2, "uid": T + 1500, "price": 101.0, "qty": 1.0},
        {"ts": T + 2000, "seq": 3, "uid": T + 1500, "price": 101.0, "qty": 0.0}])
    _, book = _export(tmp_path, "kraken.BTCUSD")
    up = book.filter(pl.col("event_type") == "update").select("price", "quantity").rows()
    assert (76.0, 0.0) in up                              # 76 cut after the first message


# ── the design review's second round (1 Jan 2027) ──────────────────────────────────────────────────

def test_two_recorders_snapshots_are_chosen_by_receive_time_not_by_name(tmp_path):
    """z's snapshot has the higher seq but was received earlier: the numbers can't be compared, so the
    newer one by receive time wins, and the fall-back is warned about."""
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000100", 1000, 90, [("bid", 100.0, 1.0)])
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", 2000, 5, [("bid", 200.0, 1.0)])
    f = tmp_path / "snapshots" / "coinbase" / "BTC-USD" / "2026-12-19-000100.parquet"
    t = pq.read_table(str(f)).to_pylist()
    pq.write_table(pa.Table.from_pylist([r | {"recorder": "z"} for r in t], schema=SNAPSHOT_SCHEMA), str(f))
    with pytest.warns(UserWarning, match="numbered by 2 recorders"):
        bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert bids[0][0] == 200.0


def test_a_compacted_file_partly_numbered_still_holds_the_newest_snapshot(tmp_path):
    """The day the recorder was upgraded, compacted: an unnumbered snapshot, then one numbered 60. A
    flush file holds one numbered 50. The newest is the compacted file's."""
    d = tmp_path / "snapshots" / "coinbase" / "BTC-USD"
    d.mkdir(parents=True)
    row = {"exchange": "coinbase", "asset": "BTC-USD", "side": "bid", "quantity": 1.0, "last_update_id": 0}
    pq.write_table(pa.Table.from_pylist([row | {"timestamp_ms": 100, "price": 1.0, "seq": None, "recorder": None},
                                         row | {"timestamp_ms": 200, "price": 60.0, "seq": 60, "recorder": REC}],
                                        schema=SNAPSHOT_SCHEMA), str(d / "2026-12-19.parquet"))
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-230000", 300, 50, [("bid", 50.0, 1.0)])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD").top(10)
    assert bids[0][0] == 60.0


def test_the_time_cut_holds_across_files_after_a_clock_step(tmp_path):
    """Cut at 1500: the second file was all received after it, the third, numbered after both, has a
    receive time of 1200 from a clock set back. It is after the cut too."""
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000000", 900, 1, [("bid", 100.0, 1.0)])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000100", [{"ts": 1000, "seq": 2, "price": 98.0}])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", [{"ts": 2000, "seq": 3, "price": 97.0}])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000300", [{"ts": 1200, "seq": 4, "price": 96.0}])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD", until_ms=1500).top(10)
    assert dict(bids) == {100.0: 1.0, 98.0: 1.0}


def test_a_kraken_file_whose_ids_look_old_is_read_if_its_seq_is_newer(tmp_path):
    """Kraken sent no time, so the id is our clock's, set back below the snapshot's: the file's seq says
    the update came after the snapshot."""
    _snap(tmp_path, "kraken", "BTC/USD", "2026-12-19-000100", 5003, 20, [("bid", 100.0, 1.0), ("ask", 101.0, 1.0)], uid=5000)
    _depth(tmp_path, "kraken", "BTC/USD", "2026-12-19-000200", [{"ts": 4990, "seq": 21, "uid": 4990, "price": 98.0}])
    bids, _ = reconstruct(str(tmp_path), "kraken", "BTC/USD").top(10)
    assert dict(bids) == {100.0: 1.0, 98.0: 1.0}


def test_a_checkpoints_seq_does_not_decide_the_replay_start(tmp_path):
    """A checkpoint comes over another connection: an update numbered just before it is still applied
    when either clock puts it after the checkpoint, as for rows without seq."""
    start = [{"timestamp_ms": 1000, "side": "bid", "price": 100.0, "quantity": 1.0, "last_update_id": 0,
              "seq": 10, "recorder": REC}]
    _snap(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000000", 500, 1, [("bid", 1.0, 1.0)])
    _depth(tmp_path, "coinbase", "BTC-USD", "2026-12-19-000200", [{"ts": 1010, "ex": 1008, "seq": 9, "price": 98.0}])
    bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD", _start=start).top(10)
    assert 98.0 in dict(bids)


def test_export_keeps_two_recorders_numbers_apart(tmp_path):
    """Recorder A numbered 1, 2 and 3 at 00:29, 00:32 and 00:47, in three quarters; recorder B numbered 2
    too, at 00:05, and left a row without seq at 00:20. Taken by number alone, B's 2 hides A's, which then
    falls in no quarter's range. B's rows go by receive time, A's each in its own quarter."""
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000100", T + 60_000, None, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-002100", [{"ts": T + 20 * M, "price": 20.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-003400", [{"ts": T + 5 * M, "seq": 2, "rec": "B", "price": 5.0},
                                                             {"ts": T + 29 * M, "seq": 1, "price": 29.0},
                                                             {"ts": T + 32 * M, "seq": 2, "price": 32.0},
                                                             {"ts": T + 47 * M, "seq": 3, "price": 47.0}])
    _, book = _export(tmp_path)
    assert book.filter(pl.col("event_type") == "update")["price"].to_list() == [5.0, 20.0, 29.0, 32.0, 47.0]


def test_an_ordinary_two_day_export_reports_nothing_missed(tmp_path):
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000500", T + 5 * M, 0, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-001000", [{"ts": T + 10 * M, "seq": 1, "price": 1.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-20-001000", [{"ts": T + 24 * 60 * M + 10 * M, "seq": 2, "price": 2.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-20-011000", [{"ts": T + 25 * 60 * M + 10 * M, "seq": 3, "price": 3.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-20-120000", [{"ts": T + 36 * 60 * M, "seq": 4, "price": 4.0}])
    st = export_series(cap, tmp_path / "out", "coinbase.BTCUSD", D, date(2026, 12, 20))
    assert st["clock_beyond_margin"] == 0



def test_a_second_recorder_on_the_same_state_folder_is_refused_when_it_starts(tmp_path):
    a, b = _streamer(tmp_path), _streamer(tmp_path)         # made, not run: nothing is held yet
    a._seq.hold()
    with pytest.raises(RuntimeError, match="another recorder is using"):
        asyncio.run(b._stream())
    a._seq.close()



def _recorder(path, rec):
    """Give every numbered row of a file another recorder."""
    t = pq.read_table(str(path))
    rows = [r | {"recorder": rec} if r["seq"] is not None else r for r in t.to_pylist()]
    pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), str(path))


def test_compaction_orders_two_recorders_files_by_receive_time_not_by_name(tmp_path):
    """z recorded first, then the recorder was renamed a. By name a would go first."""
    src = tmp_path / "src"
    _depth(src, "coinbase", "BTC-USD", "2026-12-19-000100", [{"ts": T + M, "seq": 90, "rec": "z", "price": 1.0}])
    _depth(src, "coinbase", "BTC-USD", "2026-12-19-000200", [{"ts": T + 2 * M, "seq": 5, "rec": "a", "price": 2.0}])
    compact(str(src / "depth" / "coinbase" / "BTC-USD"), str(tmp_path / "out"), granularity="day")
    assert pq.read_table(str(tmp_path / "out" / "2026-12-19.parquet"))["price"].to_pylist() == [1.0, 2.0]


def _day(folder, name, rows):
    full = [{"exchange": "coinbase", "asset": "BTC-USD", "first_update_id": None, "last_update_id": None,
             "exchange_ts": None, "timestamp_ms": ts, "side": "bid", "price": p, "quantity": 1.0, "seq": n,
             "recorder": rec} for ts, n, rec, p in rows]
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(full, schema=DEPTH_SCHEMA), str(folder / f"{name}.parquet"))


def test_month_compaction_keeps_a_day_numbered_by_two_recorders_after_the_day_before(tmp_path):
    """19 Dec recorded by a alone; on 20 Dec a, then b after a restart. The 20th, numbered by two
    recorders, isn't a file from before seq: it goes after the 19th."""
    src = tmp_path / "days"
    _day(src, "2026-12-19", [(T + M, 1, "a", 19.0)])
    _day(src, "2026-12-20", [(T + 1440 * M, 2, "a", 20.0), (T + 1441 * M, 1, "b", 20.5)])
    compact(str(src), str(tmp_path / "out"), granularity="month")
    assert pq.read_table(str(tmp_path / "out" / "2026-12.parquet"))["price"].to_pylist() == [19.0, 20.0, 20.5]


def test_a_late_file_goes_before_a_row_group_numbered_by_two_recorders_by_receive_time(tmp_path):
    """The month holds the 20th (a and b in one row group), whose day file is gone. The 19th's file
    comes late: received earlier, it goes first."""
    src, out = tmp_path / "days", tmp_path / "out"
    _day(src, "2026-12-20", [(T + 1440 * M, 2, "a", 20.0), (T + 1441 * M, 1, "b", 20.5)])
    compact(str(src), str(out), granularity="month")
    (src / "2026-12-20.parquet").unlink()
    _day(src, "2026-12-19", [(T + M, 1, "a", 19.0)])
    compact(str(src), str(out), granularity="month")
    assert pq.read_table(str(out / "2026-12.parquet"))["price"].to_pylist() == [19.0, 20.0, 20.5]


def test_a_snapshot_file_numbered_by_two_recorders_is_not_taken_for_an_old_one(tmp_path):
    """The 19th's file, a's alone; the 20th's, a's snapshot then b's after a restart. The newest
    snapshot is b's, in the 20th's file, not the 19th's."""
    d = tmp_path / "snapshots" / "coinbase" / "BTC-USD"
    d.mkdir(parents=True)
    row = {"exchange": "coinbase", "asset": "BTC-USD", "side": "bid", "quantity": 1.0, "last_update_id": 0}
    pq.write_table(pa.Table.from_pylist([row | {"timestamp_ms": 1000, "price": 100.0, "seq": 10, "recorder": "a"}],
                                        schema=SNAPSHOT_SCHEMA), str(d / "2026-12-19.parquet"))
    pq.write_table(pa.Table.from_pylist([row | {"timestamp_ms": 2000, "price": 150.0, "seq": 11, "recorder": "a"},
                                         row | {"timestamp_ms": 3000, "price": 200.0, "seq": 1, "recorder": "b"}],
                                        schema=SNAPSHOT_SCHEMA), str(d / "2026-12-20.parquet"))
    with pytest.warns(UserWarning, match="more than one or unknown"):
        bids, _ = reconstruct(str(tmp_path), "coinbase", "BTC-USD", until_ms=5000).top(10)
    assert bids[0][0] == 200.0


def test_export_orders_a_quarter_with_another_recorders_rows_by_receive_time(tmp_path):
    """a: a snapshot and two updates; b (after a restart): a later snapshot, in the same quarter. a is
    the recorder ordered by seq, with more messages; b's snapshot must still come after a's rows,
    so the book ends as b's."""
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000100", T + M, 1, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-000300", [
        {"ts": T + 2 * M, "seq": 2, "price": 1.0}, {"ts": T + 3 * M, "seq": 3, "price": 2.0}])
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-001000", T + 10 * M, 1, [("bid", 70.0, 1.0)])
    _recorder(cap / "snapshots" / "coinbase" / "BTC-USD" / "2026-12-19-001000.parquet", "b")
    st, book = _export(tmp_path)
    got = list(zip(book["event_type"].to_list(), book["price"].to_list(), strict=True))
    assert got[-1] == ("snapshot", 70.0) and got.index(("snapshot", 50.0)) < got.index(("update", 1.0))
    assert st["slices_by_receive_time"] >= 1


def test_a_reservation_asks_macos_for_a_full_sync(tmp_path, monkeypatch):
    import fcntl

    from crypto_lob_stream import sequence
    asked = []
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    monkeypatch.setattr(fcntl, "fcntl", lambda fd, op, *a: asked.append(op))
    sequence._write_synced(tmp_path / "x", "1\n")
    assert asked == [51, 51]                              # the file, then its folder



def test_a_clock_set_back_days_still_has_its_missed_messages_counted(tmp_path):
    """Message 3 came after 1 and 2, but the clock had been reset to 16 December: its file is named
    three days before the export, far outside the day's read. It is counted, once."""
    cap = tmp_path / "cap"
    _snap(cap, "coinbase", "BTC-USD", "2026-12-19-000500", T + 5 * M, 0, [("bid", 50.0, 1.0)])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-19-000600", [
        {"ts": T + 6 * M, "seq": 1, "price": 1.0}, {"ts": T + 6 * M + 1, "seq": 2, "price": 2.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-16-120000", [{"ts": T - 3 * 1440 * M + 720 * M, "seq": 3, "price": 3.0}])
    _depth(cap, "coinbase", "BTC-USD", "2026-12-15-120000", [{"ts": T - 4 * 1440 * M, "seq": 0, "price": 0.5}])  # older
    st, _ = _export(tmp_path)
    assert st["clock_beyond_margin"] == 1
