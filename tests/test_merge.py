"""crypto_lob_stream.merge: two recordings of one series, each with its own gaps, merged so every
message is there once. Proven the way a merge can be proven before real overlaps exist: one
recording is split into two copies with different stretches cut out, the second on a clock that
runs behind, and the merge must give the original back."""
from datetime import date, datetime, timezone

import pytest

pl = pytest.importorskip("polars")
from crypto_lob_stream.merge import chain_breaks, clock_offset_ms, merge_series  # noqa: E402

DAY = date(2026, 12, 18)
T0 = int(datetime(2026, 12, 18, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
OFFSET = 37                       # the second machine's clock is 37 ms behind


def _original(minutes=60, every_ms=100):
    """Binance spot messages, one every 100 ms: ids U..u chained (U = previous u + 1), a bid and an ask
    each; a trade every second; one snapshot at the start."""
    depth, trades, u = [], [], 1000
    for k in range(minutes * 60_000 // every_ms):
        t = T0 + k * every_ms
        first, last = u + 1, u + 3
        u = last
        for side, px in (("bid", 100.0 - (k % 5) * 0.1), ("ask", 100.1 + (k % 5) * 0.1)):
            depth.append({"timestamp_ms": t, "exchange_ts": t - 5, "side": side, "price": px,
                          "quantity": 1.0 + k % 3, "first_update_id": first, "last_update_id": last})
        if k % 10 == 0:
            trades.append({"timestamp_ms": t + 1, "exchange_ts": t - 4, "price": 100.05, "quantity": 0.1,
                           "buyer_maker": k % 20 == 0, "trade_id": 50_000 + k // 10, "fill_count": None})
    snaps = [{"timestamp_ms": T0 - 50, "side": s, "price": p, "quantity": 2.0, "last_update_id": 1000}
             for s, p in (("bid", 99.9), ("ask", 100.2))]
    return pl.DataFrame(depth), pl.DataFrame(snaps), pl.DataFrame(trades)


def _cut(df, gaps):
    keep = pl.lit(True)
    for a, b in gaps:
        keep = keep & ~((pl.col("timestamp_ms") >= T0 + a * 60_000) & (pl.col("timestamp_ms") < T0 + b * 60_000))
    return df.filter(keep)


def _write(root, table, df, daily=True):
    """One file a day (as on Hugging Face), or flush files every 10 minutes (as on the server)."""
    folder = root / table / "binance" / "BTCUSDT"
    folder.mkdir(parents=True, exist_ok=True)
    if daily:
        df.write_parquet(folder / f"{DAY}.parquet")
        return
    for k, part in df.with_columns((pl.col("timestamp_ms") // 600_000).alias("_f")).group_by("_f", maintain_order=True):
        end = datetime.fromtimestamp((k[0] + 1) * 600, timezone.utc)
        part.drop("_f").write_parquet(folder / f"{end:%Y-%m-%d-%H%M%S}.parquet")


def _record(root, depth, snaps, trades, gaps, shift=0, jitter=False, daily=True):
    """A recording of the original with `gaps` (minutes) lost, its clock `shift` ms behind."""
    def clock(df):
        ts = pl.col("timestamp_ms") - shift
        if jitter:                                     # a few ms of network noise, different per message
            ts = ts + (pl.col("timestamp_ms") // 100 % 7) - 3
        return df.with_columns(ts.alias("timestamp_ms"))
    for table, df in (("depth", depth), ("snapshots", snaps), ("trades", trades)):
        cut = _cut(df, gaps)
        if cut.height:
            _write(root, table, clock(cut), daily)


def _read(dest, table):
    return pl.read_parquet(dest / table / "binance" / "BTCUSDT" / f"{DAY}.parquet")


@pytest.fixture
def split(tmp_path):
    depth, snaps, trades = _original()
    _record(tmp_path / "main", depth, snaps, trades, gaps=[(10, 12)])                       # main loses 10:00-12:00
    _record(tmp_path / "second", depth, snaps, trades, gaps=[(40, 41)], shift=OFFSET, jitter=True, daily=False)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    return depth, trades, stats, tmp_path / "merged"


def test_the_merge_gives_back_every_message_once(split):
    depth, _, stats, dest = split
    merged = _read(dest, "depth")
    key = ["last_update_id", "side", "price", "quantity"]
    assert merged.select(key).sort(key).equals(depth.select(key).sort(key))     # every row, once
    assert stats["messages_second"] == 2 * 60 * 10                               # two minutes at ten a second


def test_the_main_recording_is_kept_as_it_was_and_the_rest_is_marked(split):
    depth, _, _, dest = split
    merged = _read(dest, "depth")
    main_rows = merged.filter(pl.col("source") == "main")
    assert main_rows.select("last_update_id", "timestamp_ms").equals(
        _cut(depth, [(10, 12)]).select("last_update_id", "timestamp_ms"))         # untouched, in order
    filled = merged.filter(pl.col("source") == "second")
    assert filled["timestamp_ms"].min() >= T0 + 10 * 60_000 - 100
    assert filled["timestamp_ms"].max() < T0 + 12 * 60_000 + 100


def test_the_clock_offset_is_measured_and_undone(split):
    depth, _, stats, dest = split
    assert stats["clock_offset_ms"] == OFFSET
    filled = _read(dest, "depth").filter(pl.col("source") == "second")
    truth = depth.filter(pl.col("last_update_id").is_in(filled["last_update_id"].implode()))
    gap = filled.join(truth, on=["last_update_id", "side"], suffix="_true").select(
        (pl.col("timestamp_ms") - pl.col("timestamp_ms_true")).abs().max()).item()
    assert gap <= 3                                                               # only the network noise is left


def test_receive_time_order_is_update_id_order(split):
    """The export sorts most venues by receive time: after the merge that must be the ids' order too."""
    merged = _read(split[3], "depth")
    assert merged["timestamp_ms"].is_sorted()
    assert merged["last_update_id"].is_sorted()


def test_the_chain_break_the_second_recording_filled_is_gone(split):
    _, _, stats, _ = split
    assert stats["breaks_main"] == 1 and stats["breaks_merged"] == 0


def test_a_stretch_both_recordings_lost_stays_a_break(tmp_path):
    depth, snaps, trades = _original()
    _record(tmp_path / "main", depth, snaps, trades, gaps=[(10, 12)])
    _record(tmp_path / "second", depth, snaps, trades, gaps=[(11, 13)], shift=OFFSET)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert stats["breaks_merged"] == 1                                            # 11:00-12:00 is in neither


def test_trades_are_matched_by_trade_id(split):
    _, trades, stats, dest = split
    merged = _read(dest, "trades")
    assert merged["trade_id"].sort().equals(trades["trade_id"].sort())
    assert merged["trade_id"].is_unique().all() and stats["trades_second"] == 2 * 60


def test_a_second_snapshot_is_taken_only_where_the_main_recording_is_silent(tmp_path):
    depth, snaps, trades = _original()
    inside_gap = T0 + 11 * 60_000                       # where main has nothing for two minutes
    busy = T0 + 30 * 60_000                             # where main is recording
    extra = pl.DataFrame([{"timestamp_ms": t, "side": "bid", "price": 99.0, "quantity": 1.0, "last_update_id": i}
                          for t, i in ((inside_gap, 7), (busy, 8))])
    _record(tmp_path / "main", depth, snaps, trades, gaps=[(10, 12)])
    _record(tmp_path / "second", depth, pl.concat([snaps, extra]), trades, gaps=[(40, 41)])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "snapshots")
    assert stats["snapshots_second"] == 1
    assert set(got.filter(pl.col("source") == "second")["last_update_id"]) == {7}


def test_the_export_reads_the_merged_day(split, tmp_path):
    from crypto_lob_stream.export import export_series
    export_series(split[3], tmp_path / "export", "binance.BTCUSDT", DAY, DAY)
    ob = pl.read_parquet(tmp_path / "export" / "raw" / "binance_spot" / "orderbook" / "BTCUSDT" / f"{DAY}" / "01.parquet")
    assert ob.filter(pl.col("event_type") == "update")["final_update_id"].n_unique() == 36_000   # every message


def test_venues_without_ids_are_refused():
    with pytest.raises(ValueError, match="no sequence ids"):
        merge_series("a", "b", "c", "kraken.BTCUSD", DAY)


def test_no_shared_messages_means_no_offset():
    a = pl.DataFrame({"timestamp_ms": [1, 2], "last_update_id": [1, 2]})
    b = pl.DataFrame({"timestamp_ms": [5], "last_update_id": [9]})
    assert clock_offset_ms(a, b) is None and clock_offset_ms(a, a.head(0)) is None


@pytest.mark.parametrize("venue,ids,breaks", [
    ("binance", [(1, 3), (4, 6), (8, 9)], 1),            # U = previous u + 1
    ("binance_futures", [(0, 3), (3, 6), (7, 9)], 1),    # pu = previous u
    ("okx", [(0, 3), (3, 6), (6, 9)], 0),                # prevSeqId = previous seqId
])
def test_chain_breaks_follow_each_venues_rule(venue, ids, breaks):
    df = pl.DataFrame({"first_update_id": [a for a, _ in ids], "last_update_id": [b for _, b in ids]})
    assert chain_breaks(df, venue) == breaks


def test_a_delay_spike_in_the_second_recording_still_keeps_the_ids_order(tmp_path):
    """The second machine's delay is steady, except 250 ms more while it fills the main recording's gap
    (a busy network). The median offset can't undo that, so the filled messages would land after the
    main recording's next ones: they are kept between them, and the ids' order holds."""
    depth, snaps, trades = _original()
    _record(tmp_path / "main", depth, snaps, trades, gaps=[(10, 12)])
    spike = ((pl.col("timestamp_ms") >= T0 + 10 * 60_000) & (pl.col("timestamp_ms") < T0 + 12 * 60_000)).cast(pl.Int64) * 250
    late = [df.with_columns((pl.col("timestamp_ms") + spike).alias("timestamp_ms")) for df in (depth, snaps, trades)]
    _record(tmp_path / "second", *late, gaps=[(40, 41)], shift=OFFSET)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    merged = _read(tmp_path / "merged", "depth")
    assert merged["last_update_id"].is_sorted()
    assert merged["timestamp_ms"].is_sorted()                   # so the export's receive-time sort keeps it
    first_after = merged.filter((pl.col("source") == "main") & (pl.col("timestamp_ms") >= T0 + 12 * 60_000))
    assert merged.filter(pl.col("source") == "second")["timestamp_ms"].max() <= first_after["timestamp_ms"].min()


def test_rows_in_both_a_flush_file_and_the_days_file_count_once(tmp_path):
    """Around the nightly upload a server can hold an hour's rows in its flush files and in the day's file."""
    depth, snaps, trades = _original(minutes=20)
    _record(tmp_path / "main", depth, snaps, trades, gaps=[], daily=True)
    _record(tmp_path / "main", depth, snaps, trades, gaps=[], daily=False)        # the same rows again
    _record(tmp_path / "second", depth, snaps, trades, gaps=[])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert _read(tmp_path / "merged", "depth").height == depth.height
    assert _read(tmp_path / "merged", "trades").height == trades.height and stats["messages_second"] == 0
