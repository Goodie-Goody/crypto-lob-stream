"""crypto_lob_stream.merge: two recordings of one series, each with its own gaps, merged so every
message is there once. Proven the way a merge can be proven before real overlaps exist: one
recording is split into two copies with different stretches cut out, the second on a clock that
runs behind, and the merge must give the original back."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
from crypto_lob_stream.merge import chain_breaks, clock_offset_ms, merge_days, merge_series  # noqa: E402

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



# ── Coinbase and Kraken: no ids, so rows are matched by what they say ─────────────────────────────────

def _kraken_original(minutes=30):
    """Kraken-style messages: last_update_id = first_update_id = the exchange's time in ms. Every
    second, two messages carry the same exchange ms and arrive 1 ms apart; every tenth second the
    second of them repeats a row of the first (the same level set twice)."""
    depth, trades = [], []
    for k in range(minutes * 60 * 10):                      # ten a second
        t = T0 + k * 100
        ex = t - 20 if k % 10 else t - 21                   # k % 10 == 1 shares the exchange ms of k % 10 == 0
        if k % 10 == 1:
            ex = depth[-1]["exchange_ts"]
        rows = [("bid", 100.0 - (k % 5) * 0.1, 1.0 + k % 3), ("ask", 100.1 + (k % 4) * 0.1, 2.0 + k % 2)]
        if k % 100 == 1:
            rows[0] = (depth[-2]["side"], depth[-2]["price"], depth[-2]["quantity"])     # a repeat
        for side, px, q in rows:
            depth.append({"timestamp_ms": t + (1 if k % 10 == 1 else 0) - (k % 10 == 1) * 99, "exchange_ts": ex,
                          "side": side, "price": px, "quantity": q, "first_update_id": ex, "last_update_id": ex})
        if k % 10 == 0:
            trades.append({"timestamp_ms": t + 2, "exchange_ts": t - 19, "price": 100.05, "quantity": 0.1,
                           "buyer_maker": k % 20 == 0, "trade_id": 7_000 + k // 10, "fill_count": None})
    snaps = [{"timestamp_ms": T0 - 50, "side": s, "price": p, "quantity": 2.0, "last_update_id": T0 - 60}
             for s, p in (("bid", 99.9), ("ask", 100.2))]
    return (pl.DataFrame(depth).sort("timestamp_ms", maintain_order=True), pl.DataFrame(snaps),
            pl.DataFrame(trades))


def _kraken_record(root, depth, snaps, trades, gaps, shift=0, jitter=False, where=("kraken", "BTC", "USD")):
    for table, df in (("depth", depth), ("snapshots", snaps), ("trades", trades)):
        cut = _cut(df, gaps)
        if not cut.height:
            continue
        ts = pl.col("timestamp_ms") - shift
        if jitter:                                           # noise per row: one message can split across ms
            ts = ts + pl.int_range(pl.len()) % 3 - 1
        folder = root.joinpath(table, *where)
        folder.mkdir(parents=True, exist_ok=True)
        cut.with_columns(ts.alias("timestamp_ms")).write_parquet(folder / f"{DAY}.parquet")


def _kraken_read(dest, table):
    return pl.read_parquet(dest / table / "kraken" / "BTC" / "USD" / f"{DAY}.parquet")


KEY = ["last_update_id", "side", "price", "quantity"]


@pytest.fixture
def kraken_split(tmp_path):
    depth, snaps, trades = _kraken_original()
    _kraken_record(tmp_path / "main", depth, snaps, trades, gaps=[(10, 12)])
    _kraken_record(tmp_path / "second", depth, snaps, trades, gaps=[(20, 21)], shift=OFFSET, jitter=True)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    return depth, trades, stats, tmp_path / "merged"


def test_kraken_the_merge_gives_back_every_row_once(kraken_split):
    depth, _, stats, dest = kraken_split
    merged = _kraken_read(dest, "depth")
    assert merged.select(KEY).sort(KEY).equals(depth.select(KEY).sort(KEY))     # repeats kept, nothing doubled
    gap = depth.filter((pl.col("timestamp_ms") >= T0 + 10 * 60_000) & (pl.col("timestamp_ms") < T0 + 12 * 60_000))
    assert merged.filter(pl.col("source") == "second").height == gap.height
    assert stats["breaks_main"] is None and stats["breaks_merged"] is None      # no chain to break


def test_kraken_the_main_recording_is_kept_and_the_clock_put_right(kraken_split):
    depth, _, stats, dest = kraken_split
    merged = _kraken_read(dest, "depth")
    assert stats["clock_offset_ms"] == OFFSET
    main = merged.filter(pl.col("source") == "main")
    assert main.select(KEY).sort(KEY).equals(_cut(depth, [(10, 12)]).select(KEY).sort(KEY))
    assert merged["last_update_id"].is_sorted() and merged["timestamp_ms"].is_sorted()
    filled = merged.filter(pl.col("source") == "second").select(KEY + ["timestamp_ms"])
    truth = depth.select(KEY + ["timestamp_ms"]).unique(KEY, keep="first")
    off = filled.join(truth, on=KEY, suffix="_true").select(
        (pl.col("timestamp_ms") - pl.col("timestamp_ms_true")).abs().max()).item()
    assert off <= 3                                                              # put on main's clock, noise left


def test_kraken_the_silence_the_second_recording_filled_is_gone(kraken_split):
    _, _, stats, _ = kraken_split
    assert stats["silences_main"] == 1 and stats["silences_merged"] == 0


def test_kraken_trades_are_matched_by_trade_id(kraken_split):
    _, trades, stats, dest = kraken_split
    merged = _kraken_read(dest, "trades")
    assert merged["trade_id"].sort().equals(trades["trade_id"].sort()) and stats["trades_second"] == 2 * 60


def test_a_row_without_an_exchange_time_is_left_out_and_counted(tmp_path):
    """Its id would be the second machine's own clock, which can't be matched to anything."""
    depth, snaps, trades = _kraken_original(minutes=5)
    _kraken_record(tmp_path / "main", depth, snaps, trades, gaps=[(1, 2)])
    bad = (pl.col("timestamp_ms") >= T0 + 60_000) & (pl.col("timestamp_ms") < T0 + 61_000)   # 1 s of it
    second = depth.with_columns(pl.when(bad).then(None).otherwise(pl.col("exchange_ts")).alias("exchange_ts"))
    _kraken_record(tmp_path / "second", second, snaps, trades, gaps=[])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    assert stats["rows_second_without_time"] == depth.filter(bad).height
    assert _kraken_read(tmp_path / "merged", "depth").height == depth.height - depth.filter(bad).height


def test_a_merged_kraken_day_exports(kraken_split):
    from crypto_lob_stream.export import export_series
    depth, _, _, dest = kraken_split
    export_series(dest, dest / "out", "kraken.BTCUSD", DAY, DAY)
    ob = pl.read_parquet(dest / "out" / "raw" / "kraken" / "orderbook" / "BTCUSD" / f"{DAY}" / "01.parquet")
    assert ob.filter(pl.col("event_type") == "update").height == depth.height


def test_a_repeat_the_main_recording_lost_comes_back_once(tmp_path):
    """The same level set to the same size twice in one exchange ms, and the main recording lost only
    the second message: the second recording's second copy is the one it lacks, so it is added; the
    first copy, which main has, is not."""
    depth, snaps, trades = _kraken_original(minutes=5)
    repeat_ms = T0 + 101 * 100 - 98                            # receive time of message k = 101, the repeat
    _kraken_record(tmp_path / "main", depth.filter(pl.col("timestamp_ms") != repeat_ms), snaps, trades, gaps=[])
    _kraken_record(tmp_path / "second", depth, snaps, trades, gaps=[], shift=OFFSET)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    merged = _kraken_read(tmp_path / "merged", "depth")
    assert merged.select(KEY).sort(KEY).equals(depth.select(KEY).sort(KEY))
    assert stats["messages_second"] == 1



def test_coinbase_merges_the_same_way(tmp_path):
    depth, snaps, trades = _kraken_original(minutes=10)
    cb = ("coinbase", "BTC-USD")
    _kraken_record(tmp_path / "main", depth, snaps, trades, gaps=[(3, 4)], where=cb)
    _kraken_record(tmp_path / "second", depth, snaps, trades, gaps=[(6, 7)], shift=OFFSET, jitter=True, where=cb)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "coinbase.BTCUSD", DAY)
    merged = pl.read_parquet(tmp_path / "merged" / "depth" / "coinbase" / "BTC-USD" / f"{DAY}.parquet")
    assert merged.select(KEY).sort(KEY).equals(depth.select(KEY).sort(KEY))
    assert stats["clock_offset_ms"] == OFFSET and stats["silences_merged"] == 0


# ── perpetuals: funding, settlements, liquidations, open interest ─────────────────────────────────────

def _perp_original(minutes=60):
    secs = minutes * 60
    funding = pl.DataFrame({"timestamp_ms": [T0 + i * 1000 + 3 for i in range(secs)],
                            "exchange_ts": [T0 + i * 1000 for i in range(secs)],
                            "exchange": "binance_futures", "asset": "BTCUSDT",
                            "mark_price": [100.0 + (i % 50) * 0.01 for i in range(secs)],
                            "funding_rate": [1e-4] * secs, "next_funding_ms": [T0 + 7 * 3_600_000] * secs})
    liq_t = [T0 + m * 60_000 + 500 for m in range(minutes)]
    liqs = pl.DataFrame({"timestamp_ms": [t + 4 for t in liq_t], "exchange_ts": liq_t,
                         "exchange": "binance_futures", "asset": "BTCUSDT",
                         "side": ["sell" if m % 2 else "buy" for m in range(minutes)],
                         "price": [100.0 + m for m in range(minutes)], "quantity": [1.0] * minutes})
    again = liqs.filter(pl.col("price") == 111.0).with_columns(pl.col("timestamp_ms") + 7)
    liqs = pl.concat([liqs, again]).sort("timestamp_ms")                   # the same liquidation sent twice, 7 ms apart
    settle = pl.DataFrame({"timestamp_ms": [T0 + 30 * 60_000], "exchange_ts": [T0 - 3_600_000],
                           "exchange": "binance_futures", "asset": "BTCUSDT",
                           "funding_rate": [9e-5], "mark_price": [100.0]})
    return funding, liqs, settle


def _polls(minutes, every_s, start_s):
    """One machine's open-interest polls: its own times, the exchange's time of each answer."""
    t = [T0 + (start_s + k * every_s) * 1000 for k in range(minutes * 60 // every_s)]
    return pl.DataFrame({"timestamp_ms": [x + 40 for x in t], "exchange_ts": t, "exchange": "binance_futures",
                         "asset": "BTCUSDT", "open_interest": [5_000.0 + (x // 1000) % 9 for x in t],
                         "open_interest_value": [5e5] * len(t)})


def _perp_record(root, tables, gaps, shift=0):
    for table, df in tables.items():
        cut = _cut(df, gaps).with_columns(pl.col("timestamp_ms") - shift)
        folder = root / table / "binance_futures" / "BTCUSDT"
        folder.mkdir(parents=True, exist_ok=True)
        cut.write_parquet(folder / f"{DAY}.parquet")


@pytest.fixture
def perp_split(tmp_path):
    funding, liqs, settle = _perp_original()
    depth, snaps, trades = _original()
    main = {"funding": funding, "liquidations": liqs, "funding_settlements": settle, "open_interest": _polls(60, 5, 0),
            "depth": depth, "snapshots": snaps, "trades": trades}
    second = {**main, "open_interest": _polls(60, 5, 2)}                     # polled 2 s later each time
    _perp_record(tmp_path / "main", main, gaps=[(10, 12)])
    _perp_record(tmp_path / "second", second, gaps=[(40, 41)], shift=OFFSET)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    read = lambda t: pl.read_parquet(tmp_path / "merged" / t / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")  # noqa: E731
    return main, stats, read


def test_funding_rows_are_matched_by_what_they_say(perp_split):
    main, stats, read = perp_split
    got = read("funding")
    key = ["exchange_ts", "mark_price"]
    assert got.select(key).sort(key).equals(main["funding"].select(key).sort(key))   # every second once
    assert stats["funding_second"] == 120 and got["timestamp_ms"].is_sorted()


def test_liquidations_keep_a_repeat_and_double_nothing(perp_split):
    main, stats, read = perp_split
    got = read("liquidations")
    key = ["exchange_ts", "side", "price"]
    assert got.select(key).sort(key).equals(main["liquidations"].select(key).sort(key))
    assert stats["liquidations_second"] == 3 and got.filter(pl.col("price") == 111.0).height == 2   # minutes 10, 11 and the repeat


def test_a_settlement_both_have_is_kept_once(perp_split):
    _, stats, read = perp_split
    assert read("funding_settlements").height == 1 and stats["funding_settlements_second"] == 0


def test_open_interest_from_the_second_only_fills_the_main_recordings_silence(perp_split):
    """Polled at different times by each machine, so never the same reading: the second's go in
    only where the main has none for over a minute (its 10:00-12:00 outage)."""
    main, stats, read = perp_split
    got = read("open_interest")
    filled = got.filter(pl.col("source") == "second")
    gap0, gap1 = T0 + 10 * 60_000, T0 + 12 * 60_000
    assert filled.height and filled["timestamp_ms"].min() > gap0 + 60_000 - 5_000 and filled["timestamp_ms"].max() < gap1 - 60_000 + 5_000
    assert got.filter(pl.col("source") == "main").height == main["open_interest"].pipe(_cut, [(10, 12)]).height
    assert stats["open_interest_second"] == filled.height and got["timestamp_ms"].is_sorted()


def test_spot_venues_get_no_perpetual_tables(split):
    _, _, stats, dest = split
    assert not (dest / "funding").exists() and "funding_second" not in stats


def test_filled_perpetual_rows_are_put_on_the_main_recordings_clock(perp_split):
    main, _, read = perp_split
    filled = read("funding").filter(pl.col("source") == "second").select("exchange_ts", "timestamp_ms")
    truth = main["funding"].select("exchange_ts", "timestamp_ms")
    assert filled.join(truth, on="exchange_ts", suffix="_true").select(
        (pl.col("timestamp_ms") == pl.col("timestamp_ms_true")).all()).item()      # 37 ms behind, put right


def test_a_repeat_the_main_recording_lost_once_comes_back(tmp_path):
    """The exchange sent a liquidation twice; the main recording kept the first and lost the second."""
    funding, liqs, settle = _perp_original(minutes=5)
    depth, snaps, trades = _original(minutes=5)
    rep = liqs.filter(pl.col("price") == 102.0)
    liqs = pl.concat([liqs, rep.with_columns(pl.col("timestamp_ms") + 7)]).sort("timestamp_ms")
    lost = liqs.filter(~((pl.col("price") == 102.0) & (pl.col("timestamp_ms") == rep["timestamp_ms"][0] + 7)))
    base = {"funding": funding, "funding_settlements": settle, "open_interest": _polls(5, 5, 0),
            "depth": depth, "snapshots": snaps, "trades": trades}
    _perp_record(tmp_path / "main", {**base, "liquidations": lost}, gaps=[])
    _perp_record(tmp_path / "second", {**base, "liquidations": liqs}, gaps=[], shift=OFFSET)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")
    assert got.filter(pl.col("price") == 102.0).height == 2 and stats["liquidations_second"] == 1


def test_the_cli_merges_each_series_and_day(tmp_path, monkeypatch, capsys):
    import json
    from crypto_lob_stream import cli
    depth, snaps, trades = _original(minutes=5)
    _record(tmp_path / "main", depth, snaps, trades, gaps=[(1, 2)])
    _record(tmp_path / "second", depth, snaps, trades, gaps=[], shift=OFFSET)
    monkeypatch.setattr("sys.argv", ["crypto-lob-stream", "merge", "--main", str(tmp_path / "main"),
                                     "--second", str(tmp_path / "second"), "--out", str(tmp_path / "merged"),
                                     "--series", "binance.BTCUSDT", "--start", str(DAY)])
    cli.main()
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [(r["series"], r["day"]) for r in lines] == [("binance.BTCUSDT", str(DAY))]
    assert lines[0]["messages_second"] == 600 and lines[0]["clock_offset_ms"] == OFFSET
    assert _read(tmp_path / "merged", "depth").height == depth.height


def test_the_cli_says_what_was_wrong_with_a_bad_series(tmp_path, monkeypatch):
    from crypto_lob_stream import cli
    monkeypatch.setattr("sys.argv", ["crypto-lob-stream", "merge", "--main", str(tmp_path), "--second", str(tmp_path),
                                     "--out", str(tmp_path / "o"), "--series", "nowhere.BTCUSDT", "--start", str(DAY)])
    with pytest.raises(SystemExit, match="merge:"):
        cli.main()


def test_merge_days_covers_every_day_of_the_range(tmp_path):
    from datetime import timedelta
    from crypto_lob_stream.merge import merge_days
    got = merge_days(tmp_path, tmp_path, tmp_path / "o", ["binance.BTCUSDT", "kraken.BTCUSD"], DAY, DAY + timedelta(days=2))
    assert [(r["series"], r["day"]) for r in got] == [(s, str(DAY + timedelta(days=i))) for i in range(3)
                                                      for s in ("binance.BTCUSDT", "kraken.BTCUSD")]


# ── review fixes: days, repeats, restarts of the counter, order, writing ─────────────────────────────────

MID = int(datetime(2026, 12, 19, tzinfo=timezone.utc).timestamp() * 1000)      # midnight after DAY
DAY_MS_T = 86_400_000


def _put(root, table, rows, day=DAY, where=("binance", "BTCUSDT")):
    folder = root.joinpath(table, *where)
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(folder / f"{day}.parquet")


def _msg(t, i, q=1.0, first=None, ex=None):
    """A book message received at t; the exchange's time is t - 5 unless given (a message has one
    exchange time, however often and wherever it is received)."""
    return {"timestamp_ms": t, "exchange_ts": t - 5 if ex is None else ex, "side": "bid", "price": 100.0,
            "quantity": q, "first_update_id": i if first is None else first, "last_update_id": i}


def test_the_second_recordings_next_daily_file_is_read_when_its_clock_runs_ahead(tmp_path):
    """The second machine is 37 ms ahead: a message it has at midnight + 27 ms belongs at 10 ms before
    midnight, so it is in its file for the next day."""
    main = [_msg(MID - 60_000 + k * 1000, 100 + k) for k in range(59)]               # main stops at -1 s
    second_today = [{**r, "timestamp_ms": r["timestamp_ms"] + 37} for r in main]
    second_next = [{**_msg(MID + 27, 159), "exchange_ts": MID - 15}]                  # belongs at MID - 10, sent before midnight
    _put(tmp_path / "main", "depth", main)
    _put(tmp_path / "second", "depth", second_today)
    _put(tmp_path / "second", "depth", second_next, day=date(2026, 12, 19))
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert stats["clock_offset_ms"] == -37 and got["last_update_id"].to_list()[-1] == 159
    assert got.filter(pl.col("last_update_id") == 159)["timestamp_ms"].item() == MID - 10


def test_a_row_repeated_in_one_packet_stays_repeated(tmp_path):
    """Kraken gives every row of a packet one receive time: the same level set twice in one packet is
    two identical rows in one file, and both are kept. The same rows in a flush file and the day's
    file still count once."""
    where = ("kraken", "BTC", "USD")
    t = T0 + 1000
    row = {"timestamp_ms": t, "exchange_ts": t - 2, "side": "bid", "price": 100.0, "quantity": 1.0,
           "first_update_id": t - 2, "last_update_id": t - 2}
    _put(tmp_path / "main", "depth", [row, row], where=where)
    flush = tmp_path / "main" / "depth" / "kraken" / "BTC" / "USD" / "2026-12-18-011000.parquet"
    pl.DataFrame([row, row]).write_parquet(flush)                                    # the same packet again
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "depth" / "kraken" / "BTC" / "USD" / f"{DAY}.parquet")
    assert got.height == 2


def test_the_second_recordings_times_never_go_back_within_a_gap(tmp_path):
    """Ids 1-4, 2 and 3 only in the second recording, whose clock stepped back between them."""
    _put(tmp_path / "main", "depth", [_msg(T0 + 100, 1), _msg(T0 + 200, 4, first=4)])
    _put(tmp_path / "second", "depth", [_msg(T0 + 100, 1), _msg(T0 + 180, 2, ex=T0 + 120), _msg(T0 + 160, 3, ex=T0 + 140),
                                        _msg(T0 + 200, 4, first=4)])
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [1, 2, 3, 4] and got["timestamp_ms"].is_sorted()
    assert got.sort("timestamp_ms", maintain_order=True)["last_update_id"].to_list() == [1, 2, 3, 4]


def test_a_message_the_main_has_just_after_midnight_is_not_taken_again(tmp_path):
    """No clock difference. The second has id 4 at midnight - 5 ms, the main at midnight + 5 ms:
    the main's copy is the one, on the next day, and the day before doesn't get it too."""
    nxt = date(2026, 12, 19)
    _put(tmp_path / "main", "depth", [_msg(MID - 300 + 100 * k, 1 + k) for k in range(3)])
    _put(tmp_path / "main", "depth", [_msg(MID + 5, 4), _msg(MID + 100, 5)], day=nxt)
    _put(tmp_path / "second", "depth", [_msg(MID - 300 + 100 * k, 1 + k) for k in range(3)] + [_msg(MID - 5, 4, ex=MID)])
    _put(tmp_path / "second", "depth", [_msg(MID + 100, 5)], day=nxt)
    for d in (DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", d)
    a = pl.read_parquet(tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet")
    b = pl.read_parquet(tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{nxt}.parquet")
    assert a["last_update_id"].to_list() == [1, 2, 3] and b["last_update_id"].to_list() == [4, 5]


def test_trades_and_perpetual_rows_just_across_midnight_count_once(tmp_path):
    w = ("binance_futures", "BTCUSDT")
    nxt = date(2026, 12, 19)
    trade = {"timestamp_ms": MID + 5, "exchange_ts": MID, "price": 100.0, "quantity": 1.0, "buyer_maker": True,
             "trade_id": 9, "fill_count": None}
    liq = {"timestamp_ms": MID + 5, "exchange_ts": MID, "exchange": "binance_futures", "asset": "BTCUSDT",
           "side": "sell", "price": 100.0, "quantity": 1.0}
    _put(tmp_path / "main", "trades", [trade], day=nxt, where=w)
    _put(tmp_path / "main", "liquidations", [liq], day=nxt, where=w)
    _put(tmp_path / "second", "trades", [{**trade, "timestamp_ms": MID - 5}], where=w)
    _put(tmp_path / "second", "liquidations", [{**liq, "timestamp_ms": MID - 5}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    assert stats["trades_second"] == 0 and stats["liquidations_second"] == 0
    assert not (tmp_path / "merged" / "trades").exists()
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", nxt)
    for table in ("trades", "liquidations"):                  # counted once, not dropped from both days
        got = pl.read_parquet(tmp_path / "merged" / table / "binance_futures" / "BTCUSDT" / f"{nxt}.parquet")
        assert got.height == 1 and got["source"].to_list() == ["main"]


def test_ids_are_matched_within_their_epoch_when_the_counter_restarts(tmp_path):
    """Bybit restarted its counter: main has 2,3,4,5 then 1 (a new epoch); the second also has the new
    epoch's 2, with another size. It is a different message from the old 2: kept, after the new 1."""
    w = ("bybit", "BTCUSDT")
    old = [_msg(T0 + 100 * k, 2 + k, first=2 + k) for k in range(4)]                       # 2,3,4,5
    new1 = _msg(T0 + 1000, 1, first=1)
    new2 = _msg(T0 + 1100, 2, q=7.0, first=2)
    _put(tmp_path / "main", "depth", old + [new1], where=w)
    _put(tmp_path / "second", "depth", old + [new1, new2], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet")
    assert got["last_update_id"].to_list() == [2, 3, 4, 5, 1, 2]
    assert got["quantity"].to_list()[-1] == 7.0 and stats["messages_second"] == 1
    assert stats["counter_restarts"] == 1 and stats["breaks_merged"] == 0 and got["timestamp_ms"].is_sorted()


def test_a_message_or_trade_delivered_twice_in_one_recording_is_kept_once(tmp_path):
    """Main empty; the second has depth id 5 and trade 70 twice each, at different receive times.
    A late redelivery (id 5 again after 6) isn't a restart of the counter either."""
    trade = {"timestamp_ms": T0, "exchange_ts": T0 - 1, "price": 100.0, "quantity": 1.0, "buyer_maker": True,
             "trade_id": 70, "fill_count": None}
    _put(tmp_path / "second", "depth", [_msg(T0, 5), _msg(T0 + 30, 5, ex=T0 - 5), _msg(T0 + 100, 6),
                                        _msg(T0 + 150, 5, ex=T0 - 5), _msg(T0 + 200, 7)])
    _put(tmp_path / "second", "trades", [trade, {**trade, "timestamp_ms": T0 + 40}])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [5, 6, 7] and got["timestamp_ms"].to_list()[0] == T0
    assert _read(tmp_path / "merged", "trades").height == 1 and stats["counter_restarts"] == 0


def test_liquidations_with_the_same_price_and_size_differ_by_their_order_fields(tmp_path):
    """Two pushes alike in time, side, price and size, one partly filled, one filled. The main lost the
    first: the second's first is the one added, not a second copy of the filled one."""
    w = ("binance_futures", "BTCUSDT")
    base = {"exchange_ts": T0, "exchange": "binance_futures", "asset": "BTCUSDT", "side": "sell", "price": 100.0,
            "quantity": 1.0, "order_type": "LIMIT", "time_in_force": "IOC", "avg_price": 100.0}
    part = {**base, "timestamp_ms": T0 + 3, "order_status": "PARTIALLY_FILLED", "last_filled_qty": 0.4, "filled_qty_cum": 0.4}
    full = {**base, "timestamp_ms": T0 + 4, "order_status": "FILLED", "last_filled_qty": 0.6, "filled_qty_cum": 1.0}
    _put(tmp_path / "main", "liquidations", [full], where=w)
    _put(tmp_path / "second", "liquidations", [part, full], where=w)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")
    assert sorted(got["order_status"].to_list()) == ["FILLED", "PARTIALLY_FILLED"]


def test_an_empty_result_removes_an_earlier_merges_file(tmp_path):
    _put(tmp_path / "main", "depth", [_msg(T0, 1)])
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    out = tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet"
    assert out.exists()
    merge_series(tmp_path / "none", tmp_path / "none2", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert not out.exists()


def test_a_failed_write_leaves_the_old_file_whole(tmp_path, monkeypatch):
    _put(tmp_path / "main", "depth", [_msg(T0, 1)])
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    out = tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet"
    before = out.read_bytes()
    _put(tmp_path / "main", "depth", [_msg(T0, 1), _msg(T0 + 100, 2)])

    def broken(self, file, **kw):
        Path(file).write_bytes(b"PAR1 half")                 # cut off part-way, as when the disk fills
        raise OSError("no space left on device")
    from pathlib import Path
    monkeypatch.setattr(pl.DataFrame, "write_parquet", broken)
    with pytest.raises(OSError):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert out.read_bytes() == before and not list(out.parent.glob(".*.part"))



def test_an_older_recorders_liquidation_without_order_fields_still_matches(tmp_path):
    """The main recording's file is from a recorder that didn't write the order fields; the second's
    has them. The same liquidation must match, and only the one the main lacks is added."""
    w = ("binance_futures", "BTCUSDT")
    core = {"exchange": "binance_futures", "asset": "BTCUSDT", "side": "sell", "quantity": 1.0}
    a = {**core, "timestamp_ms": T0 + 3, "exchange_ts": T0, "price": 100.0}
    b = {**core, "timestamp_ms": T0 + 60_003, "exchange_ts": T0 + 60_000, "price": 101.0}
    fields = {"order_type": "LIMIT", "time_in_force": "IOC", "order_status": "FILLED", "avg_price": 100.0,
              "last_filled_qty": 1.0, "filled_qty_cum": 1.0}
    _put(tmp_path / "main", "liquidations", [a], where=w)
    _put(tmp_path / "second", "liquidations", [{**a, **fields}, {**b, **fields, "avg_price": 101.0}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")
    assert sorted(got["price"].to_list()) == [100.0, 101.0] and stats["liquidations_second"] == 1


def test_a_perpetual_repeat_just_across_midnight_is_kept_once_in_all(tmp_path):
    """The exchange sent a liquidation twice, the second time just after midnight (receive time); the
    main has only the first. Over both days' merges the two copies are there, once each."""
    w = ("binance_futures", "BTCUSDT")
    nxt = date(2026, 12, 19)
    liq = {"exchange": "binance_futures", "asset": "BTCUSDT", "exchange_ts": MID - 20, "side": "sell",
           "price": 100.0, "quantity": 1.0}
    _put(tmp_path / "main", "liquidations", [{**liq, "timestamp_ms": MID - 10}], where=w)
    _put(tmp_path / "second", "liquidations", [{**liq, "timestamp_ms": MID - 10}], where=w)
    _put(tmp_path / "second", "liquidations", [{**liq, "timestamp_ms": MID + 15}], day=nxt, where=w)
    total = 0
    for d in (DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", d)
        f = tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{d}.parquet"
        total += pl.read_parquet(f).height if f.exists() else 0
    assert total == 2


def test_the_clock_offset_ignores_ids_the_counter_reused(tmp_path):
    """Main has ids 2,3 then, after a restart of the counter, 1,2,3; the second only the new 1,2,3,
    its clock 37 ms behind. Matching 2 and 3 to the old epoch would give about -1 s."""
    w = ("bybit", "BTCUSDT")
    old = [_msg(T0 + 100 * k, 2 + k) for k in range(2)]
    new = [_msg(T0 + 1000 + 100 * k, 1 + k) for k in range(3)]
    _put(tmp_path / "main", "depth", old + new, where=w)
    _put(tmp_path / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] - OFFSET} for r in new], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert stats["clock_offset_ms"] == OFFSET and stats["messages_second"] == 0


def test_a_repeat_at_the_end_and_a_repeat_stamped_earlier_are_both_repeats(tmp_path):
    """5, 6, 5: the last 5 is the same message again, not a restart. And a repeat whose receive time
    is lower (a clock step) doesn't replace the first delivery."""
    _put(tmp_path / "second", "depth", [_msg(T0 + 100, 5, q=1.0), _msg(T0 + 200, 6), _msg(T0 + 50, 5, q=1.0, ex=T0 + 95)])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [5, 6] and stats["counter_restarts"] == 0
    assert got.filter(pl.col("last_update_id") == 5)["timestamp_ms"].item() == T0 + 100


def test_a_flush_file_saved_late_lands_where_its_rows_belong(tmp_path):
    """The day's file holds ids 1, 3, 4; a flush file saved late holds 2. Read in receive order, not
    file order: 1, 2, 3, 4, no restart of the counter, no break."""
    folder = tmp_path / "main" / "depth" / "binance" / "BTCUSDT"
    folder.mkdir(parents=True)
    pl.DataFrame([_msg(T0 + 100, 1), _msg(T0 + 300, 3), _msg(T0 + 400, 4)]).write_parquet(folder / f"{DAY}.parquet")
    pl.DataFrame([_msg(T0 + 200, 2)]).write_parquet(folder / "2026-12-18-235959.parquet")   # saved late
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [1, 2, 3, 4] and got["timestamp_ms"].is_sorted()
    assert stats["counter_restarts"] == 0 and stats["breaks_main"] == 0 and stats["messages_main"] == 4


def test_epochs_are_matched_by_their_messages_not_their_place(tmp_path):
    """Main started after a restart of the counter: ids 1, 2. The second has 100, 101 before the
    restart, then the same 1, 2. Merged: 100, 101 (only the second's), then 1, 2 once."""
    w = ("bybit", "BTCUSDT")
    before = [_msg(T0 + 100, 100, first=100), _msg(T0 + 200, 101, first=101)]
    after = [_msg(T0 + 1000, 1, first=1), _msg(T0 + 1100, 2, first=2)]
    _put(tmp_path / "main", "depth", after, where=w)
    _put(tmp_path / "second", "depth", before + after, where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet")
    assert got["last_update_id"].to_list() == [100, 101, 1, 2] and stats["messages_second"] == 2
    assert got["source"].to_list() == ["second", "second", "main", "main"]


def test_a_message_at_midnight_goes_to_one_day_whatever_each_days_offset(tmp_path):
    """The two days measure different offsets (-10 ms, then +10 ms). A message only the second has,
    sent at midnight by the exchange's clock, goes to one day's file, not both and not neither."""
    nxt = date(2026, 12, 19)
    shared_d = [_msg(MID - 600_000 + 100 * k, 1 + k) for k in range(5)]
    shared_n = [_msg(MID + 600_000 + 100 * k, 100 + k) for k in range(5)]
    only = {**_msg(MID, 50), "exchange_ts": MID}
    _put(tmp_path / "main", "depth", shared_d)
    _put(tmp_path / "main", "depth", shared_n, day=nxt)
    _put(tmp_path / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] + 10} for r in shared_d] + [only])
    _put(tmp_path / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] - 10} for r in shared_n], day=nxt)
    found = 0
    for d in (DAY, nxt):
        st = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", d)
        assert st["clock_offset_ms"] == (-10 if d == DAY else 10)
        f = tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{d}.parquet"
        found += pl.read_parquet(f).filter(pl.col("last_update_id") == 50).height
    assert found == 1


def test_the_first_delivery_is_the_one_that_arrived_first_not_the_lower_time(tmp_path):
    """Id 5 twice in a row, the second copy stamped earlier (a clock step back): the first stays."""
    _put(tmp_path / "second", "depth", [_msg(T0 + 100, 5, q=1.0), _msg(T0 + 50, 5, q=1.0, ex=T0 + 95), _msg(T0 + 200, 6)])
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [5, 6]
    assert got.filter(pl.col("last_update_id") == 5)["timestamp_ms"].item() == T0 + 100      # the first read


def test_an_epoch_is_matched_on_ids_shared_at_the_same_time_not_on_ids_alone(tmp_path):
    """After the restart the new 2 and 3 reuse old ids, a second apart and more: the new epoch
    shares 1 id with main's new epoch at the same time, and 2 with the old one by id alone."""
    w = ("bybit", "BTCUSDT")
    old = [_msg(T0 + 100 * k, 2 + k, first=2 + k) for k in range(4)]                       # 2,3,4,5
    new = [_msg(T0 + 3000 + 100 * k, 1 + k, q=7.0, first=1 + k) for k in range(3)]       # 1,2,3
    _put(tmp_path / "main", "depth", old + new[:1], where=w)
    _put(tmp_path / "second", "depth", old + new, where=w)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet")
    assert got["last_update_id"].to_list() == [2, 3, 4, 5, 1, 2, 3]


def test_two_epochs_alike_in_ids_and_time_are_told_apart_by_their_start(tmp_path):
    """The counter restarts within half a second, reusing 5 and 6: the second's new epoch shares them
    with both main epochs within a second. The one starting nearest is it, so the 7 only the second
    has goes after the new 5 and 6."""
    w = ("bybit", "BTCUSDT")
    main = [_msg(T0, 5), _msg(T0 + 10, 6, first=6), _msg(T0 + 500, 5), _msg(T0 + 510, 6, first=6)]
    _put(tmp_path / "main", "depth", main, where=w)
    _put(tmp_path / "second", "depth", main + [_msg(T0 + 520, 7, first=7)], where=w)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet")
    assert got["last_update_id"].to_list() == [5, 6, 5, 6, 7]



# ── the (id, exchange time) key: review round 3 ───────────────────────────────────────────────────────

def _ids(root, series=("binance", "BTCUSDT"), day=DAY):
    return pl.read_parquet(root.joinpath("depth", *series, f"{day}.parquet"))["last_update_id"].to_list()


def test_one_recording_with_old_and_new_files_matches_each_row_once(tmp_path):
    """The main recording has an older recorder's row (no order fields) and a newer one's (with them),
    alike in the rest; the second has two full copies. Each main row matches one: two rows, not three."""
    w = ("binance_futures", "BTCUSDT")
    core = {"exchange": "binance_futures", "asset": "BTCUSDT", "exchange_ts": T0, "side": "sell", "price": 100.0,
            "quantity": 1.0}
    fields = {"order_type": "LIMIT", "time_in_force": "IOC", "order_status": "FILLED", "avg_price": 100.0,
              "last_filled_qty": 1.0, "filled_qty_cum": 1.0}
    folder = tmp_path / "main" / "liquidations" / "binance_futures" / "BTCUSDT"
    folder.mkdir(parents=True)
    pl.DataFrame([{**core, "timestamp_ms": T0 + 3}]).write_parquet(folder / f"{DAY}.parquet")                  # old
    pl.DataFrame([{**core, **fields, "timestamp_ms": T0 + 9}]).write_parquet(folder / "2026-12-18-020000.parquet")  # new
    _put(tmp_path / "second", "liquidations", [{**core, **fields, "timestamp_ms": T0 + 3},
                                               {**core, **fields, "timestamp_ms": T0 + 9}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")
    assert got.height == 2 and stats["liquidations_second"] == 0


def test_ids_after_a_restart_never_match_the_old_ones(tmp_path):
    """Main: old 2,3,4,5, then the new 1. The second has only the new 2, 3. Their exchange times
    differ from the old ones, so they are new messages, added after the new 1."""
    w = ("bybit", "BTCUSDT")
    old = [_msg(T0 + 100 * k, 2 + k, first=2 + k) for k in range(4)]
    new = [_msg(T0 + 3000 + 100 * k, 1 + k, first=1 + k) for k in range(3)]
    _put(tmp_path / "main", "depth", old + new[:1], where=w)
    _put(tmp_path / "second", "depth", new[1:], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [2, 3, 4, 5, 1, 2, 3] and stats["messages_second"] == 2
    assert stats["clock_offset_ms"] is None                            # no message shared: no offset made up


def test_the_offset_uses_only_messages_both_really_have(tmp_path):
    """Main [2, 3, 1] across a restart, the second the later [1, 2, 3], 37 ms behind: only 1 is shared."""
    w = ("bybit", "BTCUSDT")
    main = [_msg(T0, 2), _msg(T0 + 100, 3), _msg(T0 + 3000, 1)]
    later = [_msg(T0 + 3000, 1), _msg(T0 + 3100, 2), _msg(T0 + 3200, 3)]
    _put(tmp_path / "main", "depth", main, where=w)
    _put(tmp_path / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] - OFFSET} for r in later], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert stats["clock_offset_ms"] == OFFSET and _ids(tmp_path / "merged", w) == [2, 3, 1, 2, 3]


def test_a_message_delivered_twice_in_one_millisecond_is_kept_once(tmp_path):
    """Message 5 has a bid and an ask; it is delivered twice in the same millisecond: two rows out."""
    bid, ask = _msg(T0, 5), {**_msg(T0, 5), "side": "ask", "price": 101.0}
    _put(tmp_path / "second", "depth", [bid, ask, bid, ask])
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert _read(tmp_path / "merged", "depth").select("side", "price").rows() == [("bid", 100.0), ("ask", 101.0)]


def test_an_epoch_only_the_second_has_stays_even_when_its_ids_and_times_are_close(tmp_path):
    """Main [(500, 1), (510, 2)]; second [(0, 1), (10, 2), (500, 1), (510, 2)]: the earlier 1 and 2 are
    other messages (other exchange times). Out: 1, 2, 1, 2."""
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "main", "depth", [_msg(T0 + 500, 1), _msg(T0 + 510, 2, first=2)], where=w)
    _put(tmp_path / "second", "depth", [_msg(T0, 1), _msg(T0 + 10, 2, first=2), _msg(T0 + 500, 1),
                                        _msg(T0 + 510, 2, first=2)], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 1, 2] and stats["messages_second"] == 2


def test_ids_reused_within_a_second_dont_mix_up_the_order(tmp_path):
    """CodeRabbit's probe as (receive ms, id): main (0,1) (900,5) (910,6) (1000,5) (1010,6); second
    (900,5) (910,6) (920,7) (1000,5) (1010,6). 7 belongs after the first 6."""
    w = ("bybit", "BTCUSDT")
    main = [_msg(T0 + t, i, first=i) for t, i in ((0, 1), (900, 5), (910, 6), (1000, 5), (1010, 6))]
    second = [_msg(T0 + t, i, first=i) for t, i in ((900, 5), (910, 6), (920, 7), (1000, 5), (1010, 6))]
    _put(tmp_path / "main", "depth", main, where=w)
    _put(tmp_path / "second", "depth", second, where=w)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 5, 6, 7, 5, 6]


def test_two_recordings_of_one_stretch_with_nothing_shared_interleave(tmp_path):
    """Main [1, 4] at 100 and 400 ms, the second [2, 3] at 200 and 300: one stretch, no restart."""
    _put(tmp_path / "main", "depth", [_msg(T0 + 100, 1), _msg(T0 + 400, 4)])
    _put(tmp_path / "second", "depth", [_msg(T0 + 200, 2), _msg(T0 + 300, 3)])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [1, 2, 3, 4] and got["timestamp_ms"].to_list() == [T0 + 100, T0 + 200,
                                                                                                 T0 + 300, T0 + 400]
    assert stats["counter_restarts"] == 0 and stats["breaks_merged"] == 0


def test_a_restart_as_the_last_message_is_a_restart(tmp_path):
    """Bybit ids [1, 2, 1], the last at a later exchange time with another size: three messages, one
    restart of the counter."""
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "main", "depth", [_msg(T0, 1), _msg(T0 + 100, 2, first=2), _msg(T0 + 200, 1, q=3.0)], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 1] and stats["counter_restarts"] == 1


def test_a_clock_step_or_overlapping_files_dont_reorder_the_messages(tmp_path):
    """The day's file has a step back in receive time, and a flush file holds copies of its later
    rows: still 1, 2, 3, 4 once each, no restart."""
    folder = tmp_path / "main" / "depth" / "binance" / "BTCUSDT"
    folder.mkdir(parents=True)
    rows = [_msg(T0 + 100, 1, ex=T0 + 95), _msg(T0 + 200, 2, ex=T0 + 195), _msg(T0 + 150, 3, ex=T0 + 295),
            _msg(T0 + 300, 4, ex=T0 + 395)]
    pl.DataFrame(rows).write_parquet(folder / f"{DAY}.parquet")
    pl.DataFrame(rows[2:]).write_parquet(folder / "2026-12-18-010000.parquet")
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged") == [1, 2, 3, 4] and stats["counter_restarts"] == 0


def test_epochs_keep_the_exchanges_order_after_a_clock_step_back(tmp_path):
    """Main: 5, 6, then a restart (1, 2) received with a clock stepped back before the 5. The
    exchange's times put the restart after: 5, 6, 1, 2."""
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "main", "depth", [_msg(T0 + 100, 5, ex=T0 + 100), _msg(T0 + 110, 6, first=6, ex=T0 + 110),
                                      _msg(T0 + 50, 1, ex=T0 + 200), _msg(T0 + 60, 2, first=2, ex=T0 + 210)], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [5, 6, 1, 2] and stats["counter_restarts"] == 1


def test_a_second_only_row_with_no_exchange_time_is_counted_on_one_day(tmp_path):
    """No exchange time: it can't be matched, so it is left out, and counted on the one day its
    own receive time falls on, with either clock offset."""
    nxt = date(2026, 12, 19)
    for sign in (1, -1):
        root = tmp_path / str(sign)
        d_main = [_msg(MID - 600_000 + 100 * k, 1 + k) for k in range(5)]
        n_main = [_msg(MID + 600_000 + 100 * k, 100 + k) for k in range(5)]
        lone = {**_msg(MID, 50), "exchange_ts": None}
        _put(root / "main", "depth", d_main)
        _put(root / "main", "depth", n_main, day=nxt)
        _put(root / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] + 10 * sign} for r in d_main] + [lone])
        _put(root / "second", "depth", [{**r, "timestamp_ms": r["timestamp_ms"] - 10 * sign} for r in n_main], day=nxt)
        counted = [merge_series(root / "main", root / "second", root / "merged", "binance.BTCUSDT", d)
                   ["rows_second_without_time"] for d in (DAY, nxt)]
        assert counted == [0, 1]
        assert 50 not in _ids(root / "merged") + _ids(root / "merged", day=nxt)


def test_the_output_folder_cannot_be_an_input(tmp_path):
    (tmp_path / "main").mkdir()
    for dest in (tmp_path / "main", tmp_path / "main" / ".." / "main", tmp_path / "second"):
        with pytest.raises(ValueError, match="is an input recording"):
            merge_series(tmp_path / "main", tmp_path / "second", dest, "binance.BTCUSDT", DAY)


def test_a_settlement_fetched_later_is_written_on_its_payment_day(tmp_path):
    """Binance's settlement history is fetched days after: a 15:00 17 December settlement received at
    01:00 on the 18th goes to the 17th, its payment's day, once, not to neither day nor both."""
    w = ("binance_futures", "BTCUSDT")
    prev = date(2026, 12, 17)
    settle = {"timestamp_ms": T0, "exchange_ts": T0 - 9 * 3_600_000, "exchange": "binance_futures",
              "asset": "BTCUSDT", "funding_rate": 1e-4, "mark_price": 100.0}
    _put(tmp_path / "main", "funding_settlements", [settle], where=w)
    found = 0
    for d in (prev, DAY):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", d)
        f = tmp_path / "merged" / "funding_settlements" / "binance_futures" / "BTCUSDT" / f"{d}.parquet"
        found += pl.read_parquet(f).height if f.exists() else 0
        assert f.exists() == (d == prev)
    assert found == 1


# ── review round 4 ───────────────────────────────────────────────────────────────────────────────────

def test_the_first_delivery_is_found_across_files_by_arrival(tmp_path):
    """The original, at T+100, is in a flush file saved late; a later delivery, at T+200, in the day's
    file. The second has it at T+63, so the offset is 37 ms, not 137."""
    folder = tmp_path / "main" / "depth" / "binance" / "BTCUSDT"
    folder.mkdir(parents=True)
    pl.DataFrame([_msg(T0 + 200, 5, ex=T0 + 50)]).write_parquet(folder / f"{DAY}.parquet")
    pl.DataFrame([_msg(T0 + 100, 5, ex=T0 + 50)]).write_parquet(folder / "2026-12-18-235959.parquet")
    _put(tmp_path / "second", "depth", [_msg(T0 + 63, 5, ex=T0 + 50)])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert stats["clock_offset_ms"] == OFFSET and _read(tmp_path / "merged", "depth")["timestamp_ms"].to_list() == [T0 + 100]


def test_main_rows_without_an_exchange_time_are_never_collapsed(tmp_path):
    """Main Bybit ids 1, 2, 1, 2 across a restart, no exchange times: all four stay, one restart."""
    w = ("bybit", "BTCUSDT")
    rows = [{**_msg(T0 + 100 * k, i, first=i), "exchange_ts": None} for k, i in enumerate((1, 2, 1, 2))]
    _put(tmp_path / "main", "depth", rows, where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 1, 2] and stats["counter_restarts"] == 1


def test_a_main_row_without_an_exchange_time_keeps_its_place(tmp_path):
    """Main ids 1, 2, 3, only 3 without an exchange time: still 1, 2, 3, no restart."""
    _put(tmp_path / "main", "depth", [_msg(T0 + 100, 1), _msg(T0 + 200, 2), {**_msg(T0 + 300, 3), "exchange_ts": None}])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged") == [1, 2, 3] and stats["counter_restarts"] == 0 and stats["breaks_main"] == 0


def test_exact_matches_are_made_before_loose_ones_across_the_group(tmp_path):
    """Main: one full liquidation. Second: an older recorder's copy (no order fields) first, then the
    full one. The full one takes its exact partner; the older one, nothing left to match, is added."""
    w = ("binance_futures", "BTCUSDT")
    core = {"exchange": "binance_futures", "asset": "BTCUSDT", "exchange_ts": T0, "side": "sell", "price": 100.0,
            "quantity": 1.0}
    fields = {"order_type": "LIMIT", "time_in_force": "IOC", "order_status": "FILLED", "avg_price": 100.0,
              "last_filled_qty": 1.0, "filled_qty_cum": 1.0}
    _put(tmp_path / "main", "liquidations", [{**core, **fields, "timestamp_ms": T0 + 3}], where=w)
    folder = tmp_path / "second" / "liquidations" / "binance_futures" / "BTCUSDT"
    folder.mkdir(parents=True)
    pl.DataFrame([{**core, "timestamp_ms": T0 + 3}]).write_parquet(folder / f"{DAY}.parquet")              # older
    pl.DataFrame([{**core, **fields, "timestamp_ms": T0 + 4}]).write_parquet(folder / "2026-12-18-020000.parquet")
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT" / f"{DAY}.parquet")
    assert stats["liquidations_second"] == 1 and got.filter(pl.col("source") == "second")["order_status"].to_list() == [None]


def test_a_table_folder_linked_into_an_input_is_refused(tmp_path):
    _put(tmp_path / "main", "depth", [_msg(T0, 1)])
    (tmp_path / "merged").mkdir()
    (tmp_path / "merged" / "depth").symlink_to(tmp_path / "main" / "depth")
    before = (tmp_path / "main" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet").read_bytes()
    with pytest.raises(ValueError, match="is the input folder"):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert (tmp_path / "main" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet").read_bytes() == before


def test_a_row_received_minutes_late_goes_to_the_day_it_arrived(tmp_path):
    """Sent at 23:59:59, received at 00:03:00, outside the day before's read: it goes to the day it
    arrived on, once."""
    nxt = date(2026, 12, 19)
    _put(tmp_path / "main", "depth", [_msg(MID - 60_000, 1)])
    _put(tmp_path / "main", "depth", [_msg(MID + 180_000, 2, ex=MID - 1000), _msg(MID + 600_000, 3)], day=nxt)
    found = []
    for d in (DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", d)
        found += _ids(tmp_path / "merged", day=d)
    assert sorted(found) == [1, 2, 3]


def test_a_recording_with_no_exchange_time_column_stops_with_a_clear_error(tmp_path, monkeypatch, capsys):
    from crypto_lob_stream import cli
    old = {k: v for k, v in _msg(T0, 1).items() if k != "exchange_ts"}
    _put(tmp_path / "main", "depth", [old])
    with pytest.raises(ValueError, match="no exchange_ts column"):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    monkeypatch.setattr("sys.argv", ["crypto-lob-stream", "merge", "--main", str(tmp_path / "main"), "--second",
                                     str(tmp_path / "second"), "--out", str(tmp_path / "o"), "--series",
                                     "binance.BTCUSDT", "--start", str(DAY)])
    with pytest.raises(SystemExit, match="merge: .*no exchange_ts column"):
        cli.main()


def test_the_merge_uses_no_join_option_newer_than_polars_1_0():
    """pyproject allows polars>=1.0; nulls_equal appeared in 1.24."""
    import inspect
    from crypto_lob_stream import merge
    assert "nulls_equal" not in inspect.getsource(merge)


def test_a_settlement_the_main_got_days_earlier_isnt_added_again(tmp_path):
    """The main fetched the 17 December settlement on the 18th; the second's first fetch was on the
    19th. Both copies belong to the 17th, whose merge reads far enough ahead to find both: one row."""
    w = ("binance_futures", "BTCUSDT")
    nxt = date(2026, 12, 19)
    s = {"exchange_ts": T0 - 9 * 3_600_000, "exchange": "binance_futures", "asset": "BTCUSDT",
         "funding_rate": 1e-4, "mark_price": 100.0}
    _put(tmp_path / "main", "funding_settlements", [{**s, "timestamp_ms": T0}], where=w)
    _put(tmp_path / "second", "funding_settlements", [{**s, "timestamp_ms": MID + 3_600_000}], day=nxt, where=w)
    total = 0
    for d in (date(2026, 12, 17), DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", d)
        f = tmp_path / "merged" / "funding_settlements" / "binance_futures" / "BTCUSDT" / f"{d}.parquet"
        total += pl.read_parquet(f).height if f.exists() else 0
    assert total == 1


def test_an_untimed_row_follows_its_predecessor_even_when_the_clocks_differ(tmp_path):
    """The main machine's clock is a second behind the exchange's, and id 2 has no exchange time.
    Its own receive time would put it before 1; it follows 1, as it arrived."""
    rows = [_msg(T0 + 100 * k, 1 + k, ex=T0 + 100 * k + 1000) for k in range(3)]
    rows[1] = {**rows[1], "exchange_ts": None}
    _put(tmp_path / "main", "depth", rows)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged") == [1, 2, 3] and stats["counter_restarts"] == 0


# ── review round 5 ───────────────────────────────────────────────────────────────────────────────────

def test_a_repeat_after_a_clock_step_isnt_taken_as_the_first_delivery_from_an_overlapping_flush(tmp_path):
    """The day's file: id 5 at T+100, 6 at T+200, then 5 again at T+50 (the clock stepped back). A
    flush file holds that last row too. The day's file keeps it in its place: 5 is first at T+100."""
    folder = tmp_path / "main" / "depth" / "binance" / "BTCUSDT"
    folder.mkdir(parents=True)
    repeat = _msg(T0 + 50, 5, ex=T0 + 95)
    pl.DataFrame([_msg(T0 + 100, 5, ex=T0 + 95), _msg(T0 + 200, 6, ex=T0 + 195), repeat]).write_parquet(
        folder / f"{DAY}.parquet")
    pl.DataFrame([repeat]).write_parquet(folder / "2026-12-18-010000.parquet")
    # the second machine, 37 ms behind, got 5 and 6 once each: the offset is measured from the first
    # deliveries, so taking the repeat as 5's first would make it -13 and 37, not 37
    _put(tmp_path / "second", "depth", [_msg(T0 + 100 - OFFSET, 5, ex=T0 + 95), _msg(T0 + 200 - OFFSET, 6, ex=T0 + 195)])
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    got = _read(tmp_path / "merged", "depth")
    assert got["last_update_id"].to_list() == [5, 6] and stats["clock_offset_ms"] == OFFSET
    assert got.filter(pl.col("last_update_id") == 5)["timestamp_ms"].item() == T0 + 100


def test_older_rows_are_matched_so_that_the_most_main_rows_are_used(tmp_path):
    """Main: a partial fill and a full fill, alike otherwise. Second: an older row with no status, and
    one with no order type. Neither is exact; matching the first to the partial fill first would
    leave the second unmatched. The most matches there are: both, nothing added."""
    w = ("binance_futures", "BTCUSDT")
    core = {"exchange": "binance_futures", "asset": "BTCUSDT", "exchange_ts": T0, "side": "sell", "price": 100.0,
            "quantity": 1.0, "time_in_force": "IOC", "avg_price": 100.0, "last_filled_qty": 1.0, "filled_qty_cum": 1.0}
    main = [{**core, "order_type": "LIMIT", "order_status": "PARTIALLY_FILLED", "timestamp_ms": T0 + 3},
            {**core, "order_type": "LIMIT", "order_status": "FILLED", "timestamp_ms": T0 + 4}]
    second = [{**core, "order_type": "LIMIT", "order_status": None, "timestamp_ms": T0 + 3},
              {**core, "order_type": None, "order_status": "PARTIALLY_FILLED", "timestamp_ms": T0 + 4}]
    _put(tmp_path / "main", "liquidations", main, where=w)
    _put(tmp_path / "second", "liquidations", second, where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", DAY)
    assert stats["liquidations_second"] == 0


def test_a_main_row_without_an_exchange_time_at_the_start_stays_first(tmp_path):
    """Main ids 1 (no exchange time), 2, 3: still 1, 2, 3, no restart."""
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "main", "depth", [{**_msg(T0 + 100, 1), "exchange_ts": None}, _msg(T0 + 200, 2), _msg(T0 + 300, 3)],
         where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 3] and stats["counter_restarts"] == 0 and stats["breaks_main"] == 0


def test_the_levels_of_one_message_without_an_exchange_time_stay_one_message(tmp_path):
    """One Bybit message, a bid and an ask, no exchange time: one message, no break."""
    w = ("bybit", "BTCUSDT")
    bid = {**_msg(T0 + 100, 1), "exchange_ts": None}
    _put(tmp_path / "main", "depth", [bid, {**bid, "side": "ask", "price": 101.0}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert stats["messages_main"] == 1 and stats["breaks_main"] == 0 and stats["breaks_merged"] == 0


def test_repeated_messages_without_exchange_times_are_each_counted(tmp_path):
    """Main 1, 2, 1, 2, no exchange times, each received at its own time: four messages written, four counted."""
    w = ("bybit", "BTCUSDT")
    rows = [{**_msg(T0 + 100 * k, i, first=i), "exchange_ts": None} for k, i in enumerate((1, 2, 1, 2))]
    _put(tmp_path / "main", "depth", rows, where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 1, 2] and stats["messages_main"] == 4


def test_a_message_one_recording_got_late_is_written_once_across_both_days(tmp_path):
    """Sent at 23:59:59.000 on the 18th. The second got it at 23:59:59.100, on time; the main at
    00:03:00 on the 19th, after the 18th's read had closed. The 18th writes the second's copy, and
    the 19th doesn't write the main's again: one row across both days."""
    nxt = date(2026, 12, 19)
    w = ("bybit", "BTCUSDT")
    ex = MID - 1000
    _put(tmp_path / "second", "depth", [_msg(ex + 100, 7, first=7, ex=ex)], where=w)
    _put(tmp_path / "main", "depth", [_msg(MID + 180_000, 7, first=7, ex=ex)], day=nxt, where=w)
    found, stats = [], []
    for d in (DAY, nxt):
        stats.append(merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", d))
        f = tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{d}.parquet"
        found += pl.read_parquet(f)["source"].to_list() if f.exists() else []
    assert found == ["second"] and stats[1]["rows_main_late_written_before"] == 1


def test_a_late_main_copy_is_kept_when_nothing_else_has_the_message(tmp_path):
    """Only the main got it, late: written once, on the day it arrived."""
    nxt = date(2026, 12, 19)
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "main", "depth", [_msg(MID + 180_000, 7, first=7, ex=MID - 1000)], day=nxt, where=w)
    for d in (DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", d)
    assert not (tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet").exists()
    assert _ids(tmp_path / "merged", w, day=nxt) == [7]


def test_a_message_only_the_second_got_late_is_kept_once_on_the_day_it_arrived(tmp_path):
    """The second got a message a minute and more late, and the main never: written once, on the
    day it arrived, and counted as late."""
    nxt = date(2026, 12, 19)
    w = ("bybit", "BTCUSDT")
    _put(tmp_path / "second", "depth", [_msg(MID + 180_000, 7, first=7, ex=MID - 1000)], day=nxt, where=w)
    counts = [merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", d)
              ["rows_second_late"] for d in (DAY, nxt)]
    assert counts == [0, 1]
    assert not (tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{DAY}.parquet").exists()
    assert _ids(tmp_path / "merged", w, day=nxt) == [7]


@pytest.mark.parametrize("main_at, kept", [("on time", "main"), ("late, same day", "main"), ("late, next day", "second")])
def test_a_late_second_copy_isnt_added_where_the_main_has_the_message(tmp_path, main_at, kept):
    """The second got message 7 three minutes late, on the 19th; the main got it on time (on the
    18th), late on the 19th, or late on the 20th. One copy across the three days: the main's where
    the same day or an earlier one has it, else the first day's to take a copy."""
    w = ("bybit", "BTCUSDT")
    ex = MID - 1000
    _put(tmp_path / "second", "depth", [_msg(MID + 180_000, 7, first=7, ex=ex)], day=date(2026, 12, 19), where=w)
    recv, d = {"on time": (ex + 100, DAY), "late, same day": (MID + 600_000, date(2026, 12, 19)),
               "late, next day": (MID + DAY_MS_T + 600_000, date(2026, 12, 20))}[main_at]
    _put(tmp_path / "main", "depth", [_msg(recv, 7, first=7, ex=ex)], day=d, where=w)
    found = []
    for day in (DAY, date(2026, 12, 19), date(2026, 12, 20)):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", day)
        f = tmp_path / "merged" / "depth" / "bybit" / "BTCUSDT" / f"{day}.parquet"
        found += pl.read_parquet(f)["source"].to_list() if f.exists() else []
    assert found == [kept]


def test_rows_without_exchange_times_keep_arrival_order_when_the_clock_steps_back(tmp_path):
    """No main row has an exchange time, and the clock stepped back between 1 and 2: 1, 2, 3, no restart."""
    w = ("bybit", "BTCUSDT")
    rows = [{**_msg(t, i, first=i), "exchange_ts": None} for t, i in ((T0 + 100, 1), (T0 + 50, 2), (T0 + 200, 3))]
    _put(tmp_path / "main", "depth", rows, where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", DAY)
    assert _ids(tmp_path / "merged", w) == [1, 2, 3] and stats["counter_restarts"] == 0


def test_a_trade_one_recording_got_late_is_written_once_across_both_days(tmp_path):
    nxt = date(2026, 12, 19)
    w = ("bybit", "BTCUSDT")
    t = {"exchange_ts": MID - 1000, "price": 100.0, "quantity": 1.0, "side": "buy", "trade_id": "77"}
    _put(tmp_path / "second", "trades", [{**t, "timestamp_ms": MID - 900}], where=w)
    _put(tmp_path / "main", "trades", [{**t, "timestamp_ms": MID + 180_000}], day=nxt, where=w)
    found = []
    for d in (DAY, nxt):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "bybit.BTCUSDT", d)
        f = tmp_path / "merged" / "trades" / "bybit" / "BTCUSDT" / f"{d}.parquet"
        found += pl.read_parquet(f)["source"].to_list() if f.exists() else []
    assert found == ["second"]


@pytest.mark.parametrize("main_first", [True, False])
def test_a_settlement_received_either_side_of_midnight_is_written_once(tmp_path, main_first):
    """The 16:00 18 December settlement: one recorder fetched it at 23:57, the other at 00:03 on the
    19th. Both copies belong to the 18th: one row across the three days."""
    w = ("binance_futures", "BTCUSDT")
    s = {"exchange_ts": MID - 8 * 3_600_000, "exchange": "binance_futures", "asset": "BTCUSDT",
         "funding_rate": 1e-4, "mark_price": 100.0}
    early, late = ("main", "second") if main_first else ("second", "main")
    _put(tmp_path / early, "funding_settlements", [{**s, "timestamp_ms": MID - 180_000}], where=w)
    _put(tmp_path / late, "funding_settlements", [{**s, "timestamp_ms": MID + 180_000}], day=date(2026, 12, 19), where=w)
    total = 0
    for d in (date(2026, 12, 17), DAY, date(2026, 12, 19)):
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance_futures.BTCUSDT", d)
        f = tmp_path / "merged" / "funding_settlements" / "binance_futures" / "BTCUSDT" / f"{d}.parquet"
        total += pl.read_parquet(f).height if f.exists() else 0
    assert total == 1


# ── review round 7: late copies against what earlier merged days hold ───────────────────────────────

def _merge_span(tmp_path, series, days, table="depth", where=("bybit", "BTCUSDT")):
    found = []
    for d in days:
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", series, d)
        f = tmp_path / "merged" / table / Path(*where) / f"{d}.parquet"
        found += pl.read_parquet(f)["source"].to_list() if f.exists() else []
    return found


def test_two_late_copies_days_apart_are_written_once(tmp_path):
    """Sent at 23:59:59 on the 18th; the second got it at 00:03 on the 19th, the main at 00:03 on the
    21st, both late. The 19th writes the second's copy; the 21st finds it there: one row."""
    w = ("bybit", "BTCUSDT")
    ex = MID - 1000
    _put(tmp_path / "second", "depth", [_msg(MID + 180_000, 7, first=7, ex=ex)], day=date(2026, 12, 19), where=w)
    _put(tmp_path / "main", "depth", [_msg(MID + 2 * DAY_MS_T + 180_000, 7, first=7, ex=ex)], day=date(2026, 12, 21),
         where=w)
    days = [DAY + timedelta(days=k) for k in range(4)]
    assert _merge_span(tmp_path, "bybit.BTCUSDT", days) == ["second"]


def test_a_redelivery_just_after_midnight_is_written_once(tmp_path):
    """The main got a message on time at 23:57:50 and again at 00:00:30: the 18th keeps the first,
    the 19th finds it there."""
    w = ("bybit", "BTCUSDT")
    ex = MID - 130_100
    _put(tmp_path / "main", "depth", [_msg(MID - 130_000, 7, first=7, ex=ex)], where=w)
    _put(tmp_path / "main", "depth", [_msg(MID + 30_000, 7, first=7, ex=ex)], day=date(2026, 12, 19), where=w)
    assert _merge_span(tmp_path, "bybit.BTCUSDT", [DAY, date(2026, 12, 19)]) == ["main"]


def test_identical_kraken_rows_a_minute_apart_are_both_kept(tmp_path):
    """Main empty; the second has the same row twice, on time and 61 s later: both are written."""
    w = ("kraken", "BTC", "USD")
    row = {**_msg(T0 + 1, 7, ex=T0), "last_update_id": T0}
    _put(tmp_path / "second", "depth", [row, {**row, "timestamp_ms": T0 + 61_001}], where=w)
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    assert pl.read_parquet(tmp_path / "merged" / "depth" / Path(*w) / f"{DAY}.parquet").height == 2


def test_an_earlier_day_holding_a_row_once_accounts_for_one_late_copy_only(tmp_path):
    """Kraken: the 18th holds a row once; on the 19th the second has two late copies of it. One is
    the copy the 18th holds; the other is another occurrence, and is written."""
    w = ("kraken", "BTC", "USD")
    ex = MID - 1000
    row = {**_msg(ex + 100, 7, ex=ex), "last_update_id": ex}
    _put(tmp_path / "main", "depth", [row], where=w)
    late = [{**row, "timestamp_ms": MID + 180_000}, {**row, "timestamp_ms": MID + 180_000}]
    _put(tmp_path / "second", "depth", late, day=date(2026, 12, 19), where=w)
    assert _merge_span(tmp_path, "kraken.BTCUSD", [DAY, date(2026, 12, 19)], where=w) == ["main", "second"]


def test_trades_with_id_zero_are_kept_apart_and_never_matched(tmp_path):
    """Coinbase and Kraken record 0 for no trade id: two main trades with 0 are both kept; a second
    trade with 0 is left out and counted, not taken for a main one."""
    w = ("kraken", "BTC", "USD")
    t = {"exchange_ts": T0, "price": 100.0, "quantity": 1.0, "side": "buy", "trade_id": 0}
    _put(tmp_path / "main", "trades", [{**t, "timestamp_ms": T0 + 5}, {**t, "price": 101.0, "timestamp_ms": T0 + 6}],
         where=w)
    _put(tmp_path / "second", "trades", [{**t, "price": 102.0, "timestamp_ms": T0 + 5}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    got = pl.read_parquet(tmp_path / "merged" / "trades" / Path(*w) / f"{DAY}.parquet")
    assert got["price"].to_list() == [100.0, 101.0] and stats["trades_second_without_id"] == 1


def test_a_second_trade_with_an_id_but_no_exchange_time_is_kept(tmp_path):
    """Main empty; the second has a trade with an id and no exchange time: written, by the day it arrived."""
    w = ("kraken", "BTC", "USD")
    _put(tmp_path / "second", "trades", [{"exchange_ts": None, "price": 100.0, "quantity": 1.0, "side": "buy",
                                         "trade_id": 55, "timestamp_ms": T0 + 5}], where=w)
    stats = merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "kraken.BTCUSD", DAY)
    assert stats["trades_second"] == 1


def test_a_late_filled_push_isnt_taken_for_an_earlier_partial_fill(tmp_path):
    """The 18th holds a PARTIALLY_FILLED liquidation; on the 19th the second has a FILLED push, alike
    otherwise, a minute and more late: a different push, written."""
    w = ("binance_futures", "BTCUSDT")
    ex = MID - 1000
    core = {"exchange": "binance_futures", "asset": "BTCUSDT", "exchange_ts": ex, "side": "sell", "price": 100.0,
            "quantity": 1.0, "time_in_force": "IOC", "avg_price": 100.0, "last_filled_qty": 1.0, "filled_qty_cum": 1.0,
            "order_type": "LIMIT"}
    _put(tmp_path / "main", "liquidations", [{**core, "order_status": "PARTIALLY_FILLED", "timestamp_ms": ex + 50}],
         where=w)
    _put(tmp_path / "second", "liquidations", [{**core, "order_status": "FILLED", "timestamp_ms": MID + 180_000}],
         day=date(2026, 12, 19), where=w)
    found = _merge_span(tmp_path, "binance_futures.BTCUSDT", [DAY, date(2026, 12, 19)], "liquidations", w)
    assert found == ["main", "second"]


def test_a_copy_received_before_its_exchange_time_is_written_once_across_midnight(tmp_path):
    """Sent at 00:00:30 on the 19th. The main's clock is behind: it received the message at 23:55:00
    on the 18th, and the 18th writes it. The second got it on time; the 19th finds the main's copy
    in what the 18th wrote with an exchange time in the 19th: one row."""
    w = ("bybit", "BTCUSDT")
    ex = MID + 30_000
    _put(tmp_path / "main", "depth", [_msg(MID - 300_000, 7, first=7, ex=ex)], where=w)
    _put(tmp_path / "second", "depth", [_msg(ex + 100, 7, first=7, ex=ex)], day=date(2026, 12, 19), where=w)
    assert _merge_span(tmp_path, "bybit.BTCUSDT", [DAY, date(2026, 12, 19)]) == ["main"]


def test_a_kraken_row_repeated_on_the_next_day_counts_as_another_occurrence(tmp_path):
    """The second has a Kraken row on time at 12:00 on the 18th, and the same row (same exchange
    time) again at 12:00 on the 19th, outside the 19th's read of the 18th. It is the recording's
    second occurrence, not the first again: both are written."""
    w = ("kraken", "BTC", "USD")
    ex = T0
    row = {**_msg(ex + 1, 7, ex=ex), "last_update_id": ex}
    _put(tmp_path / "second", "depth", [row], where=w)
    _put(tmp_path / "second", "depth", [{**row, "timestamp_ms": ex + DAY_MS_T}], day=date(2026, 12, 19), where=w)
    assert _merge_span(tmp_path, "kraken.BTCUSD", [DAY, date(2026, 12, 19)], where=w) == ["second", "second"]


def test_a_copy_received_early_and_another_received_late_days_later_are_written_once(tmp_path):
    """Sent at 00:00:30 on the 19th. The main received it at 23:55 on the 18th (clock behind), and
    the 18th writes it; the second got it at 00:03 on the 20th. The 20th looks back to the day
    before the exchange day: one row."""
    w = ("bybit", "BTCUSDT")
    ex = MID + 30_000
    _put(tmp_path / "main", "depth", [_msg(MID - 300_000, 7, first=7, ex=ex)], where=w)
    _put(tmp_path / "second", "depth", [_msg(MID + DAY_MS_T + 180_000, 7, first=7, ex=ex)], day=date(2026, 12, 20),
         where=w)
    days = [DAY, date(2026, 12, 19), date(2026, 12, 20)]
    assert _merge_span(tmp_path, "bybit.BTCUSDT", days) == ["main"]


def test_kraken_occurrences_line_up_across_days_and_recordings(tmp_path):
    """The second has a row on the 18th (on time) and the same row again on the 19th (late); the
    main has it once, on the 19th (late). Two occurrences in all: the 18th writes the second's first,
    the 19th one more, not none."""
    w = ("kraken", "BTC", "USD")
    ex = T0
    row = {**_msg(ex + 1, 7, ex=ex), "last_update_id": ex}
    _put(tmp_path / "second", "depth", [row], where=w)
    _put(tmp_path / "second", "depth", [{**row, "timestamp_ms": ex + DAY_MS_T}], day=date(2026, 12, 19), where=w)
    _put(tmp_path / "main", "depth", [{**row, "timestamp_ms": ex + DAY_MS_T + 1}], day=date(2026, 12, 19), where=w)
    found = _merge_span(tmp_path, "kraken.BTCUSD", [DAY, date(2026, 12, 19)], where=w)
    assert len(found) == 2 and found[0] == "second"


def test_a_copy_received_two_days_early_is_still_found(tmp_path):
    """Sent at 00:00:30 on the 19th. The main received it at 23:55 on the 17th (its clock more than
    a day behind), and the 17th writes it; the second got it at 00:03 on the 20th. The 20th finds
    the 17th's copy in what that day recorded as taken ahead: one row across four days."""
    w = ("bybit", "BTCUSDT")
    ex = MID + 30_000
    _put(tmp_path / "main", "depth", [_msg(MID - DAY_MS_T - 300_000, 7, first=7, ex=ex)], day=date(2026, 12, 17), where=w)
    _put(tmp_path / "second", "depth", [_msg(MID + DAY_MS_T + 180_000, 7, first=7, ex=ex)], day=date(2026, 12, 20),
         where=w)
    days = [date(2026, 12, 17), DAY, date(2026, 12, 19), date(2026, 12, 20)]
    assert _merge_span(tmp_path, "bybit.BTCUSDT", days) == ["main"]


def test_a_kraken_row_received_before_its_exchange_day_and_again_later_is_kept_twice(tmp_path):
    """The second received a row at 23:55 on the 18th with an exchange time of 00:00:30 on the 19th,
    and the same row again at 12:00 on the 19th; the main has neither. Two occurrences: the 18th
    writes the first, the 19th the second."""
    w = ("kraken", "BTC", "USD")
    ex = MID + 30_000
    row = {**_msg(MID - 300_000, 7, ex=ex), "last_update_id": ex}
    _put(tmp_path / "second", "depth", [row], where=w)
    _put(tmp_path / "second", "depth", [{**row, "timestamp_ms": MID + 12 * 3_600_000}], day=date(2026, 12, 19), where=w)
    assert _merge_span(tmp_path, "kraken.BTCUSD", [DAY, date(2026, 12, 19)], where=w) == ["second", "second"]


def test_two_copies_received_early_on_different_days_are_written_once(tmp_path):
    """Sent at 00:00:30 on the 19th. The main received it at noon on the 16th, the second at noon on
    the 17th, both clocks behind. The 16th writes the main's; the 17th finds it among what the 16th
    took ahead: one row across four days."""
    w = ("bybit", "BTCUSDT")
    ex = MID + 30_000
    noon16 = MID - 2 * DAY_MS_T - 12 * 3_600_000
    _put(tmp_path / "main", "depth", [_msg(noon16, 7, first=7, ex=ex)], day=date(2026, 12, 16), where=w)
    _put(tmp_path / "second", "depth", [_msg(noon16 + DAY_MS_T, 7, first=7, ex=ex)], day=date(2026, 12, 17), where=w)
    days = [date(2026, 12, 16), date(2026, 12, 17), DAY, date(2026, 12, 19)]
    assert _merge_span(tmp_path, "bybit.BTCUSDT", days) == ["main"]


def _kraken_row(ex, recv, q=0.1):
    return {**_msg(recv, 7, q=q, ex=ex), "last_update_id": ex}


def _rows_across(tmp_path, series, days, table="depth", where=("kraken", "BTC", "USD")):
    out = []
    for d in days:
        merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", series, d)
        f = tmp_path / "merged" / table / Path(*where) / f"{d}.parquet"
        if f.exists():
            out.append(pl.read_parquet(f))
    return pl.concat(out, how="diagonal_relaxed") if out else pl.DataFrame()


def test_a_settlement_received_two_days_before_its_payment_is_kept_once(tmp_path):
    """Paid at noon on the 20th, fetched at noon on the 18th by a recorder whose clock was behind: it
    goes by the day it arrived, and the 20th finds it there: one row across the three days."""
    w = ("binance_futures", "BTCUSDT")
    noon20 = MID + DAY_MS_T + 12 * 3_600_000
    s = {"exchange_ts": noon20, "exchange": "binance_futures", "asset": "BTCUSDT", "funding_rate": 1e-4,
         "mark_price": 100.0, "timestamp_ms": noon20 - 2 * DAY_MS_T}
    _put(tmp_path / "main", "funding_settlements", [s], where=w)
    got = _rows_across(tmp_path, "binance_futures.BTCUSDT", [DAY, date(2026, 12, 19), date(2026, 12, 20)],
                       "funding_settlements", w)
    assert got.height == 1


def test_a_row_written_early_is_counted_once_when_late_copies_look_back_further(tmp_path):
    """Kraken row R, exchange time 00:00:30 on the 20th: the main got it at 23:55 on the 19th, written
    there. On the 21st the second has R twice, late, and a late row A from the 18th that makes the
    lookup reach back to the 18th. The 19th's R is one occurrence, so one of the 21st's is written:
    R twice in all."""
    w = ("kraken", "BTC", "USD")
    ex_r = MID + DAY_MS_T + 30_000
    _put(tmp_path / "main", "depth", [_kraken_row(ex_r, ex_r - 335_000)], day=date(2026, 12, 19), where=w)
    late = [_kraken_row(ex_r, MID + 2 * DAY_MS_T + 600_000), _kraken_row(ex_r, MID + 2 * DAY_MS_T + 600_000),
            {**_kraken_row(MID - 1000, MID + 2 * DAY_MS_T + 700_000, q=0.2), "last_update_id": MID - 1000}]
    _put(tmp_path / "second", "depth", late, day=date(2026, 12, 21), where=w)
    days = [DAY, date(2026, 12, 19), date(2026, 12, 20), date(2026, 12, 21)]
    got = _rows_across(tmp_path, "kraken.BTCUSD", days)
    assert got.filter(pl.col("last_update_id") == ex_r).height == 2


@pytest.mark.parametrize("with_a", [False, True])
def test_earlier_copies_are_counted_once_whichever_way_they_are_read(tmp_path, with_a):
    """CodeRabbit's case, 18 to 21 December: both recordings got Kraken row B on the 19th (exchange
    time on the 20th) and again on the 21st; only the second also got A on the 21st with an exchange
    time on the 18th, which makes its earlier copies be read two ways. B twice in all, either way."""
    w = ("kraken", "BTC", "USD")
    ex_b = MID + DAY_MS_T + 30_000
    for root in ("main", "second"):
        _put(tmp_path / root, "depth", [_kraken_row(ex_b, ex_b - 3_600_000)], day=date(2026, 12, 19), where=w)
    day21 = [_kraken_row(ex_b, MID + 2 * DAY_MS_T + 600_000)]
    _put(tmp_path / "main", "depth", day21, day=date(2026, 12, 21), where=w)
    a = [{**_kraken_row(MID - 1000, MID + 2 * DAY_MS_T + 700_000, q=0.2), "last_update_id": MID - 1000}] if with_a else []
    _put(tmp_path / "second", "depth", day21 + a, day=date(2026, 12, 21), where=w)
    days = [DAY, date(2026, 12, 19), date(2026, 12, 20), date(2026, 12, 21)]
    got = _rows_across(tmp_path, "kraken.BTCUSD", days)
    assert got.filter(pl.col("last_update_id") == ex_b).height == 2


def test_the_exchanges_order_survives_export(tmp_path):
    """The clock-step day, merged (1, 2, 3, 4 in the exchange's order, receive times 100, 200, 150,
    300) and then exported: the book rows keep 1, 2, 3, 4, and the receive times stay as recorded."""
    from crypto_lob_stream.export import export_series
    folder = tmp_path / "main" / "depth" / "binance" / "BTCUSDT"
    folder.mkdir(parents=True)
    rows = [_msg(T0 + 100, 1, ex=T0 + 95), _msg(T0 + 200, 2, ex=T0 + 195), _msg(T0 + 150, 3, ex=T0 + 295),
            _msg(T0 + 300, 4, ex=T0 + 395)]
    pl.DataFrame(rows).write_parquet(folder / f"{DAY}.parquet")
    merge_series(tmp_path / "main", tmp_path / "second", tmp_path / "merged", "binance.BTCUSDT", DAY)
    assert pl.read_parquet(tmp_path / "merged" / "depth" / "binance" / "BTCUSDT" / f"{DAY}.parquet")[
        "timestamp_ms"].to_list() == [T0 + 100, T0 + 200, T0 + 150, T0 + 300]
    export_series(tmp_path / "merged", tmp_path / "out", "binance.BTCUSDT", DAY, DAY)
    book = pl.concat([pl.read_parquet(f) for f in sorted((tmp_path / "out").rglob("*.parquet"))
                      if "trades" not in f.parts], how="diagonal_relaxed")
    updates = book.filter(pl.col("event_type") == "update")
    assert updates["final_update_id"].to_list() == [1, 2, 3, 4]


@pytest.mark.parametrize("main_has_it", [False, True])
def test_a_liquidation_repeated_a_day_later_is_kept_twice(tmp_path, main_has_it):
    """The second recording received L on the 18th and an identical copy, late, on the 19th: two
    occurrences, as if both had come on the 18th. With the main holding L once, still two."""
    w = ("binance_futures", "BTCUSDT")
    day2 = DAY + timedelta(days=1)
    liq = {"exchange_ts": T0, "exchange": "binance_futures", "asset": "BTCUSDT", "side": "sell", "price": 100.0,
           "quantity": 1.0, "order_type": "LIMIT", "time_in_force": "IOC", "order_status": "FILLED",
           "avg_price": 100.0, "last_filled_qty": 1.0, "filled_qty_cum": 1.0}
    _put(tmp_path / "second", "liquidations", [{**liq, "timestamp_ms": T0 + 3}], where=w)
    _put(tmp_path / "second", "liquidations", [{**liq, "timestamp_ms": MID + 3_600_000}], day=day2, where=w)
    if main_has_it:
        _put(tmp_path / "main", "liquidations", [{**liq, "timestamp_ms": T0 + 4}], where=w)
    merge_days(tmp_path / "main", tmp_path / "second", tmp_path / "merged", ["binance_futures.BTCUSDT"], DAY, day2)
    out = tmp_path / "merged" / "liquidations" / "binance_futures" / "BTCUSDT"
    assert sum(pl.read_parquet(f).height for f in out.glob("*.parquet")) == 2
