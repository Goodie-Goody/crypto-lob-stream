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
