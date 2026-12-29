"""Merge two recordings of the same series into one, each message taken once.

Two recorders on different machines (or one restarted with an overlap) each have gaps: an
outage, a reconnect, a reboot. Where one has a message the other lost, the merged day has it.

    from crypto_lob_stream.merge import merge_series
    merge_series("main/data", "second/data", "merged", "binance_futures.BTCUSDT", date(2026, 12, 18))

Reads either layout the recorder writes (flush files, or one file a day as on Hugging Face) and
writes one file a day per table, in the same layout, so the export and feature build read the
result unchanged:

    {dest}/{depth|snapshots|trades}/{venue}/{symbol folder}/{YYYY-MM-DD}.parquet

with a `source` column on every row: "main" or "second".

How:

  messages      venues with the exchange's sequence ids (Binance spot and futures, Bybit spot and
                perpetuals, OKX spot and perpetuals): a book message is its update id
                (last_update_id: Binance and Bybit u, OKX seqId). Every id the main recording has
                is taken from it; an id only the second has is taken from the second.
                Coinbase and Kraken have no ids (their last_update_id is the exchange's message
                time, in ms), and no per-message checksum is kept, so a book row is matched by
                what it says: exchange time, side, price and size, the n-th such row in each
                recording matching the n-th in the other. That doesn't depend on how each
                machine grouped the rows into messages. A second-recording row with no exchange
                time (its time didn't parse, so its id is that machine's clock) can't be matched,
                so it is left out and counted.
  trades        by the exchange's trade id, the same way. A second-recording trade with no id
                can't be matched, so it is left out and counted.
  snapshots     the main recording's; a second-recording snapshot only inside a stretch where
                the main one has no message for longer than GAP_MS, to start the book again there.
  perpetuals    funding, settled funding and liquidations are pushed by the exchange, so both
                machines receive the same messages: a row is matched by what it says (exchange
                time and values, the n-th such row matching the n-th), as Coinbase's and Kraken's
                book rows are. Open interest is polled, each machine at its own times, so readings
                never match: the second recording's are taken only where the main one has none for
                longer than OI_GAP_MS, the same rule as for snapshots.
  clocks        the two machines' clocks differ. The second recording's receive times are put on
                the main one's clock by the median difference over the messages both have, then
                kept between the main recording's messages on either side, so the order the
                export sorts by is the update ids' order. The offset is reported.

From the command line, for several series and days:

    crypto-lob-stream merge --main main/data --second second/data --out merged \
        --series binance_futures.BTCUSDT kraken.BTCUSD --start 2026-12-18 --end 2026-12-26

Returns counts: messages and trades from each recording, the clock offset, the breaks in the
update-id chain before and after (a break the second recording filled is gone; one both
recordings share stays, and is reported; None for Coinbase and Kraken, which have no chain), and
for every venue the silences: stretches over GAP_MS with no book message, before and after.

Needs polars: pip install "crypto-lob-stream[export]".
"""

from __future__ import annotations

import bisect
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .export import DEPTH_COLS, SNAP_COLS, TRADE_COLS, _files_for, _index, _pl, _read_hour, venue_symbol
from .reconstruct import _link_offset
from .schemas import FUNDING_SCHEMA, FUNDING_SETTLEMENT_SCHEMA, LIQUIDATION_SCHEMA, OPEN_INTEREST_SCHEMA
from .venues import NO_IDS, PERPS, SPOT_PAPER, canonical_series, native_symbol, split_series

GAP_MS = 5_000          # no main-recording message for this long: a stretch the second may restart
MARGIN = timedelta(minutes=2)    # read the second recording a little wider: its clock is shifted
OI_GAP_MS = 60_000      # open interest: the second's readings only where the main has none this long

# perpetual tables: (columns, how they are merged, the columns that say what a row is)
PERP_TABLES = {
    "funding": (FUNDING_SCHEMA.names, "content", ["exchange_ts", "mark_price", "funding_rate", "next_funding_ms"]),
    "funding_settlements": (FUNDING_SETTLEMENT_SCHEMA.names, "content", ["exchange_ts", "funding_rate"]),
    "liquidations": (LIQUIDATION_SCHEMA.names, "content", ["exchange_ts", "side", "price", "quantity"]),
    "open_interest": (OPEN_INTEREST_SCHEMA.names, "gap", None),
}


def _folder(venue: str, symbol: str) -> str:
    return venue_symbol(venue, symbol) if venue in SPOT_PAPER else native_symbol(venue, symbol)


def _read_day(root: Path, table: str, venue: str, folder: str, day: date, cols, margin=timedelta(0)):
    pl = _pl()
    d0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - margin
    idx = _index(root / table / venue / folder)
    hours = 24 + 2 * margin.total_seconds() / 3600
    df = _read_hour(_files_for(idx, d0, hours), d0, cols, hours)
    if df.height:
        # the same row can be in an hour's flush file and in the day's file: keep it once
        df = df.unique(maintain_order=True)
    return df if df.height else pl.DataFrame(schema={c: pl.Int64 for c in ("timestamp_ms",)})


def _messages(depth):
    """One row per message: its update id and the receive time of its first row."""
    pl = _pl()
    return depth.group_by("last_update_id", maintain_order=True).agg(pl.col("timestamp_ms").first())


def clock_offset_ms(main_depth, second_depth) -> int | None:
    """Median of (main receive time - second receive time) over the messages both have, or None."""
    pl = _pl()
    if not main_depth.height or not second_depth.height:
        return None
    both = _messages(main_depth).join(_messages(second_depth), on="last_update_id", suffix="_2")
    if not both.height:
        return None
    return int(both.select((pl.col("timestamp_ms") - pl.col("timestamp_ms_2")).median()).item())


def _row_keys(depth):
    """Coinbase and Kraken: a key for each book row from what it says (exchange time, side, price,
    size) and which such row it is in the recording (0 for the first, 1 for a repeat...). Rows with
    no exchange time get no key."""
    pl = _pl()
    what = ["last_update_id", "side", "price", "quantity"]
    n = pl.int_range(pl.len()).over(what)
    key = pl.struct(*what, n.alias("_n")).hash()
    ok = pl.col("exchange_ts").is_not_null() & (pl.col("exchange_ts") > 0)
    return depth.with_row_index("_r").with_columns(pl.when(ok).then(key).alias("_key")).drop("_r")


def _offset_by_rows(main_depth, second_depth) -> int | None:
    pl = _pl()
    both = (main_depth.filter(pl.col("_key").is_not_null()).select("_key", "timestamp_ms")
            .join(second_depth.select("_key", "timestamp_ms"), on="_key", suffix="_2"))
    if not both.height:
        return None
    return int(both.select((pl.col("timestamp_ms") - pl.col("timestamp_ms_2")).median()).item())


def _quiet(main_times: list, t: int, gap_ms: int) -> bool:
    """No main-recording time within gap_ms of t, on either side (main_times sorted)."""
    i = bisect.bisect_left(main_times, t)
    before = main_times[i - 1] if i else None
    after = main_times[i] if i < len(main_times) else None
    return (before is None or t - before > gap_ms) and (after is None or after - t > gap_ms)


def _content_keys(df, what):
    """A key per row from what it says and which such row it is; none without an exchange time."""
    pl = _pl()
    n = pl.int_range(pl.len()).over(what)
    ok = pl.col("exchange_ts").is_not_null() & (pl.col("exchange_ts") > 0)
    return df.with_columns(pl.when(ok).then(pl.struct(*what, n.alias("_n")).hash()).alias("_key"))


def _merge_perp(main_df, second_df, how, what, stats, table):
    """One perpetual table, both recordings already on main's clock. Returns the merged rows."""
    pl = _pl()
    stats[f"{table}_second"] = stats[f"{table}_second_without_time"] = 0
    if not second_df.height:
        return main_df.with_columns(pl.lit("main").alias("source")) if main_df.height else main_df
    if how == "gap":
        times = sorted(main_df["timestamp_ms"].to_list()) if main_df.height else []
        keep = [_quiet(times, t, OI_GAP_MS) for t in second_df["timestamp_ms"].to_list()]
        add = second_df.filter(pl.Series(keep, dtype=pl.Boolean))
    else:
        mk = _content_keys(main_df, what) if main_df.height else main_df
        sk = _content_keys(second_df, what)
        stats[f"{table}_second_without_time"] = sk["_key"].null_count()
        have = set(mk["_key"].drop_nulls().to_list()) if main_df.height else set()
        add = sk.filter(pl.col("_key").is_not_null() & ~pl.col("_key").is_in(list(have))).drop("_key")
    stats[f"{table}_second"] = add.height
    parts = [x.with_columns(pl.lit(src).alias("source")) for x, src in ((main_df, "main"), (add, "second")) if x.height]
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="diagonal_relaxed").sort("timestamp_ms", maintain_order=True)


def silences(depth) -> int:
    """Stretches of more than GAP_MS with no book message."""
    pl = _pl()
    if not depth.height:
        return 0
    t = depth.select(pl.col("timestamp_ms").unique().sort())
    return int(t.select((pl.col("timestamp_ms").diff() > GAP_MS).sum()).item() or 0)


def chain_breaks(depth, venue: str) -> int:
    """Places where a message's first id doesn't follow the previous message's last id."""
    pl = _pl()
    if not depth.height:
        return 0
    m = (depth.group_by("last_update_id", maintain_order=True).agg(pl.col("first_update_id").first())
         .sort("last_update_id"))
    off = _link_offset(venue)
    return int(m.select((pl.col("first_update_id") != pl.col("last_update_id").shift(1) + off)
                        .slice(1).sum()).item() or 0)


def _between_main(merged):
    """Clamp the second recording's receive times between the main recording's on either side,
    in update-id order, so sorting by receive time keeps the ids' order."""
    pl = _pl()
    main_ts = pl.when(pl.col("source") == "main").then(pl.col("timestamp_ms"))
    lo = main_ts.forward_fill()
    hi = main_ts.backward_fill()
    ts = pl.col("timestamp_ms")
    fixed = pl.when(pl.col("source") == "main").then(ts).otherwise(
        pl.max_horizontal(pl.min_horizontal(ts, hi.fill_null(ts)), lo.fill_null(ts)))
    return merged.with_columns(fixed.alias("timestamp_ms"))


def merge_series(main: str | Path, second: str | Path, dest: str | Path, series: str, day: date) -> dict:
    pl = _pl()
    series = canonical_series(series)
    venue, symbol = split_series(series)
    by_rows = venue in NO_IDS
    main, second, dest = Path(main), Path(second), Path(dest)
    folder = _folder(venue, symbol)
    stats = {"series": series, "day": day.isoformat()}

    # ── book messages ────────────────────────────────────────────────────────────────────────
    md = _read_day(main, "depth", venue, folder, day, DEPTH_COLS)
    sd = _read_day(second, "depth", venue, folder, day, DEPTH_COLS, MARGIN)
    d0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    in_day = (pl.col("timestamp_ms") >= d0) & (pl.col("timestamp_ms") < d0 + 86_400_000)
    msg = ["last_update_id", "timestamp_ms"] if by_rows else ["last_update_id"]   # what one message is
    stats["rows_second_without_time"] = 0
    if by_rows:
        md = _row_keys(md) if md.height else md
        sd = _row_keys(sd) if sd.height else sd
        offset = _offset_by_rows(md, sd) if md.height and sd.height else None
    else:
        offset = clock_offset_ms(md, sd)
    stats["clock_offset_ms"] = offset
    shift = offset or 0
    if sd.height:
        sd = sd.with_columns(pl.col("timestamp_ms") + shift).filter(in_day)
    if by_rows:
        have = set(md["_key"].drop_nulls().to_list()) if md.height else set()
        if sd.height:
            stats["rows_second_without_time"] = sd["_key"].null_count()
            extra = sd.filter(pl.col("_key").is_not_null() & ~pl.col("_key").is_in(list(have)))
        else:
            extra = sd
        md, extra = (x.drop("_key") if "_key" in x.columns else x for x in (md, extra))
    else:
        have = set(md["last_update_id"].to_list()) if md.height else set()
        extra = sd.filter(~pl.col("last_update_id").is_in(list(have))) if sd.height else sd
    stats["messages_main"] = md.select(msg).n_unique() if md.height else 0
    stats["messages_second"] = extra.select(msg).n_unique() if extra.height else 0
    stats["breaks_main"] = None if by_rows else chain_breaks(md, venue)
    stats["silences_main"] = silences(md)
    parts = [x.with_columns(pl.lit(src).alias("source")) for x, src in ((md, "main"), (extra, "second")) if x.height]
    depth = pl.DataFrame()
    if parts:
        depth = pl.concat(parts, how="diagonal_relaxed").with_row_index("_i")
        # update-id order (exchange time for Coinbase and Kraken); within a message, the rows' own order
        order = ["last_update_id", "timestamp_ms", "_i"] if by_rows else ["last_update_id", "_i"]
        depth = _between_main(depth.sort(order)).drop("_i")
    stats["breaks_merged"] = None if by_rows else chain_breaks(depth, venue)
    stats["silences_merged"] = silences(depth)

    # ── snapshots ────────────────────────────────────────────────────────────────────────────
    ms = _read_day(main, "snapshots", venue, folder, day, SNAP_COLS)
    ss = _read_day(second, "snapshots", venue, folder, day, SNAP_COLS, MARGIN)
    snaps_extra = 0
    snaps = ms.with_columns(pl.lit("main").alias("source")) if ms.height else pl.DataFrame()
    if ss.height:
        ss = ss.with_columns(pl.col("timestamp_ms") + shift).filter(in_day)
        main_times = sorted(md["timestamp_ms"].unique().to_list()) if md.height else []
        keep = [t for t in ss["timestamp_ms"].unique(maintain_order=True).to_list() if _quiet(main_times, t, GAP_MS)]
        if keep:
            add = ss.filter(pl.col("timestamp_ms").is_in(keep)).with_columns(pl.lit("second").alias("source"))
            snaps_extra = add["timestamp_ms"].n_unique()
            snaps = pl.concat([x for x in (snaps, add) if x.height], how="diagonal_relaxed").sort(
                "timestamp_ms", maintain_order=True)
    stats["snapshots_second"] = snaps_extra

    # ── trades ───────────────────────────────────────────────────────────────────────────────
    mt = _read_day(main, "trades", venue, folder, day, TRADE_COLS)
    st = _read_day(second, "trades", venue, folder, day, TRADE_COLS, MARGIN)
    trades = mt.with_columns(pl.lit("main").alias("source")) if mt.height else pl.DataFrame()
    stats["trades_second"] = stats["trades_second_without_id"] = 0
    if st.height:
        st = st.with_columns(pl.col("timestamp_ms") + shift).filter(in_day)
        no_id = st.filter(pl.col("trade_id").is_null())
        stats["trades_second_without_id"] = no_id.height
        seen = set(mt["trade_id"].drop_nulls().to_list()) if mt.height else set()
        add = st.filter(pl.col("trade_id").is_not_null() & ~pl.col("trade_id").is_in(list(seen)))
        stats["trades_second"] = add.height
        if add.height:
            trades = pl.concat([x for x in (trades, add.with_columns(pl.lit("second").alias("source"))) if x.height],
                               how="diagonal_relaxed").sort("timestamp_ms", maintain_order=True)
    stats["trades_main"] = mt.height

    # ── perpetuals: funding, settlements, liquidations, open interest ─────────────────────────────
    perps = {}
    if venue in PERPS:
        for table, (cols, how, what) in PERP_TABLES.items():
            mp = _read_day(main, table, venue, folder, day, cols)
            sp = _read_day(second, table, venue, folder, day, cols, MARGIN)
            if sp.height:
                sp = sp.with_columns(pl.col("timestamp_ms") + shift).filter(in_day)
            if "exchange_ts" not in mp.columns:
                mp = pl.DataFrame()                   # _read_day's empty frame
            perps[table] = _merge_perp(mp, sp, how, what, stats, table)
            stats[f"{table}_main"] = mp.height

    for table, df in (("depth", depth), ("snapshots", snaps), ("trades", trades), *perps.items()):
        if df.height:
            out = dest / table / venue / folder / f"{day.isoformat()}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(out, compression="zstd")
    return stats


def merge_days(main: str | Path, second: str | Path, dest: str | Path, series: list[str], start: date, end: date) -> list[dict]:
    """merge_series for each series and each day from start to end (both included). One result each."""
    out = []
    d = start
    while d <= end:
        for s in series:
            out.append(merge_series(main, second, dest, s, d))
        d += timedelta(days=1)
    return out
