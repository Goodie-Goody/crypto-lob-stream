"""Merge two recordings of the same series into one, each message taken once.

Two recorders on different machines (or one restarted with an overlap) each have gaps: an
outage, a reconnect, a reboot. Where one has a message the other lost, the merged day has it.

    from crypto_lob_stream.merge import merge_series
    merge_series("main/data", "second/data", "merged", "binance_futures.BTCUSDT", date(2026, 12, 18))

Reads either layout the recorder writes (flush files, or one file a day as on Hugging Face) and
writes one file a day per table, in the same layout, so the export and feature build read the
result unchanged:

    {dest}/{table}/{venue}/{symbol folder}/{YYYY-MM-DD}.parquet

with a `source` column on every row: "main" or "second". Each file is written whole before it
replaces an old one, and a table that comes out empty leaves no file.

How:

  messages      venues with the exchange's sequence ids (Binance spot and futures, Bybit spot and
                perpetuals, OKX spot and perpetuals): a book message is its update id together
                with the exchange's time (last_update_id and exchange_ts). The exchange can start
                its counter again and reuse an id, but not with the same time, so the pair names
                one message in both recordings. Every message the main recording has is taken
                from it; one only the second has is taken from the second. A message delivered
                twice is kept once, as first read. Messages are written in the exchange's order,
                its time then the id, which no file order, receive clock or counter restart can
                change. A main row with no exchange time is kept as read, after the message it
                arrived behind. A second-recording row with no exchange time can't be matched: it
                is left out and counted.
                Coinbase and Kraken have no ids (their last_update_id is the exchange's message
                time, in ms), and no per-message checksum is kept, so a book row is matched by
                what it says: exchange time, side, price and size, the n-th such row in each
                recording matching the n-th in the other. That doesn't depend on how each
                machine grouped the rows into messages. Rows with no exchange time are left out
                and counted, as above.
  trades        by the exchange's trade id, the same way, one per id in each recording. A
                second-recording trade with no id can't be matched, so it is left out and counted.
  files         a row in both an hour's flush file and the day's file counts once; a row that
                genuinely repeats within one file (Kraken gives every row of a packet one
                receive time) stays repeated.
  days          both recordings are read MARGIN past each end of the day, so a message just
                across midnight is matched against both. Which day a row is written to is
                decided by the exchange's time where it has one and the row arrived within LATE_MS
                of it, else by the receive time as its own machine wrote it: the same for every
                day's merge, whatever clock offset each measured, so a row near midnight goes to
                one day, never both or neither, and that day's read always holds it. Settled
                funding is history fetched later, so its day is the day it was received, and it is
                matched against SETTLE_LOOKBACK of the main recording.
  snapshots     the main recording's; a second-recording snapshot only inside a stretch where
                the main one has no message for longer than GAP_MS, to start the book again there.
  perpetuals    funding, settled funding and liquidations are pushed by the exchange, so both
                machines receive the same messages: a row is matched by what it says (exchange
                time and values), each main row at most once. A row from an older recorder lacks
                the newer columns; it matches on the others. Open interest is polled, each machine
                at its own times, so readings never match: the second recording's are taken only
                where the main one has none for longer than OI_GAP_MS, the same rule as for
                snapshots.
  clocks        the two machines' clocks differ. The second recording's receive times are put on
                the main one's clock by the median difference over the messages both have, then
                kept between the main recording's messages on either side, and never going back
                within a stretch they fill (a clock step can send a machine's clock back), so
                sorting by receive time gives the exchange's order. The offset is reported.
  output        the output folder, or any table folder in it, can't be an input recording's.
  old files     recordings made before 0.9.0 have no exchange times: the merge stops with a
                ValueError naming the recording and table.

From the command line, for several series and days:

    crypto-lob-stream merge --main main/data --second second/data --out merged \
        --series binance_futures.BTCUSDT kraken.BTCUSD --start 2026-12-18 --end 2026-12-26

Returns counts: messages and trades from each recording, the clock offset, the counter's
restarts in the main recording, the breaks in the update-id chain before and after (a break the
second recording filled is gone; one both recordings share stays, and is reported; a restart of
the counter is not a break; None for Coinbase and Kraken, which have no chain), and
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
MARGIN = timedelta(minutes=2)    # both recordings are read this much wider than the day
OI_GAP_MS = 60_000      # open interest: the second's readings only where the main has none this long
LATE_MS = 60_000        # a row received this much after its exchange time belongs to its receive day
SETTLE_LOOKBACK = timedelta(days=4)   # settled funding: history, fetched days later, matched this far back

# perpetual tables: (columns, how they are merged, the columns that say what a row is, and those
# only newer recorders write: a row from an older file has them empty, and still matches)
PERP_TABLES = {
    "funding": (FUNDING_SCHEMA.names, "content", ["exchange_ts", "mark_price", "funding_rate"], ["next_funding_ms"]),
    "funding_settlements": (FUNDING_SETTLEMENT_SCHEMA.names, "content", ["exchange_ts", "funding_rate"], []),
    "liquidations": (LIQUIDATION_SCHEMA.names, "content", ["exchange_ts", "side", "price", "quantity"],
                     ["order_type", "time_in_force", "order_status", "avg_price", "last_filled_qty", "filled_qty_cum"]),
    "open_interest": (OPEN_INTEREST_SCHEMA.names, "gap", None, None),
}
BOOK_KEY = ["last_update_id", "exchange_ts"]     # one message on venues with ids, even across a counter restart


def _folder(venue: str, symbol: str) -> str:
    return venue_symbol(venue, symbol) if venue in SPOT_PAPER else native_symbol(venue, symbol)


def _read_day(root: Path, table: str, venue: str, folder: str, day: date, cols, margin=timedelta(0)):
    """The rows received on `day`, `margin` wider on each side, each file's rows in their own
    order. A row can be in an hour's flush file and in the day's file: across files it is kept as
    many times as the file holding it most often has it, so the overlap counts once and a row that
    genuinely repeats within one file (Kraken gives every row of a packet one receive time) stays.
    Rows come back in arrival order, which decides which delivery is the first; the written order
    of messages is the exchange's, not this one."""
    pl = _pl()
    d0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - margin
    hours = 24 + 2 * margin.total_seconds() / 3600
    idx = _index(root / table / venue / folder)
    flush, daily = idx
    first, last = d0.date() - timedelta(days=1), (d0 + timedelta(hours=hours)).date() + timedelta(days=1)
    paths = list(dict.fromkeys([p for d, p in sorted(daily.items()) if first <= d <= last]
                               + [p for p in _files_for(idx, d0, hours) if p not in daily.values()]))
    parts = []
    for k, path in enumerate(paths):
        df = _read_hour([path], d0, cols, hours)
        if df.height:
            parts.append(df.with_columns(pl.int_range(pl.len()).over(df.columns).alias("_rep"),
                                         pl.col("timestamp_ms").cum_max().alias("_arr"),
                                         pl.lit(k).alias("_file"), pl.int_range(pl.len()).alias("_row")))
    if not parts:
        return pl.DataFrame(schema={c: pl.Int64 for c in ("timestamp_ms",)})
    # in arrival order across files (each file's own order kept: rows by the running maximum of the
    # receive time within their file), so the first copy of anything read is the first that arrived
    df = pl.concat(parts, how="diagonal_relaxed").sort(["_arr", "_file", "_row"])
    keep = [c for c in df.columns if c not in ("_arr", "_file", "_row")]
    return df.unique(subset=keep, keep="first", maintain_order=True).drop("_rep", "_arr", "_file", "_row")


def _has_time():
    pl = _pl()
    return pl.col("exchange_ts").is_not_null() & (pl.col("exchange_ts") > 0)


def _one_copy(depth):
    """Venues with ids: a message is its update id with the exchange's time (an id alone can come
    back after the exchange restarts its counter; its time can't). A message delivered twice, in
    one millisecond or not, is the same rows again: kept once, as first read. (A message on these
    venues names each price level on each side once, so a repeated row is a repeated delivery.)"""
    pl = _pl()
    # a row with no exchange time can't be told apart from another message with the same id: kept as read
    first = pl.struct(*BOOK_KEY, "side", "price", "quantity").is_first_distinct()
    return depth.filter(~_has_time() | first)


def clock_offset_ms(main_depth, second_depth) -> int | None:
    """Median of (main receive time - second receive time) over the messages both have, matched by
    update id and exchange time; None if there are none."""
    pl = _pl()
    if not main_depth.height or not second_depth.height:
        return None
    key = [c for c in BOOK_KEY if c in main_depth.columns and c in second_depth.columns]

    def first(d):
        d = d.filter(_has_time()) if "exchange_ts" in key else d
        return d.group_by(key).agg(pl.col("timestamp_ms").min())
    both = first(main_depth).join(first(second_depth), on=key, suffix="_2")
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
    return depth.with_columns(pl.when(_has_time()).then(pl.struct(*what, n.alias("_n")).hash()).alias("_key"))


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


def _owner(d0: int, by_exchange_time: bool = True):
    """Which day a row belongs to, decided the same whichever day's merge asks: the exchange's time
    where there is one and the row arrived within LATE_MS of it (both recordings agree on it), else
    the receive time as that machine wrote it (_recv, before any clock shift, which differs from one
    day's merge to the next). So a row near midnight goes to one day, never both and never neither,
    and that day's read, MARGIN wide, always holds it."""
    pl = _pl()
    t = pl.col("_recv")
    if by_exchange_time:
        # a row that arrived late (more than LATE_MS after its exchange time) goes by when it arrived:
        # a day's read covers its own day MARGIN wide, so it may never see a row that late
        prompt = (pl.col("_recv") - pl.col("exchange_ts")).abs() <= LATE_MS
        t = pl.when(_has_time() & prompt).then(pl.col("exchange_ts")).otherwise(t)
    return (t >= d0) & (t < d0 + 86_400_000)


def _match_rows(main_df, second_df, core, extra):
    """The second recording's rows that the main recording lacks, matching each main row at most
    once. Rows match when their core columns are equal and each of the newer columns is equal or
    empty in one of them (a row from an older recorder has them empty). An exact match is taken
    before a loose one. Rows with no exchange time can't be matched: they are left out."""
    pl = _pl()
    cols = [c for c in extra if c in second_df.columns or c in main_df.columns]
    fill = lambda d: d.with_columns([pl.lit(None).alias(c) for c in cols if c not in d.columns])  # noqa: E731
    pool = {}
    if main_df.height:
        for row in fill(main_df).filter(_has_time()).select(core + cols).iter_rows():
            pool.setdefault(row[:len(core)], []).append(row[len(core):])
    rows = fill(second_df).select(core + cols).rows()
    keep = [True] * len(rows)
    for i, row in enumerate(rows):                            # no exchange time: can't be matched, left out
        if row[0] is None or row[0] <= 0:                     # exchange_ts is core's first column
            keep[i] = False
    loose = lambda e, x: all(a is None or b is None or a == b for a, b in zip(e, x, strict=True))  # noqa: E731
    # first every exact match in the group, then the loose ones among what is left: an older row
    # taking a newer one's only exact partner first would leave that newer row unmatched
    for match in (lambda e, x: e == x, loose):
        for i, row in enumerate(rows):
            if not keep[i] or row[0] is None or row[0] <= 0:
                continue
            cands = pool.get(row[:len(core)], [])
            hit = next((n for n, e in enumerate(cands) if match(e, row[len(core):])), None)
            if hit is not None:
                cands.pop(hit)                                # each main row matches once
                keep[i] = False
    for i, row in enumerate(rows):
        if row[0] is None or row[0] <= 0:
            keep[i] = False
    return second_df.filter(pl.Series(keep, dtype=pl.Boolean)) if rows else second_df


def _merge_perp(main_df, second_df, how, core, extra):
    """One perpetual table, both recordings read wide and on main's clock. Returns the merged rows."""
    pl = _pl()
    if not second_df.height:
        return main_df.with_columns(pl.lit("main").alias("source")) if main_df.height else main_df
    if how == "gap":
        times = sorted(main_df["timestamp_ms"].to_list()) if main_df.height else []
        ok = second_df.filter(_has_time())
        add = ok.filter(pl.Series([_quiet(times, t, OI_GAP_MS) for t in ok["timestamp_ms"].to_list()], dtype=pl.Boolean))
    else:
        add = _match_rows(main_df, second_df, core, extra)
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


def _chain(depth, venue: str) -> tuple[int, int]:
    """(breaks, restarts) over the messages in order: a break where a message's first id doesn't
    follow the one before's last id; a restart of the exchange's counter where the id goes down."""
    pl = _pl()
    if not depth.height:
        return 0, 0
    t = "_ord_ts" if "_ord_ts" in depth.columns else ("exchange_ts" if "exchange_ts" in depth.columns else None)
    tie = ["_tie"] if "_tie" in depth.columns else []
    key = ["last_update_id"] + ([t] if t else []) + tie
    m = depth.group_by(key, maintain_order=True).agg(pl.col("first_update_id").first())
    m = m.sort([t, *tie, "last_update_id"] if t else ["last_update_id"])
    prev = pl.col("last_update_id").shift(1)
    down = (pl.col("last_update_id") < prev).fill_null(False)
    brk = ((pl.col("first_update_id") != prev + _link_offset(venue)) & ~down).fill_null(False)
    got = m.select(brk.sum().alias("b"), down.sum().alias("r"))
    return int(got["b"].item() or 0), int(got["r"].item() or 0)


def chain_breaks(depth, venue: str) -> int:
    """Places where a message's first id doesn't follow the previous message's last id (a restart
    of the exchange's counter is not one)."""
    return _chain(depth, venue)[0]


def _between_main(merged):
    """Clamp the second recording's receive times between the main recording's on either side, in
    message order, never going back within a stretch they fill (a clock step can send a machine's
    clock back), so sorting by receive time keeps the messages' order."""
    pl = _pl()
    main_ts = pl.when(pl.col("source") == "main").then(pl.col("timestamp_ms"))
    lo = main_ts.forward_fill()
    hi = main_ts.backward_fill()
    ts = pl.col("timestamp_ms")
    run = (pl.col("source") == "main").cast(pl.Int64).cum_sum()
    rising = ts.cum_max().over(run)
    fixed = pl.when(pl.col("source") == "main").then(ts).otherwise(
        pl.max_horizontal(pl.min_horizontal(rising, hi.fill_null(rising)), lo.fill_null(rising)))
    return merged.with_columns(fixed.alias("timestamp_ms"))


def _write(df, out: Path):
    """The day's file, written whole before it replaces the old one; none left if the table is empty."""
    if not df.height:
        out.unlink(missing_ok=True)                    # an earlier merge's rows aren't today's
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.part")
    try:
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _same_place(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def merge_series(main: str | Path, second: str | Path, dest: str | Path, series: str, day: date) -> dict:
    pl = _pl()
    series = canonical_series(series)
    venue, symbol = split_series(series)
    by_rows = venue in NO_IDS
    main, second, dest = Path(main), Path(second), Path(dest)
    for src in (main, second):
        if _same_place(src, dest):
            raise ValueError(f"the output folder {dest} is an input recording: write the merge somewhere else")
    folder = _folder(venue, symbol)
    stats = {"series": series, "day": day.isoformat()}
    d0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    in_day = (pl.col("timestamp_ms") >= d0) & (pl.col("timestamp_ms") < d0 + 86_400_000)
    owned = _owner(d0)

    tables = ["depth", "snapshots", "trades", *(PERP_TABLES if venue in PERPS else ())]
    for table in tables:                    # a table folder linked into an input would be written over
        out = dest / table / venue / folder
        for src in (main, second):
            if out.exists() and (src / table / venue / folder).exists() and _same_place(out, src / table / venue / folder):
                raise ValueError(f"{out} is the input folder {src / table / venue / folder}: write the merge somewhere else")

    def read(root, table, cols, margin=MARGIN):
        df = _read_day(root, table, venue, folder, day, cols, margin)
        if df.height and table != "snapshots" and "exchange_ts" not in df.columns:
            raise ValueError(f"{root}: the {table} files for {series} on {day} have no exchange_ts column "
                             f"(recorded before 0.9.0?); the merge needs the exchange's time")
        return df.with_columns(pl.col("timestamp_ms").alias("_recv")) if df.height else df

    # ── book messages ────────────────────────────────────────────────────────────────────────
    # both read MARGIN wider than the day, so a message just across midnight is matched against both
    md = read(main, "depth", DEPTH_COLS)
    sd = read(second, "depth", DEPTH_COLS)
    # on the one day its own receive time falls on (owned falls back to it), whatever the offset
    stats["rows_second_without_time"] = sd.filter(~_has_time() & owned).height if sd.height else 0
    if by_rows:
        msg = ["last_update_id", "timestamp_ms"]                     # what one message is
        md = _row_keys(md) if md.height else md
        sd = _row_keys(sd) if sd.height else sd
        offset = _offset_by_rows(md, sd) if md.height and sd.height else None
    else:
        msg = BOOK_KEY
        md = _one_copy(md) if md.height else md
        sd = _one_copy(sd.filter(_has_time())) if sd.height else sd
        offset = clock_offset_ms(md, sd)
    stats["clock_offset_ms"] = offset
    shift = offset or 0
    if sd.height:
        sd = sd.with_columns(pl.col("timestamp_ms") + shift).filter(owned)
    if by_rows:
        have = set(md["_key"].drop_nulls().to_list()) if md.height else set()
        extra = sd.filter(pl.col("_key").is_not_null() & ~pl.col("_key").is_in(list(have))) if sd.height else sd
        md, extra = (x.drop("_key") if "_key" in x.columns else x for x in (md, extra))
    else:
        have = md.select(BOOK_KEY).unique() if md.height else None
        extra = sd.join(have, on=BOOK_KEY, how="anti") if sd.height and have is not None else sd
    md = md.filter(owned) if md.height else md
    if not by_rows:
        # the exchange's order; a main row with no exchange time stays where it arrived, after the one before it
        if md.height:
            # with no timed row at all, the receive time; rows without one come after the timed row
            # they inherit from, in the order they arrived
            md = md.with_columns(
                pl.when(_has_time()).then(pl.col("exchange_ts")).forward_fill().backward_fill()
                .fill_null(pl.col("_recv")).alias("_ord_ts"),
                pl.when(_has_time()).then(0).otherwise(pl.int_range(1, pl.len() + 1)).alias("_tie"))
        if extra.height:
            extra = extra.with_columns(pl.col("exchange_ts").alias("_ord_ts"), pl.lit(0).alias("_tie"))
    stats["messages_main"] = md.select(msg).n_unique() if md.height else 0
    stats["messages_second"] = extra.select(msg).n_unique() if extra.height else 0
    if by_rows:
        stats["counter_restarts"] = stats["breaks_main"] = None
    else:
        stats["breaks_main"], stats["counter_restarts"] = _chain(md, venue)
    stats["silences_main"] = silences(md)
    parts = [x.with_columns(pl.lit(src).alias("source")) for x, src in ((md, "main"), (extra, "second")) if x.height]
    depth = pl.DataFrame()
    if parts:
        depth = pl.concat(parts, how="diagonal_relaxed").with_row_index("_i")
        # the exchange's order: its time, then the id (Coinbase and Kraken: the id is that time);
        # within a message, the rows' own order. Files, receive clocks and restarts don't enter it.
        order = ["last_update_id", "timestamp_ms", "_i"] if by_rows else ["_ord_ts", "_tie", "last_update_id", "_i"]
        depth = _between_main(depth.sort(order)).drop("_i")
    stats["breaks_merged"] = None if by_rows else _chain(depth, venue)[0]
    stats["silences_merged"] = silences(depth)
    depth = depth.drop([c for c in ("_recv", "_ord_ts", "_tie") if c in depth.columns])
    md = md.drop([c for c in ("_ord_ts", "_tie") if c in md.columns])

    # ── snapshots ────────────────────────────────────────────────────────────────────────────
    ms = _read_day(main, "snapshots", venue, folder, day, SNAP_COLS)
    ss = _read_day(second, "snapshots", venue, folder, day, SNAP_COLS, MARGIN)
    snaps_extra = 0
    snaps = ms.with_columns(pl.lit("main").alias("source")) if ms.height else pl.DataFrame()
    if ss.height:
        ss = ss.filter(in_day).with_columns(pl.col("timestamp_ms") + shift)   # its own clock decides its day
        main_times = sorted(md["timestamp_ms"].unique().to_list()) if md.height else []
        keep = [t for t in ss["timestamp_ms"].unique(maintain_order=True).to_list() if _quiet(main_times, t, GAP_MS)]
        if keep:
            add = ss.filter(pl.col("timestamp_ms").is_in(keep)).with_columns(pl.lit("second").alias("source"))
            snaps_extra = add["timestamp_ms"].n_unique()
            snaps = pl.concat([x for x in (snaps, add) if x.height], how="diagonal_relaxed").sort(
                "timestamp_ms", maintain_order=True)
    stats["snapshots_second"] = snaps_extra

    # ── trades: one per trade id in each recording, the main's where both have it ───────────────
    def one_each(t):
        if not t.height:
            return t
        return t.filter(pl.col("trade_id").is_null() | pl.col("trade_id").is_first_distinct())
    mt = one_each(read(main, "trades", TRADE_COLS))
    st = one_each(read(second, "trades", TRADE_COLS))
    stats["trades_second"] = stats["trades_second_without_id"] = 0
    seen = set(mt["trade_id"].drop_nulls().to_list()) if mt.height else set()
    mt = mt.filter(owned) if mt.height else mt
    trades = mt.with_columns(pl.lit("main").alias("source")) if mt.height else pl.DataFrame()
    if st.height:
        st = st.with_columns(pl.col("timestamp_ms") + shift).filter(owned)
        stats["trades_second_without_id"] = st.filter(pl.col("trade_id").is_null()).height
        add = st.filter(pl.col("trade_id").is_not_null() & ~pl.col("trade_id").is_in(list(seen)))
        stats["trades_second"] = add.height
        if add.height:
            trades = pl.concat([x for x in (trades, add.with_columns(pl.lit("second").alias("source"))) if x.height],
                               how="diagonal_relaxed").sort("timestamp_ms", maintain_order=True)
    stats["trades_main"] = mt.height
    trades = trades.drop([c for c in ("_recv",) if c in trades.columns])

    # ── perpetuals: funding, settlements, liquidations, open interest ─────────────────────────────
    perps = {}
    if venue in PERPS:
        for table, (cols, how, core, extra_cols) in PERP_TABLES.items():
            # settled funding is history: the main's copy can have arrived days before the second's
            mp = read(main, table, cols, SETTLE_LOOKBACK if table == "funding_settlements" else MARGIN)
            sp = read(second, table, cols)
            mp = mp if "exchange_ts" in mp.columns else pl.DataFrame()      # _read_day's empty frame
            sp = sp if "exchange_ts" in sp.columns else pl.DataFrame()
            if sp.height:
                sp = sp.with_columns(pl.col("timestamp_ms") + shift)
            # settlements are history fetched later: their day is when they were received
            own = _owner(d0, by_exchange_time=(table != "funding_settlements"))
            merged = _merge_perp(mp, sp, how, core, extra_cols)          # both wide: matched across midnight
            perps[table] = merged.filter(own).drop("_recv") if merged.height else merged
            stats[f"{table}_main"] = mp.filter(own).height if mp.height else 0
            stats[f"{table}_second"] = perps[table].filter(pl.col("source") == "second").height if merged.height else 0
            stats[f"{table}_second_without_time"] = sp.filter(own & ~_has_time()).height if sp.height else 0

    for table, df in (("depth", depth), ("snapshots", snaps), ("trades", trades), *perps.items()):
        _write(df, dest / table / venue / folder / f"{day.isoformat()}.parquet")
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
