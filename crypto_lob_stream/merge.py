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
                arrived behind (before the first, if it arrived before any), all the levels of one
                such message together. A second-recording row with no exchange time can't be
                matched: it is left out and counted.
                Coinbase and Kraken have no ids (their last_update_id is the exchange's message
                time, in ms), and no per-message checksum is kept, so a book row is matched by
                what it says: exchange time, side, price and size, the n-th such row in each
                recording matching the n-th in the other. That doesn't depend on how each
                machine grouped the rows into messages. Rows with no exchange time are left out
                and counted, as above.
  trades        by the exchange's trade id, the same way, one per id in each recording. A
                second-recording trade with no id can't be matched, so it is left out and counted.
  files         a row in both an hour's flush file and the day's file counts once, in the day's
                file's place; a row only a flush file has goes where it arrived. A row that
                genuinely repeats within one file (Kraken gives every row of a packet one
                receive time) stays repeated.
  days          a copy on time (received within LATE_MS of the exchange's time, by its own
                machine's clock; settled funding, history fetched later, within SETTLE_LOOKBACK)
                belongs to the day of the exchange's time, which every such copy of the message
                shares, in both recordings and every day's merge. Both recordings are read MARGIN
                before the day and far enough after it to hold every copy on time, so they are
                matched across midnight. A late copy, in either recording, belongs to the day it
                arrived, and isn't written where a merged day from its exchange day to the day
                before already holds its message, matched as that table is within a day (so merge
                days in order, as merge_days does); a copy received before its exchange time by
                more than LATE_MS goes by the day it arrived too. Each day also records, under
                dest/_ahead, what it took with an exchange time on a later day, and later days
                check those files, however far a clock was behind. Each message is written once, by the first day
                to take any copy of it, whatever the lateness. A row with no exchange time goes by
                the day it arrived.
  snapshots     the main recording's; a second-recording snapshot only inside a stretch where
                the main one has no message for longer than GAP_MS, to start the book again there.
  perpetuals    funding, settled funding and liquidations are pushed by the exchange, so both
                machines receive the same messages: a row is matched by what it says (exchange
                time and values), each main row at most once, as many as can be (exact matches
                first among those). A row from an older recorder lacks the newer columns; it
                matches on the others. Open interest is polled, each machine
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
LATE_MS = 60_000        # a copy received within this of its exchange time is on time: its exchange day's
SETTLE_LOOKBACK = timedelta(days=4)   # settled funding, history fetched days later: on time within this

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


def _read_day(root: Path, table: str, venue: str, folder: str, day: date, cols, margin=timedelta(0), after=None):
    """The rows received on `day`, `margin` earlier and `after` (default `margin`) later, each
    file's rows in their own order. A row can be in an hour's flush file and in the day's file: the
    day's file keeps its copy, in its place, and the flush file's copy is dropped (as many times as
    the day's file has the row, so a row that genuinely repeats within one file, as Kraken gives
    every row of a packet one receive time, stays repeated). A row only a flush file has (one
    saved after the day's file was made) is placed by when it arrived. Rows come back in arrival
    order, which decides which delivery is the first; the written order of messages is the
    exchange's, not this one."""
    pl = _pl()
    after = margin if after is None else after
    d0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - margin
    hours = 24 + (margin + after).total_seconds() / 3600
    idx = _index(root / table / venue / folder)
    flush, daily = idx
    first, last = d0.date() - timedelta(days=1), (d0 + timedelta(hours=hours)).date() + timedelta(days=1)
    paths = list(dict.fromkeys([p for d, p in sorted(daily.items()) if first <= d <= last]
                               + [p for p in _files_for(idx, d0, hours) if p not in daily.values()]))
    days_files = set(daily.values())
    parts = []
    for k, path in enumerate(paths):
        df = _read_hour([path], d0, cols, hours)
        if df.height:
            parts.append(df.with_columns(pl.int_range(pl.len()).over(df.columns).alias("_rep"),
                                         pl.col("timestamp_ms").cum_max().alias("_arr"),
                                         pl.lit(k).alias("_file"), pl.int_range(pl.len()).alias("_row"),
                                         pl.lit(path in days_files).alias("_days")))
    if not parts:
        return pl.DataFrame(schema={c: pl.Int64 for c in ("timestamp_ms",)})
    df = pl.concat(parts, how="diagonal_relaxed")
    same = [c for c in df.columns if c not in ("_arr", "_file", "_row", "_days")]      # the row, and which repeat
    days_rows, flush_rows = df.filter(pl.col("_days")), df.filter(~pl.col("_days"))
    if days_rows.height and flush_rows.height:               # the same row, nulls and all, by its hash
        h = pl.struct(same).hash()
        flush_rows = flush_rows.filter(~h.is_in(days_rows.select(h.alias("_h"))["_h"].implode()))
    flush_rows = flush_rows.sort(["_arr", "_file", "_row"]).unique(subset=same, keep="first", maintain_order=True)
    # in arrival order across files (each file's own order kept: rows by the running maximum of the
    # receive time within their file), so the first copy of anything read is the first that arrived
    df = pl.concat([x for x in (days_rows, flush_rows) if x.height], how="diagonal_relaxed").sort(["_arr", "_file", "_row"])
    return df.drop("_rep", "_arr", "_file", "_row", "_days")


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
    return depth.with_columns(n.alias("_n")).with_columns(
        pl.when(_has_time()).then(pl.struct(*what, "_n").hash()).alias("_key"))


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


DAY_MS = 86_400_000


def _late_ms(table: str) -> int:
    """How long after its exchange time a copy can arrive and still count as on time."""
    return int(SETTLE_LOOKBACK.total_seconds() * 1000) if table == "funding_settlements" else LATE_MS


def _after(table: str) -> timedelta:
    """How far past the day's end its read goes: far enough to hold every copy on time for the day."""
    return max(MARGIN, timedelta(milliseconds=_late_ms(table)))


def _on_time(late_ms: int):
    """The copy arrived at most late_ms after the exchange's time and at most LATE_MS before it (by its
    own machine's clock, _recv). Earlier than that is a clock behind, however long late_ms is (four
    days for settled funding): such a copy goes by the day it arrived and the side files under
    dest/_ahead, since the exchange day's read starts only MARGIN before midnight."""
    pl = _pl()
    gap = pl.col("_recv") - pl.col("exchange_ts")
    return _has_time() & (gap >= -LATE_MS) & (gap <= late_ms)


def _in(t, d0: int):
    return (t >= d0) & (t < d0 + DAY_MS)


def _owner(d0: int, late_ms: int = LATE_MS):
    """The day a main-recording row belongs to: a copy on time belongs to its exchange time's day,
    which every copy on time of the message shares; a late one, or one with no exchange time, to
    the day it arrived (_recv, as its own machine wrote it). The same whichever day's merge asks."""
    pl = _pl()
    t = pl.when(_on_time(late_ms)).then(pl.col("exchange_ts")).otherwise(pl.col("_recv"))
    return _in(t, d0)


def _second_owner(d0: int, late_ms: int = LATE_MS):
    """The second recording's copies on time that a day takes, by their exchange time's day. A late
    copy goes by the day it arrived, unless an earlier merged day holds its message (_written_before)."""
    pl = _pl()
    return _on_time(late_ms) & _in(pl.col("exchange_ts"), d0)


def _late(late_ms: int):
    """A copy with an exchange time that arrived more than late_ms after it."""
    return _has_time() & ~_on_time(late_ms)


def _written_before(df, dest, table, venue, folder, day, late_ms, how, key, extra=(), root=None) -> list:
    """Of the copies in df (a row number _ri), the ones an earlier merged day already holds. Merging
    days in order (merge_days does), each message is written once, by the first day to take any copy
    of it, whatever the lateness or the clocks. Two cases:
      late     a copy that arrived after its exchange time by more than late_ms goes by the day it
               arrived: checked against every merged day from the day before its exchange day (a
               copy received early, by a clock behind, is written there) to the day before this one,
               reading only rows with exchange times from the earliest late copy's on
      early    a copy received before its exchange time by more than late_ms (its recorder's clock
               behind) goes by the day it arrived, which can be any day before its exchange day.
               Each day's merge also writes, under dest/_ahead/written, the rows it took whose
               exchange time is on a later day (few); every copy of a day with an exchange time on
               that day or later (two early copies can come on different days) is checked against
               those files of all earlier days, however far the clock was behind
    Matched the way the table is matched within a day:
      key      the same key (book messages by id and exchange time, trades by trade id; 0 is no id)
      rows     row by row by content, counting occurrences: an earlier day holding a row twice
               accounts for two copies of it, not every one (Coinbase and Kraken books). A row's
               occurrence (_n) already counts its own recording's copies received on earlier days
               (_earlier_occurrences, before the two recordings are matched), so a repeat a day
               later isn't taken for the first
      content  one to one as _match_rows matches, the newer columns equal or empty (perpetuals).
               With `root` (the copies' own recording; liquidations), the copies it received
               earlier, from the earliest late copy's exchange day to the day before this one, are
               matched to the earlier output first: a late copy matches only what they leave, so a
               genuine repeat isn't taken for the first. Not for settled funding: a settlement
               fetched again is a refetch, not a repeat
    """
    pl = _pl()
    if not df.height or "exchange_ts" not in df.columns:
        return []
    ex = pl.col("exchange_ts").cast(pl.Int64)
    d0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    usable = _has_time() & pl.all_horizontal([pl.col(k).is_not_null() for k in key])
    if "trade_id" in key:
        usable = usable & (pl.col("trade_id").cast(pl.String) != "0")
    drop = set()
    late = df.filter(usable & _late(late_ms) & (ex < d0))
    if late.height:
        since = late.select(ex.min()).item()
        first = datetime.fromtimestamp(since / 1000, timezone.utc).date()
        held = [_written(dest, table, venue, folder, d, key, extra, since=since) for d in _span(first, day)]
        # the ordinary outputs read above cover first onwards; the side files, only the days before it
        held.append(_ahead(dest, "written", table, venue, folder, first, since, d0))
        own = None
        if root is not None:
            cols = [*key, *extra]
            own = [x for x in (_read_day(Path(root), table, venue, folder, d, PERP_TABLES[table][0]) for d in _span(first, day))
                   if x.height and "exchange_ts" in x.columns]
            own = [x.filter(ex >= since).select([c for c in cols if c in x.columns]) for x in own]
        drop |= _held(late, held, how, key, extra, own)
    # every copy with an exchange time today or later: an earlier day may have taken one ahead
    ahead = df.filter(usable & (ex >= d0))
    if ahead.height:
        lo, hi = ahead.select(ex.min()).item(), ahead.select(ex.max()).item() + 1
        drop |= _held(ahead, [_ahead(dest, "written", table, venue, folder, day, lo, hi)], how, key, extra)
    return sorted(drop)


def _ahead(dest, kind, table, venue, folder, day, lo, hi):
    """What the merges of days before `day` recorded under dest/_ahead/<kind> (rows with an exchange
    time after their own day), exchange times in [lo, hi); None if there is none."""
    pl = _pl()
    root = Path(dest) / "_ahead" / kind / table / venue / folder
    files = sorted(f for f in root.glob("*.parquet") if f.stem < day.isoformat()) if root.is_dir() else []
    if not files:
        return None
    ex = pl.col("exchange_ts").cast(pl.Int64)
    return pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed").filter(
        (ex >= lo) & (ex < hi)).collect()


def _span(first: date, day: date) -> list:
    out, d = [], first
    while d < day:
        out.append(d)
        d += timedelta(days=1)
    return out


def _written(dest, table, venue, folder, d, key, extra, since=None):
    """What the merge wrote for day d (key and newer columns), only exchange times from `since` on."""
    pl = _pl()
    f = Path(dest) / table / venue / folder / f"{d.isoformat()}.parquet"
    if not f.exists():
        return None
    got = pl.scan_parquet(f)
    names = got.collect_schema().names()
    if any(k not in names for k in key):
        return None
    if since is not None:
        got = got.filter(pl.col("exchange_ts").cast(pl.Int64) >= since)
    return got.select([c for c in (*key, *extra) if c in names]).collect()


def _held(cand, held, how, key, extra, own=None) -> set:
    """The _ri of the rows of cand that `held` (frames merged days wrote) already has. For content,
    `own` (frames of cand's own recording's earlier copies) is matched to `held` first, and cand
    only to what is left."""
    pl = _pl()
    held = [h for h in held if h is not None and h.height]
    if not held:
        return set()
    held = pl.concat(held, how="diagonal_relaxed").drop_nulls(list(key))
    held = held.with_columns([pl.col(k).cast(cand.schema[k]) for k in key])
    if how == "key":
        return set(cand.join(held.select(key).unique(), on=list(key), how="semi")["_ri"].to_list())
    if how == "rows":
        counts = held.group_by(list(key)).agg(pl.len().alias("_c"))
        return set(cand.join(counts, on=list(key), how="inner").filter(pl.col("_n") < pl.col("_c"))["_ri"].to_list())
    cols_x = [c for c in extra if c in cand.columns or c in held.columns]
    fill = lambda x: x.with_columns([pl.lit(None).alias(c) for c in cols_x if c not in x.columns])  # noqa: E731
    pool = {}
    for row in fill(held).select(*key, *cols_x).iter_rows():
        pool.setdefault(row[:len(key)], []).append(row[len(key):])
    for x in own or ():
        if not x.height:
            continue
        x = fill(x.with_columns([pl.col(k).cast(cand.schema[k]) for k in key]))
        earlier = {}
        for row in x.select(*key, *cols_x).iter_rows():
            earlier.setdefault(row[:len(key)], []).append(row[len(key):])
        for c, rs in earlier.items():
            if c in pool:
                taken = _assign(pool[c], rs)                  # the written rows they account for
                pool[c] = [v for j, v in enumerate(pool[c]) if j not in taken]
    groups = {}
    for r in fill(cand).select("_ri", *key, *cols_x).rows():
        groups.setdefault(r[1:1 + len(key)], []).append(r)
    drop = set()
    for c, rs in groups.items():
        for i in _assign([r[1 + len(key):] for r in rs], pool.get(c, [])):
            drop.add(rs[i][0])
    return drop


def _earlier_occurrences(depth, root, dest, rec, venue, folder, day):
    """Coinbase and Kraken books (rows with _n from _row_keys, receive times as `rec`'s machine wrote
    them): each row's _n raised by how many copies of that row the same recording received on earlier
    days, before this day's read began (MARGIN before midnight), and its _key made again. Two kinds:
    copies received between an earlier exchange day and this day (read from `root`, only for late
    rows of an earlier exchange day), and copies received before their exchange day (the side files
    under dest/_ahead/received, from every earlier day). Done before the recordings are matched, so
    occurrences line up across days and recordings alike."""
    pl = _pl()
    key = ["last_update_id", "side", "price", "quantity"]
    if not depth.height:
        return depth
    d0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    start = d0 - int(MARGIN.total_seconds() * 1000)
    ex = pl.col("exchange_ts").cast(pl.Int64)
    seen = []
    late = depth.filter(_late(LATE_MS) & (ex < d0))
    first = day                                       # the raw scan reads first onwards, the side files before
    if late.height:
        first = datetime.fromtimestamp(late.select(ex.min()).item() / 1000, timezone.utc).date()
        for d in _span(first, day):
            got = _read_day(root, "depth", venue, folder, d, DEPTH_COLS)
            if got.height and all(k in got.columns for k in key):
                seen.append(got.filter(pl.col("timestamp_ms") < start).select(key))
    early = _ahead(dest, "received", "depth", venue, folder, first, -(2**62), 2**62)
    if early is not None and early.height:
        seen.append(early.filter((pl.col("_rec") == rec) & (pl.col("timestamp_ms") < start)).select(key))
    seen = [x for x in seen if x.height]
    if not seen:
        return depth
    counts = pl.concat(seen, how="vertical_relaxed").group_by(key).agg(pl.len().alias("_e"))
    counts = counts.with_columns([pl.col(k).cast(depth.schema[k]) for k in key])
    timed = _has_time()
    return (depth.with_row_index("_o").join(counts, on=key, how="left").sort("_o")
            .with_columns(pl.when(timed).then(pl.col("_n") + pl.col("_e").fill_null(0)).otherwise(pl.col("_n"))
                          .alias("_n"))
            .with_columns(pl.when(timed).then(pl.struct(*key, "_n").hash()).alias("_key"))
            .drop("_e", "_o"))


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
    groups = {}
    for i, row in enumerate(rows):
        if keep[i]:
            groups.setdefault(row[:len(core)], []).append(i)
    for c, idx in groups.items():
        for i in _assign([rows[i][len(core):] for i in idx], pool.get(c, [])):
            keep[idx[i]] = False                              # matched: the main recording has it
    return second_df.filter(pl.Series(keep, dtype=pl.Boolean)) if rows else second_df


def _assign(second, main) -> set:
    """Which of `second` (tuples of the newer columns) are matched, one to one, to `main`: the most
    matches there are, and among those the most exact ones (equal throughout); a loose match is
    equal wherever neither is empty. Successive cheapest augmenting paths (an exact match costs 0,
    a loose one 1), which gives the cheapest assignment for each number of matches."""
    def cost(e, x):
        if e == x:
            return 0
        return 1 if all(a is None or b is None or a == b for a, b in zip(e, x, strict=True)) else None
    n, m = len(second), len(main)
    c = [[cost(main[j], second[i]) for j in range(m)] for i in range(n)]
    ms, mm = [-1] * n, [-1] * m
    while True:
        inf = float("inf")
        ds, dm = [0 if ms[i] == -1 else inf for i in range(n)], [inf] * m
        ps, pm = [-1] * n, [-1] * m
        for _ in range(n + m + 1):                            # Bellman-Ford over the residual graph
            moved = False
            for i in range(n):
                if ds[i] == inf:
                    continue
                for j in range(m):
                    if c[i][j] is not None and ms[i] != j and ds[i] + c[i][j] < dm[j]:
                        dm[j], pm[j], moved = ds[i] + c[i][j], i, True
            for j in range(m):
                i = mm[j]
                if i != -1 and dm[j] != inf and dm[j] - c[i][j] < ds[i]:
                    ds[i], ps[i], moved = dm[j] - c[i][j], j, True
            if not moved:
                break
        free = [j for j in range(m) if mm[j] == -1 and dm[j] != inf]
        if not free:
            return {i for i in range(n) if ms[i] != -1}
        j = min(free, key=lambda j: dm[j])
        while True:                                           # flip the path back to a free second row
            i = pm[j]
            back = ps[i]                                      # the main row i was matched to, or -1
            ms[i], mm[j] = j, i
            if back == -1:
                break
            j = back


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
    owned, second_owned, arrived = _owner(d0), _second_owner(d0), _in(pl.col("_recv"), d0)

    tables = ["depth", "snapshots", "trades", *(PERP_TABLES if venue in PERPS else ())]
    for table in tables:                    # a table folder linked into an input would be written over
        out = dest / table / venue / folder
        for src in (main, second):
            if out.exists() and (src / table / venue / folder).exists() and _same_place(out, src / table / venue / folder):
                raise ValueError(f"{out} is the input folder {src / table / venue / folder}: write the merge somewhere else")

    def read(root, table, cols):
        df = _read_day(root, table, venue, folder, day, cols, MARGIN, _after(table))
        if df.height and table != "snapshots" and "exchange_ts" not in df.columns:
            raise ValueError(f"{root}: the {table} files for {series} on {day} have no exchange_ts column "
                             f"(recorded before 0.9.0?); the merge needs the exchange's time")
        return df.with_columns(pl.col("timestamp_ms").alias("_recv")) if df.height else df

    def held_before(df, table, late, how, key, extra=(), root=None):
        """df without the copies whose message an earlier merged day holds; and how many."""
        if not df.height:
            return df, 0
        df = df.with_row_index("_ri")
        drop = _written_before(df, dest, table, venue, folder, day, late, how, key, extra, root)
        return df.filter(~pl.col("_ri").is_in(drop)).drop("_ri"), len(drop)

    # ── book messages ────────────────────────────────────────────────────────────────────────
    # both read MARGIN wider than the day, so a message just across midnight is matched against both
    md = read(main, "depth", DEPTH_COLS)
    sd = read(second, "depth", DEPTH_COLS)
    # counted on the one day each arrived on, by its own clock, whatever the offset
    stats["rows_second_without_time"] = sd.filter(~_has_time() & arrived).height if sd.height else 0
    stats["rows_second_late"] = sd.filter(_has_time() & ~_on_time(LATE_MS) & arrived).height if sd.height else 0
    if by_rows:
        msg = ["last_update_id", "timestamp_ms"]                     # what one message is
        md, sd = (_row_keys(x) if x.height else x for x in (md, sd))
        ahead_received = [x.filter(arrived & (pl.col("exchange_ts").cast(pl.Int64) >= d0 + DAY_MS))
                          .select("last_update_id", "side", "price", "quantity", "exchange_ts", "timestamp_ms")
                          .with_columns(pl.lit(rec).alias("_rec"))
                          for x, rec in ((md, "main"), (sd, "second")) if x.height and "exchange_ts" in x.columns]
        md = _earlier_occurrences(md, main, dest, "main", venue, folder, day) if md.height else md
        sd = _earlier_occurrences(sd, second, dest, "second", venue, folder, day) if sd.height else sd
        offset = _offset_by_rows(md, sd) if md.height and sd.height else None
    else:
        msg = BOOK_KEY
        md = _one_copy(md) if md.height else md
        sd = _one_copy(sd.filter(_has_time())) if sd.height else sd
        offset = clock_offset_ms(md, sd)
    stats["clock_offset_ms"] = offset
    shift = offset or 0
    if sd.height:
        sd = sd.with_columns(pl.col("timestamp_ms") + shift).filter(second_owned | (_late(LATE_MS) & arrived))
    if by_rows:
        have = set(md["_key"].drop_nulls().to_list()) if md.height else set()
        extra = sd.filter(pl.col("_key").is_not_null() & ~pl.col("_key").is_in(list(have))) if sd.height else sd
        md, extra = (x.drop([c for c in ("_key",) if c in x.columns]) for x in (md, extra))
    else:
        have = md.select(BOOK_KEY).unique() if md.height else None
        extra = sd.join(have, on=BOOK_KEY, how="anti") if sd.height and have is not None else sd
    md = md.filter(owned) if md.height else md
    book_how, book_key = ("rows", ["last_update_id", "side", "price", "quantity"]) if by_rows else ("key", BOOK_KEY)
    md, stats["rows_main_late_written_before"] = held_before(md, "depth", LATE_MS, book_how, book_key)
    extra, stats["rows_second_late_found_elsewhere"] = held_before(extra, "depth", LATE_MS, book_how, book_key)
    if not by_rows:
        # the exchange's order; a main row with no exchange time stays where it arrived, after the one before it
        if md.height:
            # a row without an exchange time goes after the timed row it arrived behind; before the
            # first timed row, if it arrived before any; if none has one, by the latest receive time
            # so far, so a clock set back can't reorder what arrived in order. All
            # the rows of one such message (one id, one receive time, arrived together) share one
            # arrival number, so it stays one message
            timed = pl.when(_has_time()).then(pl.col("exchange_ts"))
            untimed = ~_has_time()
            new = ((pl.col("last_update_id") != pl.col("last_update_id").shift())
                   | (pl.col("_recv") != pl.col("_recv").shift()) | (untimed != untimed.shift())).fill_null(True)
            md = md.with_columns(new.cum_sum().cast(pl.Int64).alias("_msg"), timed.forward_fill().is_null().alias("_lead"))
            md = md.with_columns(
                timed.forward_fill().backward_fill().fill_null(pl.col("_recv").cum_max()).alias("_ord_ts"),
                pl.when(_has_time()).then(0)
                .when(pl.col("_lead")).then(pl.col("_msg") - pl.col("_msg").max() - 1)
                .otherwise(pl.col("_msg")).alias("_tie")).drop("_msg", "_lead")
        if extra.height:
            extra = extra.with_columns(pl.col("exchange_ts").alias("_ord_ts"), pl.lit(0).alias("_tie"))
    if by_rows or not md.height:
        stats["messages_main"] = md.select(msg).n_unique() if md.height else 0
    else:                                       # untimed messages by their arrival number, never collapsed
        stats["messages_main"] = (md.filter(_has_time()).select(BOOK_KEY).n_unique()
                                  + md.filter(~_has_time()).select("_tie").n_unique())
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
    depth = depth.drop([c for c in ("_recv", "_ord_ts", "_tie", "_n") if c in depth.columns])
    md = md.drop([c for c in ("_ord_ts", "_tie", "_n") if c in md.columns])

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
    # a trade id is a trade's identity only where there is one: null or 0 (what Coinbase and Kraken
    # record for none) is no id, and such trades are never taken for one another
    has_id = pl.col("trade_id").is_not_null() & (pl.col("trade_id").cast(pl.String) != "0")

    def one_each(t):
        if not t.height:
            return t
        return t.filter(~has_id | pl.col("trade_id").is_first_distinct())
    mt = one_each(read(main, "trades", TRADE_COLS))
    st = one_each(read(second, "trades", TRADE_COLS))
    stats["trades_second"] = stats["trades_second_without_id"] = 0
    seen = set(mt.filter(has_id)["trade_id"].to_list()) if mt.height else set()
    mt = mt.filter(owned) if mt.height else mt
    mt, stats["trades_main_late_written_before"] = held_before(mt, "trades", LATE_MS, "key", ["trade_id"])
    trades = mt.with_columns(pl.lit("main").alias("source")) if mt.height else pl.DataFrame()
    stats["trades_second_late"] = st.filter(_has_time() & ~_on_time(LATE_MS) & arrived).height if st.height else 0
    stats["trades_second_late_found_elsewhere"] = 0
    if st.height:
        # on time by the exchange's day; late, or with no exchange time but an id, by the day it arrived
        st = st.with_columns(pl.col("timestamp_ms") + shift).filter(
            second_owned | ((_late(LATE_MS) | ~_has_time()) & arrived))
        stats["trades_second_without_id"] = st.filter(~has_id).height
        add = st.filter(has_id & ~pl.col("trade_id").is_in(list(seen)))
        add, stats["trades_second_late_found_elsewhere"] = held_before(add, "trades", LATE_MS, "key", ["trade_id"])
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
            # both read far enough past the day for every copy on time (settled funding is history,
            # fetched up to SETTLE_LOOKBACK after the payment)
            late = _late_ms(table)
            mp = read(main, table, cols)
            sp = read(second, table, cols)
            mp = mp if "exchange_ts" in mp.columns else pl.DataFrame()      # _read_day's empty frame
            sp = sp if "exchange_ts" in sp.columns else pl.DataFrame()
            stats[f"{table}_second_without_time"] = sp.filter(arrived & ~_has_time()).height if sp.height else 0
            stats[f"{table}_second_late"] = sp.filter(arrived & _has_time() & ~_on_time(late)).height if sp.height else 0
            if sp.height:
                sp = sp.with_columns(pl.col("timestamp_ms") + shift).filter(
                    _second_owner(d0, late) | (_late(late) & arrived))
            # the second's rows of the day are matched against every main row read: across midnight too
            merged = _merge_perp(mp, sp, how, core, extra_cols)
            if merged.height:
                merged = merged.filter((pl.col("source") == "second") | _owner(d0, late))
                gone = {"main": 0, "second": 0}
                if how == "content":                            # matched as within a day: newer columns too
                    kept = []
                    for src in ("main", "second"):
                        part, gone[src] = held_before(merged.filter(pl.col("source") == src), table, late,
                                                      "content", core, extra_cols,
                                                      {"main": main, "second": second}[src]
                                                      if table == "liquidations" else None)
                        kept.append(part)
                    merged = pl.concat([x for x in kept if x.height], how="diagonal_relaxed").sort(
                        "timestamp_ms", maintain_order=True) if any(x.height for x in kept) else merged.clear()
                stats[f"{table}_main_late_written_before"] = gone["main"]
                stats[f"{table}_second_late_found_elsewhere"] = gone["second"]
                merged = merged.drop("_recv")
            else:
                stats[f"{table}_main_late_written_before"] = stats[f"{table}_second_late_found_elsewhere"] = 0
            perps[table] = merged
            stats[f"{table}_main"] = perps[table].filter(pl.col("source") == "main").height if merged.height else 0
            stats[f"{table}_second"] = perps[table].filter(pl.col("source") == "second").height if merged.height else 0

    ahead_end = d0 + DAY_MS
    for table, df in (("depth", depth), ("snapshots", snaps), ("trades", trades), *perps.items()):
        _write(df, dest / table / venue / folder / f"{day.isoformat()}.parquet")
        # what this day took with an exchange time on a later day (a clock behind): later days look here
        ahead = df.filter(pl.col("exchange_ts").cast(pl.Int64) >= ahead_end) \
            if df.height and "exchange_ts" in df.columns and table != "snapshots" else pl.DataFrame()
        _write(ahead, dest / "_ahead" / "written" / table / venue / folder / f"{day.isoformat()}.parquet")
    received = pl.concat(ahead_received, how="vertical_relaxed") if by_rows and ahead_received else pl.DataFrame()
    _write(received, dest / "_ahead" / "received" / "depth" / venue / folder / f"{day.isoformat()}.parquet")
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
