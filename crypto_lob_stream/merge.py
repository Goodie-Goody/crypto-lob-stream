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
                perpetuals, OKX spot and perpetuals): a book message is its update id
                (last_update_id: Binance and Bybit u, OKX seqId). Every id the main recording has
                is taken from it; an id only the second has is taken from the second.
                The exchange can start its counter again, so an id names a message only within
                its epoch: in each recording, in the order the messages arrived, a new epoch
                starts where an id falls below the one before (unless it is one the recording
                already had, followed by higher ones or by nothing: the same message delivered
                again, dropped). Each epoch of the second recording is the main epoch it shares
                the most ids with at about the same time (within SAME_MS); one the main
                recording lacks keeps its place by time. The clock offset uses only ids each
                recording has in one epoch. A message delivered twice in one recording is kept
                once, as it first arrived.
                Coinbase and Kraken have no ids (their last_update_id is the exchange's message
                time, in ms), and no per-message checksum is kept, so a book row is matched by
                what it says: exchange time, side, price and size, the n-th such row in each
                recording matching the n-th in the other. That doesn't depend on how each
                machine grouped the rows into messages. A second-recording row with no exchange
                time (its time didn't parse, so its id is that machine's clock) can't be matched,
                so it is left out and counted.
  trades        by the exchange's trade id, the same way, one per id in each recording. A
                second-recording trade with no id can't be matched, so it is left out and counted.
  files         rows are read in the order they arrived: each file's own order, files placed
                among each other by receive time, so a flush file saved late lands where its rows
                belong. A row in both an hour's flush file and the day's file counts once; a row
                that genuinely repeats within one file (Kraken gives every row of a packet one
                receive time) stays repeated.
  days          both recordings are read MARGIN past each end of the day, so a message just
                across midnight is matched against both. Which day a row is written to is
                decided by the exchange's time where it has one (else the receive time), the
                same for every day's merge whatever offset each measured: a message near
                midnight goes to one day, never both or neither.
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
                kept between the main recording's messages on either side, and never going back
                within a stretch they fill (a clock step can send a machine's clock back), so the
                order the export sorts by is the update ids' order. The offset is reported.

From the command line, for several series and days:

    crypto-lob-stream merge --main main/data --second second/data --out merged \
        --series binance_futures.BTCUSDT kraken.BTCUSD --start 2026-12-18 --end 2026-12-26

Returns counts: messages and trades from each recording, the clock offset, the counter's
restarts in the main recording, the breaks in the update-id chain before and after (within each
epoch) (a break the second recording filled is gone; one both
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
MARGIN = timedelta(minutes=2)    # both recordings are read this much wider than the day
OI_GAP_MS = 60_000      # open interest: the second's readings only where the main has none this long
SAME_MS = 1_000         # one message in both recordings, on main's clock, arrives this close in time

# perpetual tables: (columns, how they are merged, the columns that say what a row is, and those
# only newer recorders write: a row from an older file has them empty, and still matches)
PERP_TABLES = {
    "funding": (FUNDING_SCHEMA.names, "content", ["exchange_ts", "mark_price", "funding_rate"], ["next_funding_ms"]),
    "funding_settlements": (FUNDING_SETTLEMENT_SCHEMA.names, "content", ["exchange_ts", "funding_rate"], []),
    "liquidations": (LIQUIDATION_SCHEMA.names, "content", ["exchange_ts", "side", "price", "quantity"],
                     ["order_type", "time_in_force", "order_status", "avg_price", "last_filled_qty", "filled_qty_cum"]),
    "open_interest": (OPEN_INTEREST_SCHEMA.names, "gap", None, None),
}


def _folder(venue: str, symbol: str) -> str:
    return venue_symbol(venue, symbol) if venue in SPOT_PAPER else native_symbol(venue, symbol)


def _read_day(root: Path, table: str, venue: str, folder: str, day: date, cols, margin=timedelta(0)):
    """The rows received on `day`, `margin` wider on each side, in the order they arrived.

    Within a file the rows are in arrival order (a clock step can make receive times go back, but
    never the order). Across files, a row goes where its receive time puts it, so a flush file saved
    late lands among the day file's rows where it belongs: rows are ordered by the running maximum of
    the receive time within their own file, which keeps each file's own order.

    A row can be in an hour's flush file and in the day's file: across files it is kept as many
    times as the file holding it most often has it, so the overlap counts once and a row that
    genuinely repeats within one file (Kraken gives every row of a packet one receive time) stays."""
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
    df = pl.concat(parts, how="diagonal_relaxed").sort(["_arr", "_file", "_row"])
    keep = [c for c in df.columns if c not in ("_arr", "_file", "_row")]
    return df.unique(subset=keep, keep="first", maintain_order=True).drop("_rep", "_arr", "_file", "_row")


def _epochs(depth):
    """Venues with ids: the exchange's counter can start again (a restart on its side), so an id
    names a message only within its epoch. In arrival order the ids only rise from message to
    message (one connection at a time, and a reconnect carries on the exchange's counter), so:

      a repeat     an id below the one before it that this recording already had, followed by a
                   higher one again or by nothing (the day's last message), is the same message
                   delivered again: dropped, its first delivery kept
      a restart    any other id below the one before it: the next epoch starts there

    Returns the rows with an _epoch column (0, 1, ...) and a _msg column (the message's place in
    arrival order), repeats dropped."""
    pl = _pl()
    rows = depth.with_row_index("_r")
    m = rows.group_by("timestamp_ms", "last_update_id", maintain_order=True).agg(pl.col("_r").min()).sort("_r")
    i, prev, nxt = pl.col("last_update_id"), pl.col("last_update_id").shift(1), pl.col("last_update_id").shift(-1)
    seen = ~pl.col("last_update_id").is_first_distinct()
    again = ((i < prev) & seen & (nxt.is_null() | (nxt > prev))).fill_null(False)
    m = m.filter(~again)
    i, prev = pl.col("last_update_id"), pl.col("last_update_id").shift(1)
    m = m.with_columns((i < prev).fill_null(False).cast(pl.Int64).cum_sum().alias("_epoch"),
                       pl.int_range(pl.len()).alias("_msg")).drop("_r")
    return (rows.join(m, on=["timestamp_ms", "last_update_id"], how="inner").sort("_r").drop("_r"))


def _first_delivery(depth):
    """A message delivered twice is kept once, as it first arrived (not by the lower receive time,
    which a clock step can give the later copy)."""
    pl = _pl()
    return depth.filter(pl.col("_msg") == pl.col("_msg").min().over(["_epoch", "last_update_id"]))


def _unique_ids(depth):
    """One row per message whose id this recording has in one epoch only: across a restart of the
    counter one id can name two messages, so those ids say nothing about which is which."""
    pl = _pl()
    m = depth.group_by("_epoch", "last_update_id", maintain_order=True).agg(pl.col("timestamp_ms").first())
    return m.filter(pl.len().over("last_update_id") == 1)


def clock_offset_ms(main_depth, second_depth) -> int | None:
    """Median of (main receive time - second receive time) over the messages both have, matched by
    an id each has in one epoch only; None if there are none."""
    pl = _pl()
    if not main_depth.height or not second_depth.height:
        return None
    if "_epoch" not in main_depth.columns:
        main_depth, second_depth = _epochs(main_depth), _epochs(second_depth)
    a, b = _unique_ids(main_depth), _unique_ids(second_depth)
    both = a.join(b, on="last_update_id", suffix="_2")
    if not both.height:
        return None
    return int(both.select((pl.col("timestamp_ms") - pl.col("timestamp_ms_2")).median()).item())


def _align_epochs(main_depth, second_depth):
    """Give the second recording's epochs the main one's numbers: each second epoch is the main
    epoch it shares the most ids with, among those its time span overlaps (the ids alone could be in
    two epochs). A second epoch that shares no id with any is one the main recording missed: it is
    numbered where its start puts it among the main epochs. Main epochs keep their order; the result
    renumbers all of them 0, 1, ... by start time."""
    pl = _pl()
    if not second_depth.height:
        return main_depth, second_depth

    def spans(d):
        return d.group_by("_epoch").agg(pl.col("timestamp_ms").min().alias("t0"),
                                       pl.col("timestamp_ms").max().alias("t1")).sort("_epoch")
    ms_, ss_ = (spans(main_depth) if main_depth.height else pl.DataFrame(schema={"_epoch": pl.Int64, "t0": pl.Int64, "t1": pl.Int64}),
                spans(second_depth))
    def firsts(d):
        return d.group_by("_epoch", "last_update_id").agg(pl.col("timestamp_ms").min())
    mids = firsts(main_depth) if main_depth.height else None
    sids = firsts(second_depth)
    slack = int(MARGIN.total_seconds() * 1000)
    mapping, starts = {}, {f"m{e}": t0 for e, t0 in zip(ms_["_epoch"], ms_["t0"], strict=True)}
    for e, t0, t1 in ss_.iter_rows():
        best, best_score = None, (0, 0)
        for k, a0, a1 in ms_.iter_rows():
            if a1 + slack < t0 or t1 + SAME_MS < a0:              # no overlap in time
                continue
            # the same message arrives at nearly the same time on main's clock: an id the two
            # share at very different times is the counter's other epoch reusing it
            n = (sids.filter(pl.col("_epoch") == e).join(mids.filter(pl.col("_epoch") == k), on="last_update_id")
                 .filter((pl.col("timestamp_ms") - pl.col("timestamp_ms_right")).abs() <= SAME_MS).height)
            score = (n, -abs(a0 - t0))                             # then the one starting nearest
            if n and score > best_score:
                best, best_score = k, score
        if best is None:
            mapping[e] = f"s{e}"
            starts[f"s{e}"] = t0
        else:
            mapping[e] = f"m{best}"
    order = {name: n for n, name in enumerate(sorted(starts, key=lambda x: (starts[x], x)))}
    m_new = main_depth.with_columns(pl.col("_epoch").replace_strict(
        {e: order[f"m{e}"] for e in ms_["_epoch"]}, return_dtype=pl.Int64)) if main_depth.height else main_depth
    s_new = second_depth.with_columns(pl.col("_epoch").replace_strict(
        {e: order[mapping[e]] for e in ss_["_epoch"]}, return_dtype=pl.Int64))
    return m_new, s_new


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


def _owner(d0: int):
    """Which day a row belongs to, the same whichever day's merge asks: the exchange's time where
    there is one (both recordings, and both days' merges, agree on it), else the receive time. So
    a message near midnight goes to one day's file, never both and never neither, whatever clock
    offset each day measured."""
    pl = _pl()
    t = pl.when(pl.col("exchange_ts").is_not_null() & (pl.col("exchange_ts") > 0)).then(
        pl.col("exchange_ts")).otherwise(pl.col("timestamp_ms"))
    return (t >= d0) & (t < d0 + 86_400_000)


def _content_keys(df, core, extra):
    """Two keys per row from what it says, each with which such row it is in the recording: one from
    the core columns, one from all of them. Rows with no exchange time get neither."""
    pl = _pl()
    ok = pl.col("exchange_ts").is_not_null() & (pl.col("exchange_ts") > 0)
    full = core + extra
    return df.with_columns(
        pl.when(ok).then(pl.struct(*core, pl.int_range(pl.len()).over(core).alias("_n")).hash()).alias("_core"),
        pl.when(ok).then(pl.struct(*full, pl.int_range(pl.len()).over(full).alias("_n")).hash()).alias("_full"),
        (pl.any_horizontal([pl.col(c).is_null() for c in extra]) if extra else pl.lit(False)).alias("_part"))


def _merge_perp(main_df, second_df, how, core, extra, stats, table):
    """One perpetual table, both recordings read wide and on main's clock. Returns the merged rows,
    still wide. A row from an older recorder lacks the newer columns (`extra` empty): it matches on
    the core columns alone, as does a full row against such an older one."""
    pl = _pl()
    stats[f"{table}_second"] = stats[f"{table}_second_without_time"] = 0
    if not second_df.height:
        return main_df.with_columns(pl.lit("main").alias("source")) if main_df.height else main_df
    if how == "gap":
        times = sorted(main_df["timestamp_ms"].to_list()) if main_df.height else []
        keep = [_quiet(times, t, OI_GAP_MS) for t in second_df["timestamp_ms"].to_list()]
        add = second_df.filter(pl.Series(keep, dtype=pl.Boolean))
    else:
        cols = set(second_df.columns) | (set(main_df.columns) if main_df.height else set())
        extra = [c for c in extra if c in cols]
        fill = lambda d: d.with_columns([pl.lit(None).alias(c) for c in extra if c not in d.columns])  # noqa: E731
        sk = _content_keys(fill(second_df), core, extra)
        stats["_without_time"] = sk["_core"].null_count()
        if main_df.height:
            mk = _content_keys(fill(main_df), core, extra)
            full_have = set(mk.filter(~pl.col("_part"))["_full"].drop_nulls().to_list())
            core_have = set(mk["_core"].drop_nulls().to_list())
            core_part = set(mk.filter(pl.col("_part"))["_core"].drop_nulls().to_list())
            matched = pl.when(pl.col("_part")).then(pl.col("_core").is_in(list(core_have))).otherwise(
                pl.col("_full").is_in(list(full_have)) | pl.col("_core").is_in(list(core_part)))
        else:
            matched = pl.lit(False)
        add = sk.filter(pl.col("_core").is_not_null() & ~matched).drop("_core", "_full", "_part")
        add = add.drop([c for c in extra if c not in second_df.columns])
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
    key = ["_epoch", "last_update_id"] if "_epoch" in depth.columns else ["last_update_id"]
    m = depth.group_by(key, maintain_order=True).agg(pl.col("first_update_id").first()).sort(key)
    off = _link_offset(venue)
    prev = pl.col("last_update_id").shift(1)
    if "_epoch" in m.columns:
        prev = pl.when(pl.col("_epoch") == pl.col("_epoch").shift(1)).then(prev)   # a restart isn't a break
    return int(m.select((pl.col("first_update_id") != prev + off).fill_null(False).sum()).item() or 0)


def _between_main(merged):
    """Clamp the second recording's receive times between the main recording's on either side,
    in update-id order, so sorting by receive time keeps the ids' order."""
    pl = _pl()
    main_ts = pl.when(pl.col("source") == "main").then(pl.col("timestamp_ms"))
    lo = main_ts.forward_fill()
    hi = main_ts.backward_fill()
    ts = pl.col("timestamp_ms")
    # within each run of second-recording messages, never backwards (a clock step can send it back)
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


def merge_series(main: str | Path, second: str | Path, dest: str | Path, series: str, day: date) -> dict:
    pl = _pl()
    series = canonical_series(series)
    venue, symbol = split_series(series)
    by_rows = venue in NO_IDS
    main, second, dest = Path(main), Path(second), Path(dest)
    folder = _folder(venue, symbol)
    stats = {"series": series, "day": day.isoformat()}
    d0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    in_day = (pl.col("timestamp_ms") >= d0) & (pl.col("timestamp_ms") < d0 + 86_400_000)
    owned = _owner(d0)                     # this day's rows, decided the same way by every day's merge

    # ── book messages ────────────────────────────────────────────────────────────────────────
    # both read MARGIN wider than the day: the second because its clock is shifted, the main so a
    # message it has just across midnight is matched, not taken again from the second
    md = _read_day(main, "depth", venue, folder, day, DEPTH_COLS, MARGIN)
    sd = _read_day(second, "depth", venue, folder, day, DEPTH_COLS, MARGIN)
    stats["rows_second_without_time"] = 0
    if by_rows:
        msg = ["last_update_id", "timestamp_ms"]                     # what one message is
        md = _row_keys(md) if md.height else md
        sd = _row_keys(sd) if sd.height else sd
        offset = _offset_by_rows(md, sd) if md.height and sd.height else None
    else:
        msg = ["_epoch", "last_update_id"]
        md = _first_delivery(_epochs(md)) if md.height else md
        sd = _first_delivery(_epochs(sd)) if sd.height else sd
        offset = clock_offset_ms(md, sd)
    stats["clock_offset_ms"] = offset
    shift = offset or 0
    if sd.height:
        sd = sd.with_columns(pl.col("timestamp_ms") + shift)
        if not by_rows:
            md, sd = _align_epochs(md, sd)
        sd = sd.filter(owned)
    if by_rows:
        have = set(md["_key"].drop_nulls().to_list()) if md.height else set()
        if sd.height:
            stats["rows_second_without_time"] = sd["_key"].null_count()
            extra = sd.filter(pl.col("_key").is_not_null() & ~pl.col("_key").is_in(list(have)))
        else:
            extra = sd
        md, extra = (x.drop("_key") if "_key" in x.columns else x for x in (md, extra))
    else:
        have = md.select(msg).unique() if md.height else pl.DataFrame(schema={"_epoch": pl.Int64, "last_update_id": pl.Int64})
        extra = sd.join(have, on=msg, how="anti") if sd.height else sd
    md = md.filter(owned) if md.height else md
    stats["messages_main"] = md.select(msg).n_unique() if md.height else 0
    stats["messages_second"] = extra.select(msg).n_unique() if extra.height else 0
    stats["counter_restarts"] = None if by_rows else (int(md["_epoch"].n_unique()) - 1 if md.height else 0)
    stats["breaks_main"] = None if by_rows else chain_breaks(md, venue)
    stats["silences_main"] = silences(md)
    parts = [x.with_columns(pl.lit(src).alias("source")) for x, src in ((md, "main"), (extra, "second")) if x.height]
    depth = pl.DataFrame()
    if parts:
        depth = pl.concat(parts, how="diagonal_relaxed").with_row_index("_i")
        # update-id order (exchange time for Coinbase and Kraken); within a message, the rows' own order
        order = ["last_update_id", "timestamp_ms", "_i"] if by_rows else ["_epoch", "last_update_id", "_i"]
        depth = _between_main(depth.sort(order)).drop("_i")
    stats["breaks_merged"] = None if by_rows else chain_breaks(depth, venue)
    stats["silences_merged"] = silences(depth)
    depth = depth.drop([c for c in ("_epoch", "_msg") if c in depth.columns])
    md = md.drop([c for c in ("_epoch", "_msg") if c in md.columns])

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

    # ── trades: one per trade id in each recording, the main's where both have it ───────────────
    def one_each(t):
        if not t.height:
            return t
        return t.sort("timestamp_ms", maintain_order=True).filter(
            pl.col("trade_id").is_null() | pl.col("trade_id").is_first_distinct())
    mt = one_each(_read_day(main, "trades", venue, folder, day, TRADE_COLS, MARGIN))
    st = one_each(_read_day(second, "trades", venue, folder, day, TRADE_COLS, MARGIN))
    stats["trades_second"] = stats["trades_second_without_id"] = 0
    seen = set(mt["trade_id"].drop_nulls().to_list()) if mt.height else set()
    mt = mt.filter(owned) if mt.height else mt
    trades = mt.with_columns(pl.lit("main").alias("source")) if mt.height else pl.DataFrame()
    if st.height:
        st = st.with_columns(pl.col("timestamp_ms") + shift).filter(owned)
        no_id = st.filter(pl.col("trade_id").is_null())
        stats["trades_second_without_id"] = no_id.height
        add = st.filter(pl.col("trade_id").is_not_null() & ~pl.col("trade_id").is_in(list(seen)))
        stats["trades_second"] = add.height
        if add.height:
            trades = pl.concat([x for x in (trades, add.with_columns(pl.lit("second").alias("source"))) if x.height],
                               how="diagonal_relaxed").sort("timestamp_ms", maintain_order=True)
    stats["trades_main"] = mt.height

    # ── perpetuals: funding, settlements, liquidations, open interest ─────────────────────────────
    perps = {}
    if venue in PERPS:
        for table, (cols, how, core, extra) in PERP_TABLES.items():
            mp = _read_day(main, table, venue, folder, day, cols, MARGIN)
            sp = _read_day(second, table, venue, folder, day, cols, MARGIN)
            if "exchange_ts" not in mp.columns:
                mp = pl.DataFrame()                   # _read_day's empty frame
            if sp.height:
                sp = sp.with_columns(pl.col("timestamp_ms") + shift)
                if "exchange_ts" not in sp.columns:
                    sp = pl.DataFrame()
            # both wide, so a repeat just across midnight is numbered the same in each
            merged = _merge_perp(mp, sp, how, core, extra, stats, table)
            perps[table] = merged.filter(owned) if merged.height else merged
            stats[f"{table}_main"] = mp.filter(owned).height if mp.height else 0
            stats[f"{table}_second"] = perps[table].filter(pl.col("source") == "second").height if merged.height else 0
            if sp.height and how == "content":
                keyed = sp.filter(owned)
                stats[f"{table}_second_without_time"] = keyed.filter(
                    pl.col("exchange_ts").is_null() | (pl.col("exchange_ts") <= 0)).height
            stats.pop("_without_time", None)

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
