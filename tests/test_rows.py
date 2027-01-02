"""rows.row_problem and rows.clean_row: what the recorder saves from a parsed record, and when it
refuses one. The examples come from fuzzing the parsers (fuzz/fuzz_parsers.py) with real messages."""
import json
import math
import sys
from pathlib import Path

import pyarrow as pa
import pytest

from crypto_lob_stream import LOBStreamer
from crypto_lob_stream.exchanges import get_exchange
from crypto_lob_stream.rows import SCHEMAS, clean_row, row_problem

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fuzz"))
import fuzz_parsers  # noqa: E402

GOOD_TRADE = {"type": "trade", "asset": "BTCUSDT", "timestamp_ms": 2, "exchange_ts": 1, "trade_id": 7,
              "price": 100.0, "quantity": 0.5, "buyer_maker": False}
GOOD_DEPTH = {"type": "depth", "asset": "BTCUSDT", "timestamp_ms": 2, "exchange_ts": 1, "side": "bid",
              "price": 100.0, "quantity": 0.0, "first_update_id": 5, "last_update_id": 6}


def test_every_record_a_seed_message_makes_is_accepted_and_fits_its_table():
    """The real messages the tests use: nothing in them is refused, and each row fits its schema."""
    n = 0
    for exchange, parser, asset, raw in fuzz_parsers.load_seeds():
        if parser in fuzz_parsers.OTHER_PARSERS:
            continue
        fn = getattr(get_exchange(exchange), parser)
        try:
            out = fn(asset, raw) if asset is not None else fn(raw)
        except Exception:
            continue                                     # some tests hand parsers bad replies on purpose
        for record in out or []:
            assert row_problem(record) is None, (exchange, parser, record)
            if record["type"] in SCHEMAS:
                pa.Table.from_pylist([clean_row(exchange, record)], schema=SCHEMAS[record["type"]])
            n += 1
    assert n > 150


@pytest.mark.parametrize("change, why", [
    ({"price": math.inf}, "price is inf"),
    ({"price": math.nan}, "price is nan"),
    ({"quantity": -1.0}, "quantity -1.0 is negative"),
    ({"price": 0.0}, "price 0.0 is not positive"),
    ({"asset": ""}, "asset is ''"),
    ({"trade_id": 2 ** 64}, "outside"),
    ({"trade_id": True}, "not an integer"),
    ({"timestamp_ms": 0}, "timestamp_ms is 0"),
    ({"price": "100"}, "not a number"),
    ({"buyer_maker": 1}, "not a bool"),
    ({"type": "nonsense"}, "unknown type"),
])
def test_a_trade_unfit_to_save_is_refused_with_the_reason(change, why):
    assert why in (row_problem({**GOOD_TRADE, **change}) or "")


def test_a_trade_without_a_field_the_row_needs_is_refused():
    for field in ("timestamp_ms", "trade_id", "price", "quantity", "buyer_maker", "asset"):
        rec = {k: v for k, v in GOOD_TRADE.items() if k != field}
        assert row_problem(rec), field


@pytest.mark.parametrize("change, why", [
    ({"side": "buy"}, "depth side 'buy'"),
    ({"quantity": 0.0}, None),                            # 0 removes a level: a real update
])
def test_book_rows(change, why):
    problem = row_problem({**GOOD_DEPTH, **change})
    assert (problem is None) if why is None else (why in (problem or ""))


def test_okx_funding_without_a_mark_price_is_kept():
    """OKX's funding channel sends no mark price: the row is real, with the field empty."""
    rec = {"type": "funding", "asset": "BTC-USDT-SWAP", "timestamp_ms": 2, "exchange_ts": 1,
           "mark_price": None, "funding_rate": 0.0001, "next_funding_ms": None}
    assert row_problem(rec) is None


def _streamer(tmp_path, exchange):
    return LOBStreamer(assets=["BTCUSDT"], exchange=exchange, output_dir=str(tmp_path), log_dir=str(tmp_path / "logs"))


def test_a_bybit_trade_with_an_infinite_price_is_dropped_and_counted_not_saved(tmp_path):
    """From fuzzing: "100e400" reads as infinity, which the recorder used to save as a trade."""
    msg = {"data": [{"BT": False, "S": "Buy", "T": 1765900800037, "i": "37", "p": "100e400", "s": "BTCUSDT",
                     "v": "0.1"}], "topic": "publicTrade.BTCUSDT", "ts": 1765900800037, "type": "snapshot"}
    s = _streamer(tmp_path, "bybit")
    exch = s.feeds[0].exchange
    for record in s._parse_records(exch, exch.parse_message, json.loads(json.dumps(msg), parse_float=str)):
        s._ingest(exch.name, exch, record)
    assert not any(s._trade_buffer.values()) and s.rejected_records == {"bybit": 1}


def test_a_kraken_trade_without_its_symbol_is_dropped_not_saved_under_no_asset(tmp_path):
    """From fuzzing: without "symbol" the trade came back with an empty asset, which the recorder
    used to save under a folder with no name."""
    msg = {"channel": "trade", "type": "update", "data": [{"price": 65000.0, "qty": 0.1, "side": "buy",
           "timestamp": "2026-06-12T11:05:57.123456Z", "trade_id": 99}]}
    s = _streamer(tmp_path, "kraken")
    exch = s.feeds[0].exchange
    for record in s._parse_records(exch, exch.parse_message, msg):
        s._ingest(exch.name, exch, record)
    assert not any(s._trade_buffer.values()) and s.rejected_records == {"kraken": 1}


def test_a_record_missing_a_field_does_not_reach_the_buffers(tmp_path):
    """A parser that returns a record without a field the row needs: dropped and counted, where it
    used to raise inside the connection loop and drop the connection."""
    s = _streamer(tmp_path, "binance")
    exch = s.feeds[0].exchange
    bad = {k: v for k, v in GOOD_TRADE.items() if k != "price"}
    records = s._parse_records(exch, lambda raw: [bad, GOOD_TRADE], {})
    assert records == [GOOD_TRADE] and s.rejected_records == {"binance": 1}


def test_fuzzing_holds_on_a_fixed_sample():
    """Without atheris: 3000 changed real messages, the same every run (fuzz/fuzz_parsers.py)."""
    assert fuzz_parsers.check_many(3000, seed=0) == 3000


def test_a_fill_count_past_int32_is_refused_and_the_largest_int32_is_kept():
    """fill_count is an int32 column: 2**31 - 1 can be written, 2**31 can't (pyarrow would refuse it)."""
    from crypto_lob_stream.schemas import TRADE_SCHEMA
    assert TRADE_SCHEMA.field("fill_count").type == pa.int32()
    assert row_problem({**GOOD_TRADE, "fill_count": 2**31 - 1}) is None
    assert "outside 0..2147483647" in (row_problem({**GOOD_TRADE, "fill_count": 2**31}) or "")


def test_a_depth_record_whose_first_id_is_after_its_last_is_kept():
    """OKX's counter reset: prevSeqId 1000, seqId 5."""
    assert row_problem({**GOOD_DEPTH, "first_update_id": 1000, "last_update_id": 5}) is None


def test_the_seed_collector_fails_when_a_test_fails_and_keeps_its_seeds(tmp_path, monkeypatch):
    import collect_seeds
    monkeypatch.setattr(collect_seeds, "SEEDS", tmp_path)

    def failing(args, plugins):
        plugins[0].seen[("okx", "parse_depth")] = {'{"raw": 1}'}
        return 1
    monkeypatch.setattr(collect_seeds.pytest, "main", failing)
    with pytest.raises(SystemExit) as stop:
        collect_seeds.main()
    assert "a test failed" in str(stop.value.code)
    assert len(list((tmp_path / "okx" / "parse_depth").glob("*.json"))) == 1


def test_the_seed_corpus_is_in_git():
    import subprocess
    tracked = subprocess.run(["git", "ls-files", "fuzz/seeds"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1]).stdout.split()
    assert len(tracked) >= 300
