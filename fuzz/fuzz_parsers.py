"""Fuzz the exchange parsers with real messages, changed at random.

Each input picks a seed (a message a test hands to a parser, collected by collect_seeds.py) and
changes it the way a broken or hostile feed might: keys removed, values emptied, numbers made
huge, negative, NaN or infinite, strings where numbers belong, levels added or nested. The
changed message then goes through what the recorder does with one: the parser, the row check
(rows.row_problem), and the row it would save (rows.clean_row), written to its table's schema.

What must hold, whatever the message:
  - a parser either returns records or raises an Exception (the recorder skips that message);
    nothing else escapes it
  - every record the row check accepts makes a row that fits its table's schema

Run with atheris (coverage-guided, Linux, Python 3.11 to 3.14):

    pip install atheris
    python fuzz/fuzz_parsers.py -max_total_time=60

or without it, as the tests do, through check_many() with a fixed random seed.
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crypto_lob_stream.exchanges import get_exchange  # noqa: E402
from crypto_lob_stream.rows import SCHEMAS, clean_row, row_problem  # noqa: E402

SEEDS = Path(__file__).resolve().parent / "seeds"
RECORD_PARSERS = ("parse_message", "parse_aux_message", "parse_open_interest", "parse_funding_history")
OTHER_PARSERS = ("parse_snapshot", "parse_maintenance")


def load_seeds():
    """(exchange, parser, asset, message) for every seed file."""
    out = []
    for f in sorted(SEEDS.rglob("*.json")):
        exchange, parser = f.parts[-3], f.parts[-2]
        seed = json.loads(f.read_text())
        out.append((exchange, parser, seed["asset"], seed["raw"]))
    if not out:
        raise SystemExit(f"no seeds in {SEEDS}: run fuzz/collect_seeds.py")
    return out


ODD_VALUES = [None, "", "0", "-1", "1e309", "-1e309", "nan", "inf", "-inf", "NaN", "abc", "0x10", " 1 ",
              0, -1, 1, 2 ** 63, 2 ** 64, -(2 ** 63) - 1, 1e308, float("nan"), float("inf"), -0.0, True, False,
              [], {}, [[]], [["1"]], [["1", "1", "1"]], ["1", "2"], {"a": 1}, "9" * 400]


def _paths(node, prefix=()):
    yield prefix
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _paths(v, prefix + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _paths(v, prefix + (i,))


def _get(node, path):
    for p in path:
        node = node[p]
    return node


def _odd(rnd):
    return copy.deepcopy(rnd.choice(ODD_VALUES))     # never two places holding one object


def mutate(message, rnd: random.Random, steps: int):
    """The message with `steps` random changes (each value put in is a copy: no shared objects,
    so no loops)."""
    msg = json.loads(json.dumps(message))
    for _ in range(steps):
        paths = list(_paths(msg))
        path = rnd.choice(paths)
        if not path:                                   # the whole message
            if rnd.random() < 0.2:
                msg = _odd(rnd) if rnd.random() < 0.3 else msg
            continue
        parent, key = _get(msg, path[:-1]), path[-1]
        op = rnd.randrange(6)
        if op == 0 and isinstance(parent, dict):
            del parent[key]
        elif op == 0 and isinstance(parent, list):
            parent.pop(key)
        elif op == 1:
            parent[key] = _odd(rnd)
        elif op == 2:                                  # a number turned odd, kept as the same kind
            v = parent[key]
            if isinstance(v, str):
                parent[key] = rnd.choice(["0", "-" + v, v + "e400", "nan", "inf", v * 3, ""])
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                parent[key] = rnd.choice([0, -v, v * 10 ** 20, float("nan"), float("inf"), 2 ** 64, -1])
            else:
                parent[key] = _odd(rnd)
        elif op == 3 and isinstance(parent[key], list):
            parent[key] = [copy.deepcopy(x) for x in parent[key] * rnd.randint(2, 5)] + [_odd(rnd)]
        elif op == 4:                                  # wrapped or unwrapped
            v = copy.deepcopy(parent[key])
            parent[key] = [v] if rnd.random() < 0.5 else {"x": v}
        elif op == 5 and isinstance(parent, dict):     # a key renamed
            parent["_" + str(key)] = parent.pop(key)
    return msg


def check_one(exchange: str, parser: str, asset, message) -> None:
    """One changed message through the recorder's steps; AssertionError if anything that must hold doesn't."""
    exch = get_exchange(exchange)
    fn = getattr(exch, parser)
    try:
        out = fn(asset, message) if asset is not None else fn(message)
    except Exception:                                  # the recorder skips the message: allowed
        return
    if parser in OTHER_PARSERS:
        return
    for record in out or []:
        if row_problem(record) is not None:            # the recorder drops it: allowed
            continue
        rtype = record["type"]
        row = clean_row(exchange, record)              # must not raise for an accepted record
        for k, v in row.items():
            assert not (isinstance(v, float) and not math.isfinite(v)), f"{exchange} {parser}: {k}={v} accepted"
        if rtype in SCHEMAS:
            pa.Table.from_pylist([row], schema=SCHEMAS[rtype])   # must fit its table


def check_many(n: int, seed: int = 0) -> int:
    """n changed messages, chosen and changed with a fixed random seed; returns how many were run."""
    rnd = random.Random(seed)
    seeds = load_seeds()
    for _ in range(n):
        exchange, parser, asset, message = rnd.choice(seeds)
        check_one(exchange, parser, asset, mutate(message, rnd, rnd.randint(1, 6)))
    return n


def _atheris_main():
    import atheris
    seeds = load_seeds()

    def one(data: bytes):
        fdp = atheris.FuzzedDataProvider(data)
        exchange, parser, asset, message = seeds[fdp.ConsumeIntInRange(0, len(seeds) - 1)]
        rnd = random.Random(fdp.ConsumeInt(8))
        check_one(exchange, parser, asset, mutate(message, rnd, fdp.ConsumeIntInRange(1, 8)))

    atheris.instrument_all()             # coverage of the package, loaded above
    atheris.Setup(sys.argv, one)
    atheris.Fuzz()


if __name__ == "__main__":
    _atheris_main()
