"""Collect fuzzing seeds from the test suite: every message a test hands to an exchange parser,
written once each under fuzz/seeds/<exchange>/<parser>/. Run from the repository root:

    python fuzz/collect_seeds.py

It runs the exchange tests with a plugin that records each parser's input; nothing else changes."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SEEDS = Path(__file__).resolve().parent / "seeds"
METHODS = ("parse_message", "parse_snapshot", "parse_aux_message", "parse_open_interest",
           "parse_funding_history", "parse_maintenance")
TESTS = ["tests/test_exchanges.py", "tests/test_exchange_audit.py", "tests/test_bad_input.py",
         "tests/test_maintenance.py", "tests/test_streamer.py", "tests/test_v010_capture.py",
         "tests/test_v011_fixes.py", "tests/test_sequence_integrity.py", "tests/test_integration_mock.py",
         "tests/test_v012_recorder.py", "tests/test_v0122_reconnect.py"]


class Recorder:
    def __init__(self):
        self.seen = {}

    def pytest_sessionstart(self, session):
        from crypto_lob_stream import exchanges
        classes = [c for c in vars(exchanges).values()
                   if isinstance(c, type) and issubclass(c, exchanges.Exchange) and c is not exchanges.Exchange]
        for cls in classes:
            for m in METHODS:
                if m in vars(cls):
                    setattr(cls, m, self._wrap(vars(cls)[m], m))

    def _wrap(self, fn, method):
        def recording(exch, *args, **kw):
            raw = args[-1] if args else None
            try:
                text = json.dumps({"asset": args[0] if len(args) > 1 else None, "raw": raw}, sort_keys=True)
            except (TypeError, ValueError):
                text = None
            if text is not None:
                self.seen.setdefault((exch.name, method), set()).add(text)
            return fn(exch, *args, **kw)
        return recording


def main():
    rec = Recorder()
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-x", *TESTS], plugins=[rec])
    if code not in (0, 1):
        sys.exit(code)                  # pytest itself failed: nothing worth writing
    n = 0
    for (exchange, method), texts in sorted(rec.seen.items()):
        folder = SEEDS / exchange / method
        folder.mkdir(parents=True, exist_ok=True)
        for text in sorted(texts):
            name = hashlib.sha256(text.encode()).hexdigest()[:16]
            (folder / f"{name}.json").write_text(text + "\n")
            n += 1
    print(f"{n} seeds in {SEEDS}")
    if code:
        # a test failed, and -x stopped the run there: the seeds so far are kept to look at,
        # but the corpus is not complete
        sys.exit(f"a test failed: only the seeds up to it were collected ({n})")


if __name__ == "__main__":
    main()
