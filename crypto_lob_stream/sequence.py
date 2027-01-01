"""A number for each book message that only ever rises, whatever the clock does (issue #127).

Receive times come from the recorder's clock, which can be set back, and a recorder restarts. So the
order in which messages arrived is kept apart from when: every depth message, snapshot and checkpoint
gets ``seq``, one number per message, shared by those tables and never repeated by the recorder, and
``recorder``, the recorder's name. Two rows' ``seq`` say which arrived first only when their
``recorder`` is the same.

The numbers come in blocks. Before it uses any number of a block, the recorder writes the block's end
to its state file and syncs it to disk, so after a restart, or a crash, it starts past every number it
could have used: a restart leaves a gap, never a repeat. A lock keeps two recorders that share a state
folder from taking the same block.

If the state file is lost, numbering starts again from the clock, in microseconds: later than a lost
file's numbers unless the clock has gone back a long way since, or the recorder used more than a
million numbers a second. That is logged, as it is the one case the file can't cover.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

BLOCK = 1_000_000_000          # numbers reserved at a time: a restart skips at most this many
STATE = "sequence"             # the state file's name in its folder: the first number not yet reserved
LOCK = "sequence.lock"


@contextmanager
def _locked(folder: Path, wait_s: float = 60):
    f = open(folder / LOCK, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + wait_s
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{folder} is locked by another recorder") from None
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        f.close()                                  # unlocks it too


def _write_synced(path: Path, text: str):
    """Replace the file whole, on disk before this returns: written, synced, renamed over the old one,
    and the folder synced so the rename survives a power cut too."""
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="ascii") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name != "nt":                            # Windows can't open a folder to sync it
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Sequence:
    """``next()`` gives the next number. ``folder`` holds the state; ``block`` is how many numbers are
    reserved at a time."""

    def __init__(self, folder: str | os.PathLike, block: int = BLOCK):
        if block < 1:
            raise ValueError("block must be at least 1")
        self.folder, self.block = Path(folder), block
        self.folder.mkdir(parents=True, exist_ok=True)
        self._next = self._end = 0

    def _stored(self) -> int | None:
        try:
            text = (self.folder / STATE).read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return None
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"{self.folder / STATE} holds {text[:40]!r}, not a number: it isn't safe to guess "
                             f"where numbering stopped (move it away to start again from the clock)") from None
        if value < 0:
            raise ValueError(f"{self.folder / STATE} holds a negative number")
        return value

    def _reserve(self):
        with _locked(self.folder):
            stored = self._stored()
            if stored is None:
                stored = time.time_ns() // 1000
                logger.warning(f"No sequence state in {self.folder}: numbering from the clock ({stored})")
            start = max(stored, self._end)         # never below what this recorder has used
            end = start + self.block
            _write_synced(self.folder / STATE, f"{end}\n")
        self._next, self._end = start, end

    def next(self) -> int:
        if self._next >= self._end:
            self._reserve()
        n = self._next
        self._next += 1
        return n


def file_seq_range(path) -> tuple[str, int, int] | None:
    """(recorder, lowest seq, highest seq) of a Parquet file, from its stored statistics (no row is
    read); None if it has no seq, not all of it is numbered, or more than one recorder wrote it.
    A file is then placed by seq only when seq alone says where it goes."""
    import pyarrow.parquet as pq
    try:
        meta = pq.ParquetFile(str(path)).metadata
        schema = meta.schema.to_arrow_schema()
        s, r = schema.get_field_index("seq"), schema.get_field_index("recorder")
        if s < 0 or r < 0 or meta.num_row_groups == 0:
            return None
        lo = hi = rec = None
        for g in range(meta.num_row_groups):
            ss, rs = meta.row_group(g).column(s).statistics, meta.row_group(g).column(r).statistics
            if ss is None or rs is None or not ss.has_min_max or not rs.has_min_max or ss.null_count or rs.null_count \
                    or rs.min != rs.max or (rec is not None and rs.min != rec):
                return None
            rec = rs.min
            lo = ss.min if lo is None else min(lo, ss.min)
            hi = ss.max if hi is None else max(hi, ss.max)
        return (rec.decode() if isinstance(rec, bytes) else rec, lo, hi)
    except Exception:  # noqa: BLE001 - unreadable: placed as before, and reading it later raises
        return None


def row_seq(r: dict) -> tuple[str | None, int] | None:
    """(recorder, seq) of a row, or None for a row from before seq."""
    s = r.get("seq")
    return None if s is None else (r.get("recorder"), s)


def seq_after(r: dict, anchor: dict) -> bool | None:
    """Whether row ``r`` arrived after ``anchor`` by their seq; None when that can't be said: either
    has none, or two recorders numbered them."""
    a, b = row_seq(r), row_seq(anchor)
    if a is None or b is None or a[0] != b[0]:
        return None
    return a[1] > b[1]
