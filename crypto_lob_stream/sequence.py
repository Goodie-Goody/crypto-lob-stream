"""A number for each book message that only ever rises, whatever the clock does (issue #127).

Receive times come from the recorder's clock, which can be set back, and a recorder restarts. So the
order in which messages arrived is kept apart from when: every depth message, snapshot and checkpoint
gets ``seq``, one number per message, shared by those tables and never repeated by the recorder, and
``recorder``, the recorder's name. Two rows' ``seq`` say which arrived first only when their
``recorder`` is the same.

The numbers come in blocks. Before it uses any number of a block, the recorder writes the block's end
to its state file and syncs it to disk, so after a restart, or a crash, it starts past every number it
could have used: a restart leaves a gap, never a repeat.

Numbers say which message came first only if one process hands them out, so a state folder has one
writer at a time: a recorder holds the folder's writer lock for as long as it runs, and a second one is
refused. And the folder has an id of its own, made once, which is part of the recorder's identity: two
recorders that share a name (the hostname, by default) but not a state folder are still told apart.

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
LOCK = "sequence.lock"         # held while a block is reserved
WRITER = "writer.lock"         # held by the one recorder using the folder, for as long as it runs
FOLDER_ID = "id"               # the folder's own id: part of the recorder's identity

# What file_numbering() says of a file that isn't numbered by one recorder alone
UNNUMBERED = "unnumbered"      # no numbered rows: all from before seq (0.15 or older)
UNKNOWN = "unknown"            # numbered by more than one recorder, or its statistics don't say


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


def _sync(fd: int):
    """To the disk itself: on macOS fsync() can leave data in the drive's cache, F_FULLFSYNC can't."""
    try:
        import fcntl
        if hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
    except (ImportError, OSError):
        pass                                       # Windows, or a file system without it: fsync
    os.fsync(fd)


def _write_synced(path: Path, text: str):
    """Replace the file whole, on disk before this returns: written, synced, renamed over the old one,
    and the folder synced so the rename survives a power cut too."""
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="ascii") as f:
        f.write(text)
        f.flush()
        _sync(f.fileno())
    os.replace(tmp, path)
    if os.name != "nt":                            # Windows can't open a folder to sync it
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            _sync(fd)
        finally:
            os.close(fd)


def _hold(f) -> bool:
    """Lock an open file without waiting, until it is closed or the process ends; False if held."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


class Sequence:
    """``next()`` gives the next number; ``id`` is the state folder's own id. ``folder`` holds the
    state; ``block`` is how many numbers are reserved at a time. ``hold()`` (which a recorder calls
    when it starts streaming, and ``writer=True`` at once) takes the folder's writer lock until
    ``close()`` or the process ends, and refuses a folder another writer holds."""

    def __init__(self, folder: str | os.PathLike, block: int = BLOCK, writer: bool = False):
        if block < 1:
            raise ValueError("block must be at least 1")
        self.folder, self.block = Path(folder), block
        self.folder.mkdir(parents=True, exist_ok=True)
        self._next = self._end = 0
        self._writer = None
        if writer:
            self.hold()
        self.id = self._folder_id()

    def hold(self):
        """Take the folder's writer lock, or refuse: another recorder is using the folder."""
        if self._writer is not None:
            return
        f = open(self.folder / WRITER, "a+b")
        if not _hold(f):
            f.close()
            raise RuntimeError(f"another recorder is using {self.folder}: give each recorder its own "
                               f"state folder (--state-dir)")
        self._writer = f

    def _folder_id(self) -> str:
        path = self.folder / FOLDER_ID
        with _locked(self.folder):
            try:
                value = path.read_text(encoding="ascii").strip()
            except FileNotFoundError:
                import secrets
                value = secrets.token_hex(4)
                _write_synced(path, value + "\n")
        if not value or not all(c in "0123456789abcdef" for c in value):
            raise ValueError(f"{path} holds {value[:40]!r}, not a folder id")
        return value

    def close(self):
        if self._writer is not None:
            self._writer.close()                   # releases the writer lock
            self._writer = None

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
    """(recorder, lowest seq, highest seq) of the numbered rows of a Parquet file, or None: see
    file_numbering, which says why."""
    n = file_numbering(path)
    return n if isinstance(n, tuple) else None


def file_numbering(path) -> tuple[str, int, int] | str:
    """(recorder, lowest seq, highest seq) of the numbered rows of a Parquet file, from its stored
    statistics (no row is read); UNNUMBERED if it has none; UNKNOWN if more than one recorder numbered
    it (a day compacted across a change of recorder) or its statistics don't say. A file that also
    holds rows from before seq (a compacted day on which the recorder was upgraded) is placed by its
    numbered rows: they are its newest."""
    import pyarrow.parquet as pq
    try:
        meta = pq.ParquetFile(str(path)).metadata
        schema = meta.schema.to_arrow_schema()
        s, r = schema.get_field_index("seq"), schema.get_field_index("recorder")
        if s < 0 or r < 0 or meta.num_row_groups == 0:
            return UNNUMBERED
        lo = hi = rec = None
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            ss, rs = rg.column(s).statistics, rg.column(r).statistics
            if ss is not None and ss.null_count == rg.num_rows:
                continue                       # rows from before seq only: they don't place the file
            if ss is None or rs is None or not ss.has_min_max or not rs.has_min_max \
                    or rs.min != rs.max or (rec is not None and rs.min != rec):
                return UNKNOWN                 # two recorders, or the statistics don't say
            rec = rs.min
            lo = ss.min if lo is None else min(lo, ss.min)
            hi = ss.max if hi is None else max(hi, ss.max)
        if rec is None:
            return UNNUMBERED
        return (rec.decode() if isinstance(rec, bytes) else rec, lo, hi)
    except Exception:  # noqa: BLE001 - unreadable: placed by time, and reading it later raises
        return UNKNOWN


def one_numbering(numberings) -> bool:
    """Whether files' seq can order them: none is UNKNOWN and at most one recorder numbered them."""
    numberings = list(numberings)
    return UNKNOWN not in numberings and len({n[0] for n in numberings if isinstance(n, tuple)}) <= 1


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
