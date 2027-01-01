"""seq: a number per message that only rises, across restarts and clock steps."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crypto_lob_stream.sequence import STATE, Sequence  # noqa: E402


def test_numbers_rise_by_one_within_a_block(tmp_path):
    s = Sequence(tmp_path, block=10)
    got = [s.next() for _ in range(25)]
    assert got == sorted(got) and len(set(got)) == 25
    assert all(b - a == 1 for a, b in zip(got[:9], got[1:10], strict=True))


def test_the_block_end_is_on_disk_before_any_number_of_it_is_used(tmp_path):
    s = Sequence(tmp_path, block=10)
    first = s.next()
    assert int((tmp_path / STATE).read_text()) == first + 10


def test_a_restart_never_repeats_a_number_even_after_a_crash_mid_block(tmp_path):
    a = Sequence(tmp_path, block=10)
    used = [a.next() for _ in range(3)]            # then the recorder dies, 7 numbers unused
    b = Sequence(tmp_path, block=10)
    after = b.next()
    assert after > max(used)
    assert after == used[0] + 10                   # the rest of the block is skipped: a gap, not a repeat


def test_a_clock_set_back_changes_nothing(tmp_path):
    with patch("crypto_lob_stream.sequence.time.time_ns", lambda: 5_000_000_000_000):
        a = Sequence(tmp_path, block=10)
        first = [a.next() for _ in range(3)]
    with patch("crypto_lob_stream.sequence.time.time_ns", lambda: 1_000_000_000):   # the clock set far back
        b = Sequence(tmp_path, block=10)
        assert b.next() > max(first)


def test_two_recorders_sharing_a_folder_never_take_the_same_numbers(tmp_path):
    a, b = Sequence(tmp_path, block=5), Sequence(tmp_path, block=5)
    got = [x.next() for _ in range(12) for x in (a, b)]
    assert len(set(got)) == len(got)


def test_a_lost_state_file_starts_from_the_clock(tmp_path, caplog):
    with patch("crypto_lob_stream.sequence.time.time_ns", lambda: 7_000_000_000):
        assert Sequence(tmp_path, block=10).next() == 7_000_000
    assert "numbering from the clock" in caplog.text


def test_a_damaged_state_file_stops_instead_of_guessing(tmp_path):
    (tmp_path / STATE).write_text("12ab\n")
    with pytest.raises(ValueError, match="not a number"):
        Sequence(tmp_path).next()


def test_no_half_written_state_is_left(tmp_path):
    Sequence(tmp_path, block=10).next()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["id", "sequence", "sequence.lock"]


def test_a_second_writer_of_one_state_folder_is_refused_until_the_first_stops(tmp_path):
    a = Sequence(tmp_path, writer=True)
    with pytest.raises(RuntimeError, match="another recorder is using"):
        Sequence(tmp_path, writer=True)
    a.close()
    Sequence(tmp_path, writer=True).close()


def test_the_folder_id_is_kept_and_differs_between_folders(tmp_path):
    one = Sequence(tmp_path / "a").id
    assert Sequence(tmp_path / "a").id == one
    assert Sequence(tmp_path / "b").id != one


def test_a_damaged_folder_id_stops(tmp_path):
    (tmp_path / "id").write_text("not hex!\n")
    with pytest.raises(ValueError, match="not a folder id"):
        Sequence(tmp_path)
