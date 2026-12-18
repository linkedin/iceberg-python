# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
import io
import os
import random
import threading

import pyarrow as pa
import pytest

from pyiceberg.io.read_ahead import ReadAheadFile

KB = 1024


class _CountingRaw(io.RawIOBase):
    """In-memory file that records every request as (offset, length) through seek and read."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self.reads: list[tuple[int, int]] = []

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._pos = offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int | None = -1) -> bytes:
        size = -1 if size is None else size
        end = len(self._data) if size < 0 else min(len(self._data), self._pos + size)
        self.reads.append((self._pos, end - self._pos))
        out = self._data[self._pos : end]
        self._pos = end
        return out


class _ReadAtRaw(_CountingRaw):
    """In-memory file that exposes ``read_at``, like an Arrow ``NativeFile``."""

    def read_at(self, nbytes: int, offset: int) -> bytes:
        self.reads.append((offset, nbytes))
        return self._data[offset : offset + nbytes]


class _ShortReadRaw(_CountingRaw):
    """Storage that returns at most ``limit`` bytes per request."""

    def __init__(self, data: bytes, limit: int) -> None:
        super().__init__(data)
        self._limit = limit

    def read(self, size: int | None = -1) -> bytes:
        size = -1 if size is None else size
        return super().read(min(size, self._limit) if size >= 0 else self._limit)


def _payload(n: int) -> bytes:
    return bytes(i % 251 for i in range(n))


def _read_ahead(data: bytes, window: int, budget_windows: int = 16) -> tuple[ReadAheadFile, _CountingRaw]:
    raw = _CountingRaw(data)
    return ReadAheadFile(raw, len(data), window, budget_windows), raw


def _check_invariants(f: ReadAheadFile, data: bytes) -> None:
    assert f._cached == sum(len(w.buf) for w in f._windows.values())
    assert f._cached <= f._budget
    for start, w in f._windows.items():
        assert w.buf == data[start : start + len(w.buf)]


def _interleaved_streams(f: ReadAheadFile, streams: int, stream_bytes: int, chunk: int) -> None:
    """Read `streams` sequential streams round-robin, like ORC reading the columns of a stripe."""
    for pos in range(0, stream_bytes, chunk):
        for s in range(streams):
            f.seek(s * stream_bytes + pos)
            f.read(chunk)


@pytest.mark.parametrize("read_ahead_bytes", [0, -1])
def test_rejects_non_positive_read_ahead(read_ahead_bytes: int) -> None:
    with pytest.raises(ValueError, match="read_ahead_bytes must be positive"):
        ReadAheadFile(_CountingRaw(b""), 0, read_ahead_bytes)


def test_small_sequential_reads_are_coalesced_into_one_request() -> None:
    data = _payload(64 * KB)
    f, raw = _read_ahead(data, window=32 * KB)

    out = b"".join(f.read(1 * KB) for _ in range(32))

    assert out == data[: 32 * KB]
    assert raw.reads == [(0, 32 * KB)]


def test_reads_at_or_above_window_pass_through_unchanged() -> None:
    data = _payload(64 * KB)
    f, raw = _read_ahead(data, window=8 * KB)

    f.seek(4 * KB)
    assert f.read(16 * KB) == data[4 * KB : 20 * KB]
    assert raw.reads == [(4 * KB, 16 * KB)]


def test_read_spanning_window_boundary_returns_correct_bytes() -> None:
    data = _payload(64 * KB)
    f, _ = _read_ahead(data, window=8 * KB)

    f.seek(6 * KB)
    f.read(1 * KB)
    assert f.read(4 * KB) == data[7 * KB : 11 * KB]


def test_fetch_is_clamped_at_eof() -> None:
    data = _payload(10 * KB)
    f, raw = _read_ahead(data, window=8 * KB)

    f.seek(9 * KB)
    assert f.read(512) == data[9 * KB : 9 * KB + 512]
    assert raw.reads == [(9 * KB, 1 * KB)]
    f.seek(len(data))
    assert f.read(1) == b""
    assert len(raw.reads) == 1


def test_seek_whence_and_tell() -> None:
    data = _payload(16 * KB)
    f, _ = _read_ahead(data, window=4 * KB)

    assert f.seek(2 * KB) == 2 * KB
    assert f.seek(1 * KB, os.SEEK_CUR) == 3 * KB
    assert f.seek(-1 * KB, os.SEEK_END) == 15 * KB
    assert f.read() == data[15 * KB :]
    assert f.tell() == len(data)
    with pytest.raises(ValueError, match="Invalid whence"):
        f.seek(0, 3)


def test_fetch_stops_at_next_cached_window() -> None:
    data = _payload(64 * KB)
    f, raw = _read_ahead(data, window=16 * KB)

    f.seek(8 * KB)
    f.read(1 * KB)
    f.seek(0)
    assert f.read(2 * KB) == data[: 2 * KB]
    assert raw.reads == [(8 * KB, 16 * KB), (0, 8 * KB)]

    # A read that spans both cached windows is served without a new request.
    f.seek(7 * KB)
    assert f.read(2 * KB) == data[7 * KB : 9 * KB]
    assert len(raw.reads) == 2


def test_cached_bytes_are_bounded_by_budget() -> None:
    data = _payload(64 * KB)
    f, raw = _read_ahead(data, window=4 * KB, budget_windows=2)

    for off in (0, 16 * KB, 32 * KB):
        f.seek(off)
        f.read(1 * KB)
    assert len(f._windows) == 2
    assert f._cached <= 8 * KB

    # The oldest window (offset 0) was evicted, so reading it again issues a new request.
    f.seek(0)
    f.read(1 * KB)
    assert raw.reads[-1] == (0, 4 * KB)


def test_initial_fetch_is_capped_at_one_mib() -> None:
    data = bytes(4 * 1024 * KB)
    f, raw = _read_ahead(data, window=2 * 1024 * KB)

    f.read(128 * KB)
    assert raw.reads == [(0, 1024 * KB)]


def test_fetch_size_doubles_for_a_stream_read_to_the_end() -> None:
    data = bytes(8 * 1024 * KB)
    f, raw = _read_ahead(data, window=4 * 1024 * KB)

    for _ in range((1024 + 2048) // 128):
        f.read(128 * KB)
    assert raw.reads == [(0, 1024 * KB), (1024 * KB, 2048 * KB)]


def test_fetch_size_halves_after_a_window_is_evicted_unread() -> None:
    data = bytes(64 * KB)
    f, raw = _read_ahead(data, window=8 * KB, budget_windows=1)

    f.read(1 * KB)  # stream A: fetches [0, 8K)
    f.seek(32 * KB)
    f.read(1 * KB)  # stream B evicts A after only 1K of it was read
    f.seek(1 * KB)
    f.read(1 * KB)  # stream A continues with a halved fetch
    assert raw.reads == [(0, 8 * KB), (32 * KB, 8 * KB), (1 * KB, 4 * KB)]


@pytest.mark.parametrize(
    ("budget_windows", "max_over_read", "max_request_fraction"),
    [(8, 1.35, 0.85), (32, 1.2, 0.3), (128, 1.01, 0.13)],
)
def test_many_interleaved_streams_bound_over_read(budget_windows: int, max_over_read: float, max_request_fraction: float) -> None:
    """64 equal streams read in lockstep, the worst case for a shared budget."""
    streams, stream_bytes, chunk = 64, 512 * KB, 8 * KB
    data = bytes(streams * stream_bytes)
    f, raw = _read_ahead(data, window=64 * KB, budget_windows=budget_windows)

    _interleaved_streams(f, streams, stream_bytes, chunk)

    assert sum(n for _, n in raw.reads) <= max_over_read * len(data)
    assert len(raw.reads) <= max_request_fraction * (len(data) // chunk)


_FUZZ_SIZE = 300 * KB + 7


@pytest.mark.parametrize("raw_cls", [_CountingRaw, _ReadAtRaw], ids=["seek_read", "read_at"])
@pytest.mark.parametrize("budget_windows", [1, 3, 32])
@pytest.mark.parametrize(
    "window",
    [1, 7, 4 * KB, 128 * KB - 1, 128 * KB, 1024 * KB, _FUZZ_SIZE - 1, _FUZZ_SIZE, _FUZZ_SIZE + 1, 4 * _FUZZ_SIZE],
)
def test_interleaved_random_reads_match_source_bytes(window: int, budget_windows: int, raw_cls: type[_CountingRaw]) -> None:
    """Every read returns exactly the source bytes, whatever the window, budget or access pattern.

    Covers windows smaller than, equal to and larger than the file, sequential streams that
    interleave and overlap each other's cached windows, random seeks with every whence, and
    reads that are empty, unbounded or run past EOF.
    """
    data = os.urandom(_FUZZ_SIZE)
    raw = raw_cls(data)
    f = ReadAheadFile(raw, len(data), window, budget_windows)
    rng = random.Random(window * 31 + budget_windows)
    cursors = [rng.randrange(len(data)) for _ in range(8)]
    for _ in range(600):
        op = rng.random()
        n: int | None
        if op < 0.6:
            # Continue one of the sequential streams.
            i: int | None = rng.randrange(len(cursors))
            f.seek(cursors[i])  # type: ignore[index]
            n = rng.choice([1, rng.randrange(1, 2 * KB), rng.randrange(1, 64 * KB)])
        elif op < 0.9:
            # Random seek with any whence, then a read that may be empty, large or past EOF.
            whence = rng.choice([os.SEEK_SET, os.SEEK_CUR, os.SEEK_END])
            target = rng.randrange(len(data) + 1)
            offsets = {os.SEEK_SET: target, os.SEEK_CUR: target - f.tell(), os.SEEK_END: target - len(data)}
            f.seek(offsets[whence], whence)
            i = None
            n = rng.choice([0, 1, rng.randrange(1, 300 * KB), len(data) + 1])
        else:
            # Read to EOF.
            f.seek(rng.randrange(len(data) + 1))
            i = None
            n = rng.choice([None, -1])
        pos = f.tell()
        expected = data[pos:] if n is None or n < 0 else data[pos : pos + n]
        assert bytes(f.read(n)) == expected
        assert f.tell() == pos + len(expected)
        if i is not None:
            cursors[i] = f.tell() if f.tell() < len(data) else rng.randrange(len(data))
        _check_invariants(f, data)
    assert all(off >= 0 and n > 0 and off + n <= len(data) for off, n in raw.reads)


@pytest.mark.parametrize("window", [4 * KB, 64 * KB, 1024 * KB])
def test_short_reads_from_storage_return_a_correct_prefix(window: int) -> None:
    """If storage returns fewer bytes than asked, the caller gets a correct prefix, never wrong bytes."""
    data = os.urandom(200 * KB)
    f = ReadAheadFile(_ShortReadRaw(data, limit=3 * KB), len(data), window, 4)
    rng = random.Random(window)
    for _ in range(500):
        off = rng.randrange(len(data))
        f.seek(off)
        got = bytes(f.read(rng.randrange(1, 32 * KB)))
        assert got == data[off : off + len(got)]
        assert f.tell() == off + len(got)
        _check_invariants(f, data)


@pytest.mark.parametrize("window", [4 * KB, 64 * KB, 1024 * KB])
def test_concurrent_read_at_matches_source_bytes(window: int) -> None:
    """Arrow may call ``ReadAt`` on one file from several threads; the shared cache must stay consistent."""
    data = os.urandom(1024 * KB)
    pf = pa.PythonFile(ReadAheadFile(_ReadAtRaw(data), len(data), window, 4), mode="r")
    errors: list[tuple[int, int]] = []

    def reader(seed: int) -> None:
        rng = random.Random(seed)
        pos = rng.randrange(len(data))
        for _ in range(400):
            n = rng.randrange(1, 32 * KB)
            if rng.random() < 0.3:
                pos = rng.randrange(len(data))
            if bytes(pf.read_at(n, pos)) != data[pos : pos + n]:
                errors.append((pos, n))
            pos = (pos + n) % len(data)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert pf.size() == len(data)


def test_close_closes_the_underlying_stream() -> None:
    raw = _CountingRaw(b"abc")
    f = ReadAheadFile(raw, 3, 4 * KB)
    f.read(1)
    f.close()
    assert f.closed
    assert raw.closed
    assert f._windows == {}
    f.close()  # idempotent
