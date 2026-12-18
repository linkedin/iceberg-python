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
"""Bounded, adaptive read-ahead for positional reads on a seekable file.

Arrow's ORC reader fetches every column stream of a stripe separately, about 128 KB per ``ReadAt``,
and Arrow has no ORC equivalent of Parquet's ``pre_buffer`` to merge them. On a remote file system
each ``ReadAt`` is a separate request, so a large ORC file turns into tens of thousands of requests,
and every one pays the round trip to storage.

``ReadAheadFile`` sits between the reader and the storage stream. A read that misses its cache becomes
one larger request, and the following reads are served from the fetched window. ORC reads each column
stream sequentially but round-robins across all streams of a stripe, and Arrow overlaps the next
stripe, so a wide file has hundreds of streams in flight. A fixed large fetch per miss would evict most
windows before they are read. The fetch size is therefore learned per stream: it starts at
``min(read_ahead_bytes, 1 MiB)``, halves when a window is evicted before it is read to the end, and
doubles, up to ``read_ahead_bytes``, when a window is read to the end while no other window was evicted
unread. Cached bytes per open file are bounded by ``read_ahead_bytes * budget_windows``.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, cast

DEFAULT_BUDGET_WINDOWS = 32
INITIAL_FETCH_BYTES = 1024 * 1024
# Bounds the per-stream fetch sizes remembered for streams that have not continued yet.
MAX_TRACKED_STREAMS = 8192


class _Window:
    __slots__ = ("buf", "read_end", "fetch", "evictions")

    def __init__(self, buf: bytes, read_end: int, fetch: int, evictions: int):
        self.buf = buf
        self.read_end = read_end  # file offset up to which this window has been read
        self.fetch = fetch  # fetch size that produced it, used to size the stream's next fetch
        self.evictions = evictions  # unread evictions so far when it was fetched


class ReadAheadFile:
    """Seekable raw file that coalesces small positional reads into larger requests.

    It implements the file methods that ``pyarrow.PythonFile`` calls (``read``, ``seek``, ``tell``,
    ``close`` and ``closed``), so it can be handed to any Arrow reader.

    Args:
        stream: The underlying file. It needs ``close`` and either ``read_at(nbytes, offset)`` or
            ``seek`` and ``read``.
        size: Size of the file in bytes.
        read_ahead_bytes: Largest single fetch. Reads of at least this size go straight to ``stream``.
        budget_windows: Cached bytes are bounded by ``read_ahead_bytes * budget_windows``.
    """

    def __init__(self, stream: Any, size: int, read_ahead_bytes: int, budget_windows: int = DEFAULT_BUDGET_WINDOWS):
        if read_ahead_bytes <= 0:
            raise ValueError(f"read_ahead_bytes must be positive, got {read_ahead_bytes}")
        self._stream = stream
        self._size = size
        self._window = read_ahead_bytes
        self._budget = read_ahead_bytes * max(1, budget_windows)
        self._cached = 0
        self._windows: OrderedDict[int, _Window] = OrderedDict()
        # Next fetch size for a stream, keyed by the offset where the stream continues.
        self._next_fetch: OrderedDict[int, int] = OrderedDict()
        self._evictions = 0  # windows evicted before being read to the end
        self._pos = 0
        self._closed = False
        self._lock = threading.Lock()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._windows.clear()
            self._next_fetch.clear()
            self._stream.close()

    def size(self) -> int:
        return self._size

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self._pos = offset
        elif whence == os.SEEK_CUR:
            self._pos += offset
        elif whence == os.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self._pos

    def _pread(self, offset: int, nbytes: int) -> bytes:
        if hasattr(self._stream, "read_at"):
            return cast(bytes, self._stream.read_at(nbytes, offset))
        self._stream.seek(offset)
        return cast(bytes, self._stream.read(nbytes))

    def _retire(self, start: int) -> None:
        w = self._windows.pop(start)
        self._cached -= len(w.buf)
        end = start + len(w.buf)
        if w.read_end < end:
            self._evictions += 1
            key, fetch = w.read_end, max(1, w.fetch // 2)
        elif w.evictions == self._evictions:
            key, fetch = end, min(self._window, w.fetch * 2)
        else:
            # Another window was evicted unread while this one was cached: the budget is full, so don't grow.
            key, fetch = end, w.fetch
        self._next_fetch[key] = fetch
        self._next_fetch.move_to_end(key)
        while len(self._next_fetch) > MAX_TRACKED_STREAMS:
            self._next_fetch.popitem(last=False)

    def _read_range(self, offset: int, nbytes: int) -> bytes | memoryview:
        if nbytes >= self._window:
            return self._pread(offset, nbytes)
        for start, w in self._windows.items():
            end = start + len(w.buf)
            if start <= offset < end:
                self._windows.move_to_end(start)
                head = memoryview(w.buf)[offset - start : offset - start + nbytes]
                w.read_end = max(w.read_end, offset + len(head))
                if w.read_end >= end:
                    self._retire(start)
                if len(head) == nbytes:
                    return head
                # The read runs past this window: serve the rest from the next one.
                return bytes(head) + bytes(self._read_range(offset + len(head), nbytes - len(head)))
        fetch = self._next_fetch.pop(offset, min(self._window, INITIAL_FETCH_BYTES))
        end = min(offset + max(nbytes, fetch), self._size)
        # Stop the fetch where the next cached window begins, so cached bytes are not read twice.
        for start in self._windows:
            if offset + nbytes <= start < end:
                end = start
        buf = self._pread(offset, end - offset)
        if len(buf) > nbytes:
            self._windows[offset] = _Window(buf, offset + nbytes, fetch, self._evictions)
            self._cached += len(buf)
            while self._cached > self._budget:
                self._retire(next(iter(self._windows)))
        else:
            # Nothing was read ahead; keep the stream's size instead of growing it back.
            self._next_fetch[offset + len(buf)] = fetch
        return memoryview(buf)[:nbytes]

    def read(self, nbytes: int | None = None) -> bytes | memoryview:
        with self._lock:
            remaining = self._size - self._pos
            if nbytes is None or nbytes < 0 or nbytes > remaining:
                nbytes = max(0, remaining)
            if nbytes == 0:
                return b""
            data = self._read_range(self._pos, nbytes)
            self._pos += len(data)
            return data
