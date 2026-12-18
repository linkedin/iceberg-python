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
"""Read-ahead on the ArrowScan read path, configured through the FileIO ``read-ahead-bytes`` property."""

import pickle
import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq
import pytest

from pyiceberg.expressions import AlwaysTrue
from pyiceberg.io import load_file_io
from pyiceberg.io.pyarrow import (
    READ_AHEAD_BYTES,
    ArrowScan,
    PyArrowFileIO,
    _open_data_file,
    _read_deletes,
)
from pyiceberg.io.read_ahead import ReadAheadFile
from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
from pyiceberg.partitioning import PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import FileScanTask
from pyiceberg.table.metadata import TableMetadataV2
from pyiceberg.typedef import Record
from pyiceberg.types import BooleanType, DoubleType, ListType, LongType, NestedField, StringType, StructType

KB = 1024
MB = 1024 * KB

_SCHEMA = Schema(
    NestedField(1, "id", LongType(), required=False),
    NestedField(2, "name", StringType(), required=False),
    NestedField(3, "value", DoubleType(), required=False),
    NestedField(4, "flag", BooleanType(), required=False),
    NestedField(5, "tags", ListType(6, LongType(), element_required=False), required=False),
    NestedField(
        7,
        "point",
        StructType(NestedField(8, "x", LongType(), required=False), NestedField(9, "y", StringType(), required=False)),
        required=False,
    ),
)
_NAME_MAPPING = (
    '[{"field-id": 1, "names": ["id"]}, {"field-id": 2, "names": ["name"]}, {"field-id": 3, "names": ["value"]},'
    ' {"field-id": 4, "names": ["flag"]}, {"field-id": 5, "names": ["tags"], "fields": [{"field-id": 6, "names": ["element"]}]},'
    ' {"field-id": 7, "names": ["point"], "fields": [{"field-id": 8, "names": ["x"]}, {"field-id": 9, "names": ["y"]}]}]'
)


def _arrow_table(rows: int) -> pa.Table:
    rng = random.Random(0)
    return pa.table(
        {
            "id": pa.array([None if i % 13 == 0 else i for i in range(rows)], type=pa.int64()),
            "name": pa.array([None if i % 17 == 0 else f"name-{i}-" + "x" * (i % 40) for i in range(rows)]),
            "value": pa.array([rng.random() for _ in range(rows)]),
            "flag": pa.array([i % 3 == 0 for i in range(rows)]),
            "tags": pa.array([list(range(i % 5)) for i in range(rows)], type=pa.list_(pa.int64())),
            "point": pa.array(
                [{"x": i, "y": str(i)} for i in range(rows)], type=pa.struct([("x", pa.int64()), ("y", pa.string())])
            ),
        }
    )


def _data_file(path: Path, file_format: FileFormat, rows: int) -> DataFile:
    data_file = DataFile.from_args(
        content=DataFileContent.DATA,
        file_path=str(path),
        file_format=file_format,
        partition=Record(),
        file_size_in_bytes=path.stat().st_size,
        record_count=rows,
    )
    data_file.spec_id = 0
    return data_file


def _scan(tmp_path: Path, io: Any, data_file: DataFile) -> pa.Table:
    metadata = TableMetadataV2(
        location=f"file://{tmp_path}/table",
        last_column_id=9,
        format_version=2,
        schemas=[_SCHEMA],
        partition_specs=[PartitionSpec()],
        properties={"schema.name-mapping.default": _NAME_MAPPING},
    )
    scan = ArrowScan(table_metadata=metadata, io=io, projected_schema=_SCHEMA, row_filter=AlwaysTrue())
    return scan.to_table([FileScanTask(data_file=data_file)])


@pytest.fixture(scope="module")
def orc_file(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pa.Table]:
    path = tmp_path_factory.mktemp("orc") / "data.orc"
    table = _arrow_table(50_000)
    orc.write_table(table, str(path), stripe_size=64 * KB, compression="zstd")
    assert orc.ORCFile(str(path)).nstripes > 1
    return path, table


@pytest.fixture(scope="module")
def parquet_file(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pa.Table]:
    path = tmp_path_factory.mktemp("parquet") / "data.parquet"
    table = _arrow_table(5_000)
    pq.write_table(table, str(path), row_group_size=1_000)
    return path, table


def _count_reads() -> Any:
    original = ReadAheadFile._pread
    return patch.object(ReadAheadFile, "_pread", autospec=True, side_effect=original)


@pytest.mark.parametrize(
    ("properties", "expected"),
    [
        # Not configured: ORC is read ahead with 8 MiB.
        ({}, 8 * MB),
        ({"read-ahead-bytes": "131072"}, 128 * KB),
        ({"read-ahead-bytes": "33554432"}, 32 * MB),
    ],
    ids=["unset", "128KiB", "32MiB"],
)
def test_orc_is_read_ahead_with_the_configured_size(
    orc_file: tuple[Path, pa.Table], properties: dict[str, str], expected: int
) -> None:
    """The read-ahead size actually used for an ORC file: 8 MiB unless the FileIO property sets another."""
    path, _ = orc_file
    data_file = _data_file(path, FileFormat.ORC, 0)
    with patch("pyiceberg.io.pyarrow.ReadAheadFile", wraps=ReadAheadFile) as wrapper:
        with _open_data_file(PyArrowFileIO(properties), data_file) as f:
            assert isinstance(f, pa.PythonFile)
            assert f.read() == path.read_bytes()
    wrapper.assert_called_once()
    _, size, read_ahead_bytes = wrapper.call_args.args
    assert read_ahead_bytes == expected
    assert size == path.stat().st_size


def test_zero_disables_read_ahead(orc_file: tuple[Path, pa.Table]) -> None:
    path, _ = orc_file
    io = PyArrowFileIO({READ_AHEAD_BYTES: "0"})
    with patch.object(ReadAheadFile, "__init__", side_effect=AssertionError("read-ahead must be off")):
        with _open_data_file(io, _data_file(path, FileFormat.ORC, 0)) as f:
            assert not isinstance(f, pa.PythonFile)
            assert f.read() == path.read_bytes()


@pytest.mark.parametrize("value", ["-1", "abc"])
def test_invalid_value_is_rejected(orc_file: tuple[Path, pa.Table], value: str) -> None:
    path, _ = orc_file
    with pytest.raises(ValueError, match=READ_AHEAD_BYTES):
        _open_data_file(PyArrowFileIO({READ_AHEAD_BYTES: value}), _data_file(path, FileFormat.ORC, 0))


@pytest.mark.parametrize("properties", [{}, {READ_AHEAD_BYTES: "33554432"}])
def test_parquet_is_never_wrapped(parquet_file: tuple[Path, pa.Table], properties: dict[str, str]) -> None:
    path, _ = parquet_file
    io = PyArrowFileIO(properties)
    with patch.object(ReadAheadFile, "__init__", side_effect=AssertionError("parquet must not be wrapped")):
        with _open_data_file(io, _data_file(path, FileFormat.PARQUET, 0)) as f:
            assert not isinstance(f, pa.PythonFile)
        assert _scan(path.parent, io, _data_file(path, FileFormat.PARQUET, 5_000)).num_rows == 5_000


@pytest.mark.parametrize("value", [None, "0", "1", "4096", "131072", "1048576", "33554432", "1073741824"])
def test_orc_scan_output_is_identical_for_any_read_ahead_size(
    tmp_path: Path, orc_file: tuple[Path, pa.Table], value: str | None
) -> None:
    path, _ = orc_file
    data_file = _data_file(path, FileFormat.ORC, 50_000)
    baseline = _scan(tmp_path, PyArrowFileIO({READ_AHEAD_BYTES: "0"}), data_file)
    properties = {} if value is None else {READ_AHEAD_BYTES: value}
    with _count_reads() as preads:
        result = _scan(tmp_path, PyArrowFileIO(properties), data_file)
    assert result.equals(baseline)
    assert result.num_rows == 50_000
    assert preads.called == (value != "0")


def test_larger_read_ahead_issues_fewer_requests(tmp_path: Path, orc_file: tuple[Path, pa.Table]) -> None:
    path, _ = orc_file
    data_file = _data_file(path, FileFormat.ORC, 50_000)

    def requests(value: str) -> int:
        with _count_reads() as preads:
            _scan(tmp_path, PyArrowFileIO({READ_AHEAD_BYTES: value}), data_file)
        return preads.call_count

    assert requests("1024") > requests("16384") > requests("1048576")


def test_property_reaches_the_reader_through_load_file_io(tmp_path: Path, orc_file: tuple[Path, pa.Table]) -> None:
    """FileIO properties survive the round trip workers use (properties dict -> load_file_io)."""
    path, _ = orc_file
    io = load_file_io(properties={READ_AHEAD_BYTES: str(32 * MB)}, location=str(tmp_path))
    rebuilt = load_file_io(properties=pickle.loads(pickle.dumps(dict(io.properties))), location=str(tmp_path))
    with patch("pyiceberg.io.pyarrow.ReadAheadFile", wraps=ReadAheadFile) as wrapper:
        _scan(tmp_path, rebuilt, _data_file(path, FileFormat.ORC, 50_000))
    assert wrapper.call_args.args[2] == 32 * MB


@pytest.mark.parametrize("value", [None, "0", "4096"])
def test_orc_position_deletes_are_read_through_the_same_path(tmp_path: Path, value: str | None) -> None:
    deletes_path = tmp_path / "deletes.orc"
    orc.write_table(pa.table({"file_path": ["a", "a", "b"], "pos": [1, 3, 5]}), str(deletes_path))
    properties = {} if value is None else {READ_AHEAD_BYTES: value}
    with _count_reads() as preads:
        deletes = _read_deletes(
            PyArrowFileIO(properties), DataFile.from_args(file_path=str(deletes_path), file_format=FileFormat.ORC)
        )
    assert {k: v.to_pylist() for k, v in deletes.items()} == {"a": [1, 3], "b": [5]}
    assert preads.called == (value != "0")


@pytest.fixture(scope="module")
def large_orc_deletes(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataFile, dict[str, pa.ChunkedArray]]:
    """A multi-stripe ORC position delete file covering many data files, and its deletes read without read-ahead."""
    rng = random.Random(0)
    expected: dict[str, list[int]] = {}
    file_paths, positions = [], []
    for i in range(300):
        path = f"s3://warehouse/db/table/data/{i:05d}-" + "x" * (i % 37) + ".orc"
        pos = rng.sample(range(10_000_000), 4_000)
        expected[path] = pos
        file_paths.extend([path] * len(pos))
        positions.extend(pos)
    table = pa.table({"file_path": file_paths, "pos": pa.array(positions, type=pa.int64())})
    deletes_path = tmp_path_factory.mktemp("deletes") / "deletes.orc"
    orc.write_table(table, str(deletes_path), stripe_size=64 * KB, compression="zstd")
    assert orc.ORCFile(str(deletes_path)).nstripes > 10
    data_file = DataFile.from_args(
        file_path=str(deletes_path), file_format=FileFormat.ORC, file_size_in_bytes=deletes_path.stat().st_size
    )
    baseline = _read_deletes(PyArrowFileIO({READ_AHEAD_BYTES: "0"}), data_file)
    assert {k: v.to_pylist() for k, v in baseline.items()} == expected
    return data_file, baseline


@pytest.mark.parametrize("budget_windows", [1, 32])
@pytest.mark.parametrize("value", [None, "1", "4096", "16384", "131072", "1048576", "1073741824"])
def test_large_orc_position_deletes_match_without_read_ahead(
    large_orc_deletes: tuple[DataFile, dict[str, pa.ChunkedArray]], value: str | None, budget_windows: int
) -> None:
    """Position deletes from a large multi-stripe ORC file are identical for any read-ahead size and cache budget.

    Small sizes and a one-window budget force many fetches, evictions of partly read windows and reads
    that span windows.
    """
    data_file, baseline = large_orc_deletes
    properties = {} if value is None else {READ_AHEAD_BYTES: value}

    def with_budget(stream: Any, size: int, read_ahead_bytes: int) -> ReadAheadFile:
        return ReadAheadFile(stream, size, read_ahead_bytes, budget_windows)

    with patch("pyiceberg.io.pyarrow.ReadAheadFile", side_effect=with_budget), _count_reads() as preads:
        deletes = _read_deletes(PyArrowFileIO(properties), data_file)

    assert deletes.keys() == baseline.keys()
    for path, positions in deletes.items():
        assert positions.equals(baseline[path])
    assert preads.called
    assert all(
        call.args[1] >= 0 and call.args[2] > 0 and call.args[1] + call.args[2] <= data_file.file_size_in_bytes
        for call in preads.call_args_list
    )


def test_stream_is_closed_if_wrapping_fails(orc_file: tuple[Path, pa.Table]) -> None:
    path, _ = orc_file
    stream = MagicMock()
    stream.size.return_value = path.stat().st_size
    io = MagicMock()
    io.properties = {}
    io.new_input.return_value.open.return_value = stream
    with (
        patch("pyiceberg.io.pyarrow.ReadAheadFile", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        _open_data_file(io, _data_file(path, FileFormat.ORC, 0))
    stream.close.assert_called_once_with()
