"""Streaming MATLAB 5 (.mat) reader for one top-level cell array.

Why this module exists (T-6-10): the KTH file
`data_SAAB_SIRS_77GHz_FMCW.mat` is a MATLAB 5.0 MAT-file (not v7.3/HDF5, so
`h5py` does not apply) whose single variable `data` is stored as **one
`miCOMPRESSED` element**: the whole 130x6 cell array is a single zlib stream of
1,500,217,539 bytes that inflates to 1,555,188,824 bytes [V 2026-12-02,
measured]. Consequences, both measured:

- `scipy.io.loadmat` has no lazy path here. It inflates the stream and
  materialises all 780 cells (75,868 complex segments) in one call. Peak RSS of
  that call is recorded in `docs/data_cards/kth_77ghz.md`.
- A compressed stream cannot be seeked, so "read only recording 42" is
  impossible by any method: the bytes of recording 42 only exist after
  inflating everything before them. The cheapest correct access pattern is
  therefore **one sequential streaming pass that writes a per-recording cache**
  (`airews.data.kth.build_cache`), after which every later read is an
  `np.load(..., mmap_mode="r")` of one small file.

This reader inflates in fixed-size chunks and parses the element stream as it
goes, so its peak memory is one chunk plus the largest single cell, not the
whole file.

Scope: exactly the subset of the MAT 5 format this file uses -- a top-level
cell array of char, real-double and complex-double matrices. Anything else
(structs, objects, sparse, v7.3) raises `MatFormatError` instead of being
guessed at.

Assumptions:
- [A] Little-endian file, as written by PCWIN64 MATLAB; the endian marker in
  the 128-byte header is checked and a big-endian file is rejected rather than
  byte-swapped untested.
- [A] MATLAB stores arrays column-major; numeric matrices are returned as
  Fortran-ordered NumPy arrays with the file's own dtype, no conversion.
- [A] Cells of a top-level cell array are stored in column-major order, so
  linear cell index k of a 130x6 array is (row k % 130, column k // 130).
  Verified against `scipy.io.loadmat` on the real file in T-6-10 (see
  `tests/unit/test_data_kth.py::test_streaming_reader_matches_scipy`).
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

__all__ = [
    "MatFormatError",
    "iter_cell_array",
    "read_mat_header",
]

# MAT 5 data types (Table 1-1 of the MAT-File Format reference).
_MI_INT8 = 1
_MI_UINT8 = 2
_MI_INT16 = 3
_MI_UINT16 = 4
_MI_INT32 = 5
_MI_UINT32 = 6
_MI_SINGLE = 7
_MI_DOUBLE = 9
_MI_INT64 = 12
_MI_UINT64 = 13
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MI_UTF8 = 16
_MI_UTF16 = 17
_MI_UTF32 = 18

_MI_DTYPE: dict[int, str] = {
    _MI_INT8: "<i1",
    _MI_UINT8: "<u1",
    _MI_INT16: "<i2",
    _MI_UINT16: "<u2",
    _MI_INT32: "<i4",
    _MI_UINT32: "<u4",
    _MI_SINGLE: "<f4",
    _MI_DOUBLE: "<f8",
    _MI_INT64: "<i8",
    _MI_UINT64: "<u8",
}

# MAT 5 array classes.
_MX_CELL = 1
_MX_STRUCT = 2
_MX_OBJECT = 3
_MX_CHAR = 4
_MX_SPARSE = 5

_MX_NAMES = {
    _MX_CELL: "cell",
    _MX_STRUCT: "struct",
    _MX_OBJECT: "object",
    _MX_CHAR: "char",
    _MX_SPARSE: "sparse",
    6: "double",
    7: "single",
    8: "int8",
    9: "uint8",
    10: "int16",
    11: "uint16",
    12: "int32",
    13: "uint32",
    14: "int64",
    15: "uint64",
}

_FLAG_COMPLEX = 0x08
_FLAG_LOGICAL = 0x02

_CHUNK = 1 << 20  # 1 MiB of compressed input per inflate call


class MatFormatError(RuntimeError):
    """The file is not the MAT 5 layout this reader supports."""


class _Stream:
    """Sequential reader over a (possibly deflated) byte range of a file.

    Supports `read` and `skip` only: a deflate stream has no seek.
    """

    def __init__(self, fh: BinaryIO, nbytes: int, *, compressed: bool) -> None:
        self._fh = fh
        self._remaining_in = nbytes
        self._dec = zlib.decompressobj() if compressed else None
        self._buf = bytearray()
        self.pos = 0  # position in the *uncompressed* stream

    def _fill(self, n: int) -> None:
        while len(self._buf) < n:
            if self._remaining_in <= 0:
                if self._dec is not None:
                    self._buf.extend(self._dec.flush())
                break
            raw = self._fh.read(min(_CHUNK, self._remaining_in))
            if not raw:
                break
            self._remaining_in -= len(raw)
            self._buf.extend(self._dec.decompress(raw) if self._dec else raw)

    def read(self, n: int) -> bytes:
        if n == 0:
            return b""
        self._fill(n)
        if len(self._buf) < n:
            raise MatFormatError(
                f"unexpected end of stream at byte {self.pos}: "
                f"wanted {n} bytes, got {len(self._buf)}"
            )
        out = bytes(self._buf[:n])
        del self._buf[:n]
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        """Discard n bytes without holding them all at once."""
        while n > 0:
            step = min(n, _CHUNK)
            self.read(step)
            n -= step


def _pad8(nbytes: int) -> int:
    return -nbytes % 8


def _read_element(s: _Stream) -> tuple[int, bytes]:
    """Read one data element (tag + padded data). Returns (data_type, data)."""
    raw = s.read(8)
    (word0,) = struct.unpack("<I", raw[:4])
    if (word0 >> 16) != 0:
        # Small Data Element Format: nbytes and type packed in word0, data in
        # the remaining 4 bytes of the tag.
        nbytes = word0 >> 16
        dtype = word0 & 0xFFFF
        if nbytes > 4:
            raise MatFormatError(
                f"small data element claims {nbytes} bytes (max 4) at {s.pos}"
            )
        return dtype, raw[4 : 4 + nbytes]
    (nbytes,) = struct.unpack("<I", raw[4:8])
    data = s.read(nbytes + _pad8(nbytes))
    return word0, data[:nbytes]


def _skip_element(s: _Stream) -> int:
    """Skip one data element. Returns the number of stream bytes consumed."""
    raw = s.read(8)
    (word0,) = struct.unpack("<I", raw[:4])
    if (word0 >> 16) != 0:
        return 8
    (nbytes,) = struct.unpack("<I", raw[4:8])
    s.skip(nbytes + _pad8(nbytes))
    return 8 + nbytes + _pad8(nbytes)


def _numeric(dtype: int, data: bytes, count: int, what: str) -> np.ndarray:
    np_dtype = _MI_DTYPE.get(dtype)
    if np_dtype is None:
        raise MatFormatError(f"{what}: unsupported numeric data type {dtype}")
    arr = np.frombuffer(data, dtype=np_dtype)
    if arr.size != count:
        raise MatFormatError(
            f"{what}: expected {count} values, element holds {arr.size}"
        )
    return arr


def _read_matrix(s: _Stream, *, depth: int = 0) -> Any:
    """Read one miMATRIX element and return its Python/NumPy value."""
    raw = s.read(8)
    (dtype,) = struct.unpack("<I", raw[:4])
    (nbytes,) = struct.unpack("<I", raw[4:8])
    if dtype != _MI_MATRIX:
        raise MatFormatError(
            f"expected miMATRIX ({_MI_MATRIX}) at byte {s.pos - 8}, got {dtype}"
        )
    return _read_matrix_body(s, nbytes, depth=depth)


def _read_matrix_body(s: _Stream, nbytes: int, *, depth: int) -> Any:
    start = s.pos
    if nbytes == 0:
        return np.zeros((0, 0))

    flag_type, flag_data = _read_element(s)
    if flag_type != _MI_UINT32 or len(flag_data) < 8:
        raise MatFormatError(f"bad array-flags element at byte {start}")
    flags_word, _nzmax = struct.unpack("<II", flag_data[:8])
    mx_class = flags_word & 0xFF
    flag_byte = (flags_word >> 8) & 0xFF
    is_complex = bool(flag_byte & _FLAG_COMPLEX)
    is_logical = bool(flag_byte & _FLAG_LOGICAL)

    dim_type, dim_data = _read_element(s)
    if dim_type != _MI_INT32:
        raise MatFormatError(f"bad dimensions element at byte {start}")
    dims = tuple(np.frombuffer(dim_data, dtype="<i4").tolist())

    _name_type, _name_data = _read_element(s)

    count = int(np.prod(dims)) if dims else 0

    if mx_class in (_MX_STRUCT, _MX_OBJECT, _MX_SPARSE):
        raise MatFormatError(
            f"MATLAB class '{_MX_NAMES.get(mx_class, mx_class)}' is not supported "
            f"by this reader (byte {start}); this file was expected to contain "
            "only char, double and cell arrays"
        )

    if mx_class == _MX_CELL:
        cells = [_read_matrix(s, depth=depth + 1) for _ in range(count)]
        value: Any = cells
    elif mx_class == _MX_CHAR:
        ctype, cdata = _read_element(s)
        if ctype in (_MI_UTF8, _MI_INT8, _MI_UINT8):
            value = cdata.decode("utf-8", errors="strict")
        elif ctype in (_MI_UINT16, _MI_UTF16):
            value = np.frombuffer(cdata, dtype="<u2").tobytes().decode("utf-16-le")
        else:
            raise MatFormatError(f"unsupported char data type {ctype} at {start}")
    else:
        rtype, rdata = _read_element(s)
        real = _numeric(rtype, rdata, count, f"real part at byte {start}")
        if is_complex:
            itype, idata = _read_element(s)
            imag = _numeric(itype, idata, count, f"imag part at byte {start}")
            arr = real.astype(np.complex128)
            arr += 1j * imag.astype(np.float64)
        elif is_logical:
            arr = real.astype(bool)
        else:
            arr = real.copy()
        value = arr.reshape(dims, order="F") if dims else arr

    consumed = s.pos - start
    if consumed > nbytes:
        raise MatFormatError(
            f"matrix at byte {start} overran its tag: {consumed} > {nbytes}"
        )
    if consumed < nbytes:
        s.skip(nbytes - consumed)
    return value


def read_mat_header(path: str | Path) -> dict[str, Any]:
    """Read the 128-byte header plus the first element tag, cheaply.

    Returns the header text, the MAT version words, whether the first element
    is compressed, and its byte length. Reads at most 136 bytes.
    """
    path = Path(path)
    with path.open("rb") as fh:
        header = fh.read(128)
        if len(header) < 128:
            raise MatFormatError(f"{path} is shorter than a MAT 5 header")
        tag = fh.read(8)
    text = header[:116].rstrip(b"\x00 ").decode("latin1")
    version, endian = struct.unpack("<H2s", header[124:128])
    if endian != b"IM":
        raise MatFormatError(
            f"{path}: endian marker {endian!r} is not little-endian 'IM'; "
            "this reader does not byte-swap"
        )
    dtype, nbytes = struct.unpack("<II", tag)
    return {
        "text": text,
        "version_word": version,
        "endian": endian.decode("ascii"),
        "first_element_type": dtype,
        "first_element_compressed": dtype == _MI_COMPRESSED,
        "first_element_nbytes": nbytes,
    }


def iter_cell_array(
    path: str | Path,
    *,
    want: Callable[[int], bool] | None = None,
    expected_dims: tuple[int, ...] | None = None,
) -> Iterator[tuple[int, Any]]:
    """Stream the cells of the single top-level cell array in a MAT 5 file.

    Yields `(linear_index, value)` in the file's own (column-major) order.
    Cells for which `want(linear_index)` is false are skipped without being
    decoded, but the bytes before them are still inflated -- a deflate stream
    cannot be seeked, so skipping saves memory and decode time, never I/O.

    `expected_dims` is asserted against the array's dimensions when given.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MAT file not found: {path}")
    with path.open("rb") as fh:
        fh.read(128)
        tag = fh.read(8)
        if len(tag) < 8:
            raise MatFormatError(f"{path}: no data element after the header")
        dtype, nbytes = struct.unpack("<II", tag)
        if dtype == _MI_COMPRESSED:
            s = _Stream(fh, nbytes, compressed=True)
            inner = _read_element_tag(s)
        elif dtype == _MI_MATRIX:
            s = _Stream(fh, nbytes, compressed=False)
            inner = (_MI_MATRIX, nbytes)
        else:
            raise MatFormatError(
                f"{path}: first element has type {dtype}; expected miMATRIX (14) "
                "or miCOMPRESSED (15)"
            )
        if inner[0] != _MI_MATRIX:
            raise MatFormatError(
                f"{path}: compressed element wraps type {inner[0]}, not miMATRIX"
            )
        yield from _iter_cells(s, inner[1], want=want, expected_dims=expected_dims)


def _read_element_tag(s: _Stream) -> tuple[int, int]:
    raw = s.read(8)
    (word0,) = struct.unpack("<I", raw[:4])
    if (word0 >> 16) != 0:
        raise MatFormatError("top-level element uses the small-element format")
    (nbytes,) = struct.unpack("<I", raw[4:8])
    return word0, nbytes


def _iter_cells(
    s: _Stream,
    nbytes: int,
    *,
    want: Callable[[int], bool] | None,
    expected_dims: tuple[int, ...] | None,
) -> Iterator[tuple[int, Any]]:
    start = s.pos
    flag_type, flag_data = _read_element(s)
    if flag_type != _MI_UINT32:
        raise MatFormatError("bad array-flags element for the top-level variable")
    (flags_word,) = struct.unpack("<I", flag_data[:4])
    mx_class = flags_word & 0xFF
    if mx_class != _MX_CELL:
        raise MatFormatError(
            f"top-level variable is a '{_MX_NAMES.get(mx_class, mx_class)}', "
            "not a cell array"
        )
    _dim_type, dim_data = _read_element(s)
    dims = tuple(np.frombuffer(dim_data, dtype="<i4").tolist())
    if expected_dims is not None and dims != expected_dims:
        raise MatFormatError(
            f"top-level cell array has dimensions {dims}, expected {expected_dims}"
        )
    _name_type, _name_data = _read_element(s)

    n_cells = int(np.prod(dims)) if dims else 0
    for k in range(n_cells):
        if want is None or want(k):
            yield k, _read_matrix(s)
        else:
            _skip_element(s)
    consumed = s.pos - start
    if consumed < nbytes:
        s.skip(nbytes - consumed)
