"""Row-aligned ``.ple`` files: an n-gram HASH-table (PLE) laid out for random row reads.

Why this exists
---------------
A per-layer-embedding (PLE) table for an n-gram-hashed model is huge (the
35B-A3B qwen4exp table is 160,003,584 rows x 128 dims, 14.08 GB at Q5_0) but a
token only ever touches ``n_heads`` (16) rows of it. The host hashes the token
history into global row ids (:func:`ple_hash_rows`), then gathers those rows.
That is a *row-indexed* read pattern, so the table is served row-by-row
(``GET /ple/<sha>/<row>``) and never has to be downloaded whole.

This module is the format + the hash + a minimal streaming GGUF reader. It is
stdlib-only (numpy is used opportunistically for dequantisation).

File layout (little-endian, header padded to a multiple of 64 bytes)::

    off  size  field
      0     8  magic            b"AWPLEROW"
      8     4  version          u32 (1)
     12     4  dtype            u32, ggml tensor type id of the ROW bytes
     16     4  header_len       u32, offset of row 0 (multiple of 64)
     20     4  row_bytes        u32
     24     8  n_rows          u64
     32    32  body_sha256      sha256 of every row byte (== the URL id)
     64     4  params_len      u32, bytes of JSON that follow the fixed block
     68     4  flags           u32 (0)
     72     4  row_elems       u32, scalar values per row (128)
     76     4  reserved        u32 (0)
     80     N  params JSON      canonical (sorted keys, no spaces), UTF-8
      ..       zero pad to header_len
    header_len + row * row_bytes   row ``row`` (row-aligned, no per-row header)

``row`` is the GLOBAL hash row id (``_ple_hash_rows`` output) for a full-table
file. A *window* file (``--rows A:B``) holds rows A..B-1 at file rows 0..B-A-1
and records ``source.row_base = A``; the server always addresses FILE rows.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from typing import Dict, Iterator, Optional, Sequence, Tuple

MAGIC = b"AWPLEROW"
VERSION = 1
FIXED_BLOCK = 80
HEADER_ALIGN = 64
MAX_HEADER = 4096  # edge servers read the header with ONE ranged read of this size
_FIXED = struct.Struct("<8sIIIIQ32sIIII")
assert _FIXED.size == FIXED_BLOCK

#: ggml type id -> (name, values per block, bytes per block)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    6: ("Q5_0", 32, 22),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
}
TYPE_BY_NAME = {v[0].lower(): k for k, v in GGML_TYPES.items()}


class PleFormatError(ValueError):
    pass


# --------------------------------------------------------------------------- header


def row_bytes_for(ggml_type: int, row_elems: int) -> int:
    if ggml_type not in GGML_TYPES:
        raise PleFormatError(f"unsupported ggml type {ggml_type}")
    _, bs, tb = GGML_TYPES[ggml_type]
    if row_elems % bs:
        raise PleFormatError(f"row of {row_elems} is not a whole number of {bs}-blocks")
    return (row_elems // bs) * tb


def build_header(*, dtype: int, n_rows: int, row_elems: int, body_sha256: bytes,
                 params: dict) -> bytes:
    """Serialise the header. Deterministic: same inputs -> same bytes."""
    if len(body_sha256) != 32:
        raise PleFormatError("body_sha256 must be 32 raw bytes")
    blob = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header_len = (FIXED_BLOCK + len(blob) + HEADER_ALIGN - 1) // HEADER_ALIGN * HEADER_ALIGN
    if header_len > MAX_HEADER:
        raise PleFormatError(f"header {header_len} B exceeds {MAX_HEADER}")
    fixed = _FIXED.pack(MAGIC, VERSION, dtype, header_len, row_bytes_for(dtype, row_elems),
                        n_rows, body_sha256, len(blob), 0, row_elems, 0)
    return fixed + blob + b"\0" * (header_len - FIXED_BLOCK - len(blob))


def parse_header(buf: bytes) -> dict:
    """Parse the first <=4096 bytes of a .ple file into a manifest dict."""
    if len(buf) < FIXED_BLOCK:
        raise PleFormatError("short header")
    (magic, version, dtype, header_len, row_bytes, n_rows, body, params_len, _flags,
     row_elems, _res) = _FIXED.unpack_from(buf, 0)
    if magic != MAGIC:
        raise PleFormatError("bad magic (not a .ple file)")
    if version != VERSION:
        raise PleFormatError(f"unsupported .ple version {version}")
    if header_len % HEADER_ALIGN or header_len < FIXED_BLOCK + params_len or header_len > MAX_HEADER:
        raise PleFormatError(f"bad header_len {header_len}")
    if len(buf) < FIXED_BLOCK + params_len:
        raise PleFormatError("header truncated")
    params = json.loads(buf[FIXED_BLOCK:FIXED_BLOCK + params_len].decode("utf-8"))
    return {
        "magic": MAGIC.decode(),
        "version": version,
        "dtype": dtype,
        "dtype_name": GGML_TYPES.get(dtype, (f"type{dtype}",))[0],
        "header_len": header_len,
        "row_bytes": row_bytes,
        "n_rows": n_rows,
        "row_elems": row_elems,
        "body_sha256": body.hex(),
        "sha": body.hex(),
        **params,
    }


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        m = parse_header(f.read(MAX_HEADER))
    m["file_size"] = os.path.getsize(path)
    expect = m["header_len"] + m["n_rows"] * m["row_bytes"]
    if m["file_size"] != expect:
        raise PleFormatError(f"{path}: size {m['file_size']} != header_len+rows*row_bytes {expect}")
    return m


def row_offset(m: dict, row: int) -> int:
    return m["header_len"] + row * m["row_bytes"]


# --------------------------------------------------------------------------- hash


class HashParams:
    """The qwen4exp.ple.* metadata that defines the row hash."""

    __slots__ = ("eos", "ngram", "per_gram", "mults", "offsets", "vocabs")

    def __init__(self, eos: int, ngram: int, per_gram: int, mults: Sequence[int],
                 offsets: Sequence[int], vocabs: Sequence[int]):
        self.eos = int(eos)
        self.ngram = int(ngram)
        self.per_gram = int(per_gram)
        self.mults = [int(x) for x in mults]
        self.offsets = [int(x) for x in offsets]
        self.vocabs = [int(x) for x in vocabs]
        if len(self.offsets) != len(self.vocabs):
            raise PleFormatError("head_offsets/head_vocab_sizes length mismatch")
        if len(self.mults) < self.ngram:
            raise PleFormatError("fewer layer_multipliers than ngram_size")
        if (self.ngram - 1) * self.per_gram != len(self.offsets):
            raise PleFormatError("(ngram_size-1)*heads_per_ngram != n_heads")

    @property
    def n_heads(self) -> int:
        return len(self.offsets)

    @classmethod
    def from_gguf_meta(cls, meta: dict) -> "HashParams":
        return cls(meta["qwen4exp.ple.eos_token_id"], meta["qwen4exp.ple.ngram_size"],
                   meta["qwen4exp.ple.heads_per_ngram"], meta["qwen4exp.ple.layer_multipliers"],
                   meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"])

    @classmethod
    def from_manifest(cls, m: dict) -> "HashParams":
        h = m["hash"]
        return cls(h["eos_token_id"], h["ngram_size"], h["heads_per_ngram"],
                   h["layer_multipliers"], h["head_offsets"], h["head_vocab_sizes"])

    def to_json(self) -> dict:
        # multipliers are uint64: strings, so a JS JSON.parse cannot round them
        return {
            "eos_token_id": self.eos,
            "ngram_size": self.ngram,
            "heads_per_ngram": self.per_gram,
            "layer_multipliers": [str(x) for x in self.mults],
            "head_offsets": self.offsets,
            "head_vocab_sizes": self.vocabs,
        }


_MASK64 = (1 << 64) - 1


def ple_hash_rows(history: Sequence[int], p: HashParams) -> Tuple[int, ...]:
    """Global PLE row ids for the LAST token of ``history``.

    Verbatim mirror of ``AwzealQwen4Engine._ple_hash_rows`` (itself an exact
    port of ``llm_graph_input_qwen4exp_ple::set_input``): the n-gram context is
    cut at the first eos / out-of-range position and padded with eos.
    """
    if not history:
        raise PleFormatError("empty history")
    ctx = [history[-1]]
    cut = False
    for s in range(1, p.ngram):
        idx = len(history) - 1 - s
        t = -1 if (cut or idx < 0) else history[idx]
        cut = cut or (t < 0) or (t == p.eos)
        ctx.append(p.eos if cut else t)
    rows = [0] * p.n_heads
    for n in range(2, p.ngram + 1):
        mixed = (ctx[0] * p.mults[0]) & _MASK64
        for j in range(1, n):
            mixed ^= (ctx[j] * p.mults[j]) & _MASK64
        base = (n - 2) * p.per_gram
        for g in range(p.per_gram):
            hi = base + g
            rows[hi] = int((mixed % p.vocabs[hi]) + p.offsets[hi])
    return tuple(rows)


# --------------------------------------------------------------------------- GGUF


class GgufTensor:
    __slots__ = ("name", "dims", "ggml_type", "offset", "nbytes")

    def __init__(self, name, dims, ggml_type, offset, nbytes):
        self.name, self.dims, self.ggml_type = name, tuple(dims), ggml_type
        self.offset, self.nbytes = offset, nbytes


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
           10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path: str, keep: Tuple[str, ...] = ("general.", "qwen4exp.ple.")
              ) -> Tuple[dict, Dict[str, GgufTensor], int]:
    """Parse a GGUF v3 header: (meta, tensors, data_offset). Streams; keeps only
    metadata whose key starts with one of ``keep`` (the tokenizer arrays are
    skipped, not materialised)."""

    def rstr(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rval(f, t, want):
        if t == 8:
            if want:
                return rstr(f)
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            return None
        if t in _SCALAR:
            sz = struct.calcsize(_SCALAR[t])
            raw = f.read(sz)
            return struct.unpack(_SCALAR[t], raw)[0] if want else None
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            if et == 8:
                if want:
                    return [rstr(f) for _ in range(ln)]
                for _ in range(ln):
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                return None
            if et in _SCALAR:
                sz = struct.calcsize(_SCALAR[et])
                if want:
                    return list(struct.unpack("<" + _SCALAR[et][1] * ln, f.read(sz * ln)))
                f.seek(sz * ln, 1)
                return None
            return [rval(f, et, want) for _ in range(ln)]
        raise PleFormatError(f"unsupported GGUF value type {t}")

    meta: dict = {}
    tensors: Dict[str, GgufTensor] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise PleFormatError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise PleFormatError(f"expected GGUF v3, got {ver}")
        for _ in range(nkv):
            k = rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            want = k.startswith(keep)
            v = rval(f, t, want)
            if want:
                meta[k] = v
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims:
                ne *= d
            if tt in GGML_TYPES:
                _, bs, tb = GGML_TYPES[tt]
                nbytes = (ne // bs) * tb
            else:
                nbytes = -1  # unknown block geometry; only matters if it is the PLE tensor
            tensors[name] = GgufTensor(name, dims, tt, off, nbytes)
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
    return meta, tensors, data_off


# --------------------------------------------------------------------------- io helpers

_PREAD_LOCK = threading.Lock()


def open_rdonly(path: str) -> int:
    """Open ``path`` read-only in binary mode (cross-platform)."""
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))


def pread(fd: int, n: int, offset: int, lock: Optional[threading.Lock] = None) -> bytes:
    """Read up to ``n`` bytes at ``offset`` without disturbing other readers.

    Uses ``os.pread`` on POSIX; falls back to a locked ``lseek`` + ``read`` loop
    on platforms without ``os.pread`` (Windows).
    """
    if hasattr(os, "pread"):
        return os.pread(fd, n, offset)
    with lock or _PREAD_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        rem = n
        while rem > 0:
            chunk = os.read(fd, rem)
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)


def advise_dontneed(fd: int, offset: int, length: int) -> None:
    """Drop page cache for a streamed range so a 14 GB pass never holds RAM."""
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def iter_chunks(fd: int, start: int, length: int, chunk: int) -> Iterator[Tuple[int, bytes]]:
    """pread ``length`` bytes from ``start`` in ``chunk``-sized pieces, dropping
    the page cache behind us. Yields (relative_offset, bytes)."""
    done = 0
    while done < length:
        n = min(chunk, length - done)
        buf = pread(fd, n, start + done)
        if len(buf) != n:
            raise PleFormatError(f"short read at {start + done}: {len(buf)} of {n}")
        yield done, buf
        advise_dontneed(fd, start + done, n)
        done += n


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
