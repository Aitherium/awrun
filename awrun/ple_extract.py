"""Stream a PLE tensor out of a GGUF into a row-aligned ``.ple`` file, and prove it.

    awrun ple-extract  model.gguf out.ple [--rows A:B] [--dtype native|f16|q4_0]
    awrun ple-verify   model.gguf out.ple [--sample N] [--seed S]

Memory: one ``--chunk-mib`` buffer (default 32) plus the page cache the kernel
lends us, which is returned with ``posix_fadvise(DONTNEED)`` after every chunk,
so a 14 GB table streams in well under 2 GiB. The extractor is deterministic:
the same GGUF window always yields the same bytes (no timestamps, no paths).

``--dtype native`` (default) copies the tensor's own row bytes, so the .ple body
IS the GGUF bytes and equality is checkable by plain ``cmp``. ``f16`` and
``q4_0`` are derived variants (lossy only where the target is narrower than the
source) and need numpy; ``ple-verify`` re-derives them from the GGUF to compare.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from typing import Optional, Tuple

from . import ple_format as fmt

TENSOR = "per_layer_token_embd.weight"
DEFAULT_CHUNK = 32 << 20


# --------------------------------------------------------------------------- dequant


def _np():
    try:
        import numpy as np  # noqa: WPS433
        return np
    except Exception as exc:  # pragma: no cover - environment dependent
        raise fmt.PleFormatError("this dtype conversion needs numpy (pip install numpy)") from exc


def to_f32(src_type: int, buf: bytes, row_elems: int):
    """Dequantise row-aligned ggml bytes to a float32 ndarray [n_rows, row_elems]."""
    np = _np()
    rb = fmt.row_bytes_for(src_type, row_elems)
    n = len(buf) // rb
    a = np.frombuffer(buf, dtype=np.uint8)
    if src_type == 0:
        return a.view("<f4").reshape(n, row_elems).astype(np.float32)
    if src_type == 1:
        return a.view("<f2").reshape(n, row_elems).astype(np.float32)
    if src_type == 30:
        u = a.view("<u2").reshape(n, row_elems).astype(np.uint32) << 16
        return u.view(np.float32)
    nb = row_elems // 32
    if src_type == 8:  # Q8_0: f16 d, 32 x i8
        blk = a.reshape(n, nb, 34)
        d = np.ascontiguousarray(blk[:, :, :2]).view("<f2").astype(np.float32)  # [n,nb,1]
        q = blk[:, :, 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(n, row_elems)
    if src_type == 6:  # Q5_0: f16 d, u32 qh, 16 x (lo|hi nibble)
        blk = a.reshape(n, nb, 22)
        d = np.ascontiguousarray(blk[:, :, :2]).view("<f2").astype(np.float32)
        qh = np.ascontiguousarray(blk[:, :, 2:6]).view("<u4").astype(np.uint32)  # [n,nb,1]
        qs = blk[:, :, 6:]
        j = np.arange(16, dtype=np.uint32)
        xh0 = ((qh >> j) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        x0 = ((qs & 0x0F).astype(np.uint32) | xh0).astype(np.int32) - 16
        x1 = ((qs >> 4).astype(np.uint32) | xh1).astype(np.int32) - 16
        out = np.concatenate([x0, x1], axis=2).astype(np.float32) * d
        return out.reshape(n, row_elems)
    if src_type == 2:  # Q4_0: f16 d, 16 x (lo|hi nibble)
        blk = a.reshape(n, nb, 18)
        d = np.ascontiguousarray(blk[:, :, :2]).view("<f2").astype(np.float32)
        qs = blk[:, :, 2:]
        x0 = (qs & 0x0F).astype(np.int32) - 8
        x1 = (qs >> 4).astype(np.int32) - 8
        return (np.concatenate([x0, x1], axis=2).astype(np.float32) * d).reshape(n, row_elems)
    raise fmt.PleFormatError(f"cannot dequantise ggml type {src_type}")


def from_f32(dst_type: int, x, row_elems: int) -> bytes:
    """float32 [n,row_elems] -> row-aligned ggml bytes of ``dst_type``."""
    np = _np()
    n = x.shape[0]
    if dst_type == 1:
        return x.astype("<f2").tobytes()
    if dst_type == 0:
        return x.astype("<f4").tobytes()
    if dst_type == 2:  # Q4_0, ggml reference quantiser (round-half-up, clamp 15)
        nb = row_elems // 32
        xb = x.reshape(n, nb, 32)
        amax_idx = np.abs(xb).argmax(axis=2)
        mx = np.take_along_axis(xb, amax_idx[:, :, None], axis=2)  # signed max-abs value
        d = mx / -8.0
        with np.errstate(divide="ignore", invalid="ignore"):
            idv = np.where(d != 0, 1.0 / d, 0.0).astype(np.float32)
        q = np.minimum(15, (xb * idv + 8.5).astype(np.int32)).astype(np.uint8)
        packed = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
        out = np.empty((n, nb, 18), dtype=np.uint8)
        out[:, :, :2] = d.astype("<f2").view(np.uint8).reshape(n, nb, 2)
        out[:, :, 2:] = packed
        return out.tobytes()
    raise fmt.PleFormatError(f"cannot encode ggml type {dst_type}")


def convert(src_type: int, dst_type: int, buf: bytes, row_elems: int) -> bytes:
    if src_type == dst_type:
        return bytes(buf)
    return from_f32(dst_type, to_f32(src_type, buf, row_elems), row_elems)


# --------------------------------------------------------------------------- locate


def locate(gguf: str, tensor: str = TENSOR) -> Tuple[dict, fmt.GgufTensor, int, int, int]:
    """(meta, tensor, abs_start, row_elems, n_rows) for the 2-D PLE tensor."""
    meta, tensors, data_off = fmt.read_gguf(gguf)
    if tensor not in tensors:
        raise fmt.PleFormatError(f"{gguf}: no tensor {tensor!r}")
    t = tensors[tensor]
    if len(t.dims) != 2:
        raise fmt.PleFormatError(f"{tensor}: expected 2 dims, got {t.dims}")
    if t.nbytes < 0:
        raise fmt.PleFormatError(f"{tensor}: ggml type {t.ggml_type} geometry unknown")
    row_elems, n_rows = t.dims
    return meta, t, data_off + t.offset, row_elems, n_rows


def parse_window(spec: Optional[str], n_rows: int) -> Tuple[int, int]:
    if not spec:
        return 0, n_rows
    a, _, b = spec.partition(":")
    lo = int(a or 0)
    hi = int(b) if b else n_rows
    if not 0 <= lo < hi <= n_rows:
        raise fmt.PleFormatError(f"--rows {spec!r} outside 0..{n_rows}")
    return lo, hi


def build_params(meta: dict, t: fmt.GgufTensor, src_row_bytes: int, lo: int, dst_type: int) -> dict:
    hp = fmt.HashParams.from_gguf_meta(meta)
    return {
        "hash": hp.to_json(),
        "source": {
            "tensor": t.name,
            "ggml_type": t.ggml_type,
            "ggml_type_name": fmt.GGML_TYPES[t.ggml_type][0],
            "dims": list(t.dims),
            "src_row_bytes": src_row_bytes,
            "row_base": lo,
            "model": meta.get("general.name", ""),
        },
        "layers": meta.get("qwen4exp.ple.layers", []),
        "image_token_id": meta.get("qwen4exp.ple.image_token_id"),
        "derived": dst_type != t.ggml_type,
    }


# --------------------------------------------------------------------------- extract


def extract(gguf: str, out: str, *, rows: Optional[str] = None, dtype: str = "native",
            chunk: int = DEFAULT_CHUNK, tensor: str = TENSOR, log=print) -> dict:
    meta, t, start, row_elems, n_total = locate(gguf, tensor)
    lo, hi = parse_window(rows, n_total)
    dst_type = t.ggml_type if dtype == "native" else fmt.TYPE_BY_NAME.get(dtype.lower())
    if dst_type is None:
        raise fmt.PleFormatError(f"unknown dtype {dtype!r}; one of native,{','.join(fmt.TYPE_BY_NAME)}")
    src_rb = fmt.row_bytes_for(t.ggml_type, row_elems)
    dst_rb = fmt.row_bytes_for(dst_type, row_elems)
    n = hi - lo
    params = build_params(meta, t, src_rb, lo, dst_type)
    placeholder = fmt.build_header(dtype=dst_type, n_rows=n, row_elems=row_elems,
                                 body_sha256=b"\0" * 32, params=params)
    hlen = len(placeholder)
    rows_per_chunk = max(1, chunk // max(src_rb, dst_rb))
    sha = hashlib.sha256()
    t0 = time.time()
    tmp = out + ".part"
    fd = os.open(gguf, os.O_RDONLY)
    try:
        with open(tmp, "wb") as w:
            w.write(placeholder)
            done = 0
            while done < n:
                k = min(rows_per_chunk, n - done)
                off = start + (lo + done) * src_rb
                buf = os.pread(fd, k * src_rb, off)
                if len(buf) != k * src_rb:
                    raise fmt.PleFormatError(f"short read at row {lo + done}")
                fmt.advise_dontneed(fd, off, len(buf))
                body = convert(t.ggml_type, dst_type, buf, row_elems)
                sha.update(body)
                w.write(body)
                done += k
                if log and (done // rows_per_chunk) % 64 == 0:
                    log(f"[ple-extract] {done}/{n} rows ({done / n:.1%}) {time.time() - t0:.0f}s")
            w.flush()
            os.fsync(w.fileno())
        digest = sha.digest()
        final = fmt.build_header(dtype=dst_type, n_rows=n, row_elems=row_elems,
                               body_sha256=digest, params=params)
        assert len(final) == hlen
        with open(tmp, "r+b") as w:
            w.write(final)
            w.flush()
            os.fsync(w.fileno())
    finally:
        os.close(fd)
    os.replace(tmp, out)
    res = {"out": out, "sha": digest.hex(), "n_rows": n, "row_bytes": dst_rb, "dtype": dst_type,
           "row_base": lo, "header_len": hlen, "bytes": hlen + n * dst_rb,
           "seconds": round(time.time() - t0, 1)}
    if log:
        log("[ple-extract] " + json.dumps(res))
    return res


# --------------------------------------------------------------------------- verify


def verify(gguf: str, ple: str, *, sample: int = 100_000, seed: int = 1234,
           chunk: int = DEFAULT_CHUNK, full: bool = True, tensor: str = TENSOR,
           log=print) -> dict:
    """Prove the .ple rows equal the GGUF tensor rows.

    1. header sanity (size == header_len + n_rows*row_bytes);
    2. ``full``: stream BOTH files chunk-by-chunk, derive the expected body from the
       GGUF with the same dtype rule and compare every byte, and recompute the body
       sha256 from the .ple file and compare with the header;
    3. ``sample`` random rows re-read independently through the row-offset formula
       (``header_len + row*row_bytes``) against the GGUF bytes at ``start + row*rb``.
    """
    m = fmt.read_header(ple)
    meta, t, start, row_elems, n_total = locate(gguf, tensor)
    lo = m["source"]["row_base"]
    n = m["n_rows"]
    if m["row_elems"] != row_elems or lo + n > n_total:
        raise fmt.PleFormatError("shape of .ple does not match the GGUF tensor")
    src_rb = fmt.row_bytes_for(t.ggml_type, row_elems)
    dst_type, dst_rb = m["dtype"], m["row_bytes"]
    hp_g = fmt.HashParams.from_gguf_meta(meta).to_json()
    if hp_g != m["hash"]:
        raise fmt.PleFormatError("hash params in header differ from GGUF metadata")
    rows_per_chunk = max(1, chunk // max(src_rb, dst_rb))
    gfd = os.open(gguf, os.O_RDONLY)
    pfd = os.open(ple, os.O_RDONLY)
    t0 = time.time()
    sha = hashlib.sha256()
    mismatches = 0
    first_bad = None
    try:
        if full:
            done = 0
            while done < n:
                k = min(rows_per_chunk, n - done)
                g_off = start + (lo + done) * src_rb
                gbuf = os.pread(gfd, k * src_rb, g_off)
                fmt.advise_dontneed(gfd, g_off, len(gbuf))
                p_off = m["header_len"] + done * dst_rb
                pbuf = os.pread(pfd, k * dst_rb, p_off)
                fmt.advise_dontneed(pfd, p_off, len(pbuf))
                want = convert(t.ggml_type, dst_type, gbuf, row_elems)
                sha.update(pbuf)
                if want != pbuf:
                    for r in range(k):
                        if want[r * dst_rb:(r + 1) * dst_rb] != pbuf[r * dst_rb:(r + 1) * dst_rb]:
                            mismatches += 1
                            first_bad = first_bad if first_bad is not None else done + r
                done += k
                if log and (done // rows_per_chunk) % 64 == 0:
                    log(f"[ple-verify] {done}/{n} rows ({done / n:.1%}) {time.time() - t0:.0f}s")
        sample_bad = 0
        rng = random.Random(seed)
        picks = [rng.randrange(n) for _ in range(min(sample, n))]
        if n:
            picks[:3] = [0, n // 2, n - 1][:len(picks)]
        for r in picks:
            gb = os.pread(gfd, src_rb, start + (lo + r) * src_rb)
            pb = os.pread(pfd, dst_rb, fmt.row_offset(m, r))
            if convert(t.ggml_type, dst_type, gb, row_elems) != pb:
                sample_bad += 1
    finally:
        os.close(gfd)
        os.close(pfd)
    body_ok = (sha.hexdigest() == m["body_sha256"]) if full else None
    res = {
        "ple": ple, "gguf": gguf, "n_rows": n, "row_bytes": dst_rb, "dtype": m["dtype_name"],
        "row_base": lo, "full_rows_compared": n if full else 0, "full_mismatched_rows": mismatches,
        "first_bad_row": first_bad, "sampled_rows": len(picks), "sampled_mismatches": sample_bad,
        "body_sha256_matches_header": body_ok, "body_sha256": m["body_sha256"],
        "gguf_region_equals_body": (mismatches == 0) if full and dst_type == t.ggml_type else None,
        "seconds": round(time.time() - t0, 1),
    }
    res["ok"] = (mismatches == 0 and sample_bad == 0 and body_ok in (True, None))
    if log:
        log("[ple-verify] " + json.dumps(res))
    return res


# --------------------------------------------------------------------------- hash vectors


def hash_vectors(params: fmt.HashParams, n: int = 400, seed: int = 20260805,
                 vocab: int = 248320) -> list:
    """Seeded histories + the Python rows, used as the cross-language fixture."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ln = rng.choice([1, 2, 3, 3, 4, 5, 8, 17, 64])
        hist = [rng.randrange(vocab) for _ in range(ln)]
        if i % 3 == 0 and ln > 2:  # exercise the eos cut at every position
            hist[rng.randrange(ln)] = params.eos
        if i % 7 == 0:
            hist[-1] = params.eos
        out.append({"history": hist, "rows": list(fmt.ple_hash_rows(hist, params))})
    return out


def sample_gguf_region_sha(gguf: str, chunk: int = DEFAULT_CHUNK, tensor: str = TENSOR,
                           log=print) -> dict:
    """sha256 of the raw GGUF tensor bytes (the number a native .ple body must equal)."""
    _, t, start, _, _ = locate(gguf, tensor)
    fd = os.open(gguf, os.O_RDONLY)
    sha = hashlib.sha256()
    t0 = time.time()
    try:
        for done, buf in fmt.iter_chunks(fd, start, t.nbytes, chunk):
            sha.update(buf)
            if log and (done // chunk) % 128 == 0:
                log(f"[ple-sha] {done / t.nbytes:.1%} {time.time() - t0:.0f}s")
    finally:
        os.close(fd)
    res = {"gguf": gguf, "tensor": t.name, "nbytes": t.nbytes, "sha256": sha.hexdigest(),
           "seconds": round(time.time() - t0, 1)}
    if log:
        log("[ple-sha] " + json.dumps(res))
    return res
