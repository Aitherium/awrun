"""PLE row tables: format, hash, extractor/verifier, and the local ple-serve twin.

Real-data fixtures (tests/fixtures/, extracted from the real Qwen4-35B-A3B GGUF):
  real-rows-0-256.ple                   rows 0..255 of per_layer_token_embd.weight (Q5_0, 88 B)
  real-rows-0-256.gguf-digests.json     sha256 of each of those rows, pread straight from the GGUF
  ple-hash-vectors.json                 400 seeded histories -> rows, produced by the ENGINE's
                                        own _ple_hash_rows (see test_hash_matches_engine_when_present)
Everything else builds a tiny synthetic GGUF in tmp_path, so the suite needs no model.
"""

import hashlib
import http.client
import json
import os
import random
import struct
import threading
from pathlib import Path

import pytest
from awrun import ple_extract as ex
from awrun import ple_format as fmt
from awrun import ple_serve as sv

FX = Path(__file__).parent / "fixtures"
REAL_PLE = FX / "real-rows-0-256.ple"
REAL_DIG = json.loads((FX / "real-rows-0-256.gguf-digests.json").read_text())
VEC = json.loads((FX / "ple-hash-vectors.json").read_text())


def _params(d):
    return fmt.HashParams(d["eos_token_id"], d["ngram_size"], d["heads_per_ngram"],
                        d["layer_multipliers"], d["head_offsets"], d["head_vocab_sizes"])


# ----------------------------------------------------------------------- synthetic GGUF


def _kv_str(k, v):
    kb, vb = k.encode(), v.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _kv_u32(k, v):
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)


def _kv_arr(k, vals, et):
    kb = k.encode()
    fmt = {4: "I", 10: "Q"}[et]
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + struct.pack("<IQ", et, len(vals))
            + struct.pack(f"<{len(vals)}{fmt}", *vals))


def _kv_str_arr(k, vals):
    kb = k.encode()
    body = b"".join(struct.pack("<Q", len(v)) + v for v in (x.encode() for x in vals))
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(vals)) + body


def make_gguf(path, n_rows=300, row_elems=128, ggml_type=6, seed=5, junk_tensor=True):
    """A GGUF v3 with the qwen4exp.ple.* keys, a skipped tokenizer array, and the PLE tensor."""
    rng = random.Random(seed)
    _, bs, tb = fmt.GGML_TYPES[ggml_type]
    rb = (row_elems // bs) * tb
    body = bytes(rng.randrange(256) for _ in range(n_rows * rb))
    if ggml_type == 6:  # make scales sane so dequant has no inf/nan
        b = bytearray(body)
        for i in range(0, len(b), 22):
            b[i:i + 2] = struct.pack("<e", rng.uniform(0.001, 0.2))
        body = bytes(b)
    per = 2
    vocabs = [101, 103, 107, 109]
    offs = [0, 101, 204, 311]
    kvs = [
        _kv_str("general.architecture", "qwen4exp"), _kv_str("general.name", "synthetic"),
        _kv_u32("general.alignment", 32),
        _kv_str_arr("tokenizer.ggml.tokens", ["a", "b", "c"]),
        _kv_u32("qwen4exp.ple.eos_token_id", 7), _kv_u32("qwen4exp.ple.ngram_size", 3),
        _kv_u32("qwen4exp.ple.heads_per_ngram", per),
        _kv_arr("qwen4exp.ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071], 10),
        _kv_arr("qwen4exp.ple.head_offsets", offs, 4),
        _kv_arr("qwen4exp.ple.head_vocab_sizes", vocabs, 4),
    ]
    tensors = []
    off = 0
    if junk_tensor:
        tensors.append(("blk.0.junk", (4,), 0, off, 16))
        off += 32  # keep 32-alignment
    tensors.append(("per_layer_token_embd.weight", (row_elems, n_rows), ggml_type, off, len(body)))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    for name, dims, tt, o, _ in tensors:
        nb = name.encode()
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) \
            + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tt, o)
    pad = (-len(head)) % 32
    data = (b"\0" * 32 if junk_tensor else b"") + body
    Path(path).write_bytes(head + b"\0" * pad + data)
    return body, rb


@pytest.fixture()
def gguf(tmp_path):
    p = tmp_path / "m.gguf"
    body, rb = make_gguf(p)
    return str(p), body, rb


# ----------------------------------------------------------------------- format


def test_header_roundtrip_is_deterministic_and_aligned():
    params = {"hash": {"a": 1}, "source": {"row_base": 0}}
    h1 = fmt.build_header(dtype=6, n_rows=10, row_elems=128, body_sha256=b"\x01" * 32, params=params)
    h2 = fmt.build_header(dtype=6, n_rows=10, row_elems=128, body_sha256=b"\x01" * 32, params=params)
    assert h1 == h2 and len(h1) % 64 == 0
    m = fmt.parse_header(h1)
    assert (m["dtype_name"], m["n_rows"], m["row_bytes"], m["header_len"]) == ("Q5_0", 10, 88, len(h1))
    assert m["body_sha256"] == "01" * 32 and m["hash"] == {"a": 1}


def test_header_rejects_bad_files():
    with pytest.raises(fmt.PleFormatError):
        fmt.parse_header(b"NOTAPLEFILE" + b"\0" * 200)
    good = fmt.build_header(dtype=6, n_rows=1, row_elems=128, body_sha256=b"\0" * 32, params={})
    with pytest.raises(fmt.PleFormatError):
        fmt.parse_header(good[:40])
    with pytest.raises(fmt.PleFormatError):
        fmt.row_bytes_for(6, 100)  # not a whole number of 32-blocks


def test_real_fixture_header_and_rows_match_gguf_digests():
    m = fmt.read_header(str(REAL_PLE))
    assert (m["dtype_name"], m["n_rows"], m["row_bytes"]) == ("Q5_0", 256, 88)
    assert m["hash"]["ngram_size"] == 3 and len(m["hash"]["head_offsets"]) == 16
    raw = REAL_PLE.read_bytes()
    assert hashlib.sha256(raw[m["header_len"]:]).hexdigest() == m["body_sha256"] == REAL_DIG["body_sha256"]
    for r in range(256):
        row = raw[fmt.row_offset(m, r):fmt.row_offset(m, r) + 88]
        assert hashlib.sha256(row).hexdigest() == REAL_DIG["row_sha256_from_gguf_pread"][r]


# ----------------------------------------------------------------------- hash


def test_hash_vectors_roundtrip():
    p = _params(VEC["params"])
    assert p.n_heads == 16 == VEC["n_heads"]
    for v in VEC["vectors"]:
        assert list(fmt.ple_hash_rows(v["history"], p)) == v["rows"]


def test_hash_rows_are_in_each_heads_range():
    p = _params(VEC["params"])
    for v in VEC["vectors"]:
        for i, r in enumerate(v["rows"]):
            assert p.offsets[i] <= r < p.offsets[i] + p.vocabs[i]


def test_hash_eos_cut_semantics():
    p = _params(VEC["params"])
    eos = p.eos
    # an eos anywhere before the last token cuts the context to eos-padding from there
    a = fmt.ple_hash_rows([5, eos, 9, 11], p)
    b = fmt.ple_hash_rows([77, eos, 9, 11], p)
    assert a == b                       # tokens before the eos are invisible
    assert fmt.ple_hash_rows([5, 9, 11], p) != a
    assert fmt.ple_hash_rows([42], p) == fmt.ple_hash_rows([eos, 42], p)  # start-of-text == eos
    with pytest.raises(fmt.PleFormatError):
        fmt.ple_hash_rows([], p)


def test_hash_matches_engine_when_present():
    """The vectors were produced by the engine; re-check against it if it is importable."""
    eng_path = os.environ.get("AWZEAL_QWEN4_ENGINE", "/opt/awzeal/awzeal_qwen4_engine.py")
    if not os.path.exists(eng_path):
        pytest.skip("engine not on this machine")
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("_awz_eng", eng_path)
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    p = _params(VEC["params"])
    stub = types.SimpleNamespace(ple_eos=p.eos, ple_ngram=p.ngram, ple_per_gram=p.per_gram,
                                 ple_mults=p.mults, ple_offsets=p.offsets, ple_vocabs=p.vocabs,
                                 ple_n_heads=p.n_heads)
    for v in VEC["vectors"]:
        assert list(eng.AwzealQwen4Engine._ple_hash_rows(stub, v["history"])) == v["rows"]


# ----------------------------------------------------------------------- extract / verify


def test_native_extract_is_byte_identical_to_gguf_rows(gguf, tmp_path):
    g, body, rb = gguf
    out = str(tmp_path / "a.ple")
    r = ex.extract(g, out, log=None)
    m = fmt.read_header(out)
    raw = Path(out).read_bytes()
    assert raw[m["header_len"]:] == body                  # the .ple body IS the GGUF tensor
    assert r["sha"] == hashlib.sha256(body).hexdigest() == m["body_sha256"]
    assert m["header_len"] % 64 == 0 and m["n_rows"] == 300 and rb == 88
    v = ex.verify(g, out, sample=50, log=None)
    assert v["ok"] and v["full_mismatched_rows"] == 0 and v["gguf_region_equals_body"]


def test_extract_is_deterministic(gguf, tmp_path):
    g, _, _ = gguf
    ex.extract(g, str(tmp_path / "1.ple"), log=None, chunk=1000)
    ex.extract(g, str(tmp_path / "2.ple"), log=None, chunk=1 << 20)   # different chunking
    assert (tmp_path / "1.ple").read_bytes() == (tmp_path / "2.ple").read_bytes()


def test_window_extract_and_verify(gguf, tmp_path):
    g, body, rb = gguf
    out = str(tmp_path / "w.ple")
    ex.extract(g, out, rows="100:140", log=None)
    m = fmt.read_header(out)
    assert m["n_rows"] == 40 and m["source"]["row_base"] == 100
    assert Path(out).read_bytes()[m["header_len"]:] == body[100 * rb:140 * rb]
    assert ex.verify(g, out, sample=10, log=None)["ok"]
    with pytest.raises(fmt.PleFormatError):
        ex.extract(g, out, rows="200:999", log=None)


def test_verify_detects_a_single_flipped_byte(gguf, tmp_path):
    g, _, _ = gguf
    out = tmp_path / "t.ple"
    ex.extract(g, str(out), log=None)
    m = fmt.read_header(str(out))
    b = bytearray(out.read_bytes())
    b[fmt.row_offset(m, 213) + 40] ^= 0x01
    out.write_bytes(bytes(b))
    v = ex.verify(g, str(out), sample=0, log=None)
    assert not v["ok"] and v["full_mismatched_rows"] == 1 and v["first_bad_row"] == 213
    assert v["body_sha256_matches_header"] is False


def test_verify_sampled_path_also_catches_corruption(gguf, tmp_path):
    g, _, _ = gguf
    out = tmp_path / "t.ple"
    ex.extract(g, str(out), log=None)
    m = fmt.read_header(str(out))
    b = bytearray(out.read_bytes())
    b[fmt.row_offset(m, 0)] ^= 0xFF
    out.write_bytes(bytes(b))
    v = ex.verify(g, str(out), sample=5, full=False, log=None)
    assert v["sampled_mismatches"] >= 1 and not v["ok"]    # row 0 is always sampled


def test_header_hash_params_must_match_gguf(gguf, tmp_path):
    g, _, _ = gguf
    out = tmp_path / "t.ple"
    ex.extract(g, str(out), log=None)
    raw = out.read_bytes().replace(b'"eos_token_id":7', b'"eos_token_id":8', 1)
    out.write_bytes(raw)
    with pytest.raises(fmt.PleFormatError):
        ex.verify(g, str(out), sample=1, log=None)


def _ref_q5_0(block):
    """Reference dequant of ONE Q5_0 block, straight from ggml's dequantize_row_q5_0."""
    d = struct.unpack("<e", block[:2])[0]
    qh = struct.unpack("<I", block[2:6])[0]
    qs = block[6:22]
    y = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> (j + 0)) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        y[j] = (((qs[j] & 0x0F) | xh0) - 16) * d
        y[j + 16] = (((qs[j] >> 4) | xh1) - 16) * d
    return y


def test_f16_variant_matches_reference_dequant(gguf, tmp_path):
    np = pytest.importorskip("numpy")
    g, body, rb = gguf
    out = str(tmp_path / "f.ple")
    ex.extract(g, out, dtype="f16", log=None)
    m = fmt.read_header(out)
    assert m["dtype_name"] == "F16" and m["row_bytes"] == 256 and m["derived"] is True
    raw = Path(out).read_bytes()[m["header_len"]:]
    for r in (0, 1, 150, 299):
        got = np.frombuffer(raw[r * 256:(r + 1) * 256], dtype="<f2").astype(np.float32)
        ref = []
        for b in range(4):
            ref += _ref_q5_0(body[r * 88 + b * 22:r * 88 + (b + 1) * 22])
        np.testing.assert_array_equal(got, np.array(ref, dtype=np.float32).astype(np.float16).astype(np.float32))
    assert ex.verify(g, out, sample=20, log=None)["ok"]


def test_q4_0_variant_is_smaller_and_close(gguf, tmp_path):
    np = pytest.importorskip("numpy")
    g, body, rb = gguf
    out = str(tmp_path / "q.ple")
    ex.extract(g, out, dtype="q4_0", log=None)
    m = fmt.read_header(out)
    assert m["dtype_name"] == "Q4_0" and m["row_bytes"] == 72
    raw = Path(out).read_bytes()[m["header_len"]:]
    src = ex.to_f32(6, body, 128)
    back = ex.to_f32(2, raw, 128)
    # Q4_0 of a Q5_0 source: per-block error bounded by one 4-bit step of that block
    step = np.abs(src.reshape(300, 4, 32)).max(axis=2) / 7.0
    err = np.abs(back - src).reshape(300, 4, 32).max(axis=2)
    assert (err <= step * 1.01 + 1e-6).all()
    assert ex.verify(g, out, sample=20, log=None)["ok"]


def test_unsupported_type_and_missing_tensor_are_errors(tmp_path):
    p = tmp_path / "x.gguf"
    make_gguf(p)
    with pytest.raises(fmt.PleFormatError):
        ex.extract(str(p), str(tmp_path / "o.ple"), tensor="nope", log=None)
    with pytest.raises(fmt.PleFormatError):
        ex.extract(str(p), str(tmp_path / "o.ple"), dtype="weird", log=None)


# ----------------------------------------------------------------------- server


class Srv:
    def __init__(self, sources, **kw):
        self.srv = sv.make_server(sources, "127.0.0.1", 0, **kw)
        self.port = self.srv.server_address[1]
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        hdr = {k.lower(): v for k, v in r.getheaders()}
        c.close()
        return r.status, hdr, data

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def real_server():
    s = Srv(sv.load_sources([str(REAL_PLE)]))
    yield s, REAL_DIG["body_sha256"]
    s.close()


def test_server_every_real_row_exact_and_immutable(real_server):
    s, sha = real_server
    raw = REAL_PLE.read_bytes()
    m = fmt.read_header(str(REAL_PLE))
    for r in range(256):
        st, h, data = s.req("GET", f"/ple/{sha}/{r}")
        assert st == 200
        assert data == raw[fmt.row_offset(m, r):fmt.row_offset(m, r) + 88]
        assert hashlib.sha256(data).hexdigest() == REAL_DIG["row_sha256_from_gguf_pread"][r]
    assert h["cache-control"] == "public, max-age=31536000, immutable"
    assert h["access-control-allow-origin"] == "*" and h["accept-ranges"] == "bytes"


def test_server_manifest(real_server):
    s, sha = real_server
    st, h, data = s.req("GET", f"/ple/{sha}/manifest")
    j = json.loads(data)
    assert st == 200 and j["n_rows"] == 256 and j["row_bytes"] == 88 and j["sha"] == sha
    assert j["hash"]["layer_multipliers"] == ["23703573157769", "20109073645365", "8052911324071"]
    assert h["cache-control"].endswith("immutable")


def test_server_row_range_and_conditionals(real_server):
    s, sha = real_server
    raw = REAL_PLE.read_bytes()
    m = fmt.read_header(str(REAL_PLE))
    row = raw[fmt.row_offset(m, 9):fmt.row_offset(m, 9) + 88]
    st, h, d = s.req("GET", f"/ple/{sha}/9", headers={"Range": "bytes=10-29"})
    assert (st, h["content-range"], d) == (206, "bytes 10-29/88", row[10:30])
    assert s.req("GET", f"/ple/{sha}/9", headers={"Range": "bytes=-8"})[2] == row[80:]
    assert s.req("GET", f"/ple/{sha}/9", headers={"Range": "bytes=80-"})[2] == row[80:]
    st, h, _ = s.req("GET", f"/ple/{sha}/9", headers={"Range": "bytes=88-99"})
    assert st == 416 and h["content-range"] == "bytes */88"
    etag = s.req("GET", f"/ple/{sha}/9")[1]["etag"]
    assert s.req("GET", f"/ple/{sha}/9", headers={"If-None-Match": etag})[0] == 304
    st, h, d = s.req("HEAD", f"/ple/{sha}/9")
    assert st == 200 and h["content-length"] == "88" and d == b""
    st, h, _ = s.req("OPTIONS", f"/ple/{sha}/9")
    assert st == 204 and "Range" in h["access-control-allow-headers"]


def test_server_errors(real_server):
    s, sha = real_server
    assert s.req("GET", f"/ple/{sha}/256")[0] == 416
    assert s.req("GET", f"/ple/{'0' * 64}/1")[0] == 404
    assert s.req("GET", "/ple/XYZ/1")[0] == 400
    assert s.req("GET", f"/ple/{sha}/abc")[0] == 404
    assert s.req("PUT", f"/ple/{sha}/1", body=b"x")[0] == 405
    assert s.req("GET", "/nope")[0] == 404
    assert s.req("GET", "/healthz")[0] == 200


def test_server_batch_post_and_get_exact(real_server):
    s, sha = real_server
    raw = REAL_PLE.read_bytes()
    m = fmt.read_header(str(REAL_PLE))
    rows = [200, 3, 4, 5, 3, 120, 6, 255, 0]
    st, h, b = s.req("POST", f"/ple/{sha}/batch", body=json.dumps({"rows": rows}))
    assert st == 200 and b[:4] == b"PLEB" and h["cache-control"] == "no-store"
    ver, cnt, rbytes = struct.unpack_from("<III", b, 4)
    assert (ver, cnt, rbytes) == (1, len(rows), 88)
    assert list(struct.unpack_from(f"<{cnt}I", b, 16)) == rows
    head = 16 + 4 * cnt
    for i, r in enumerate(rows):
        assert b[head + i * 88:head + (i + 1) * 88] == raw[fmt.row_offset(m, r):fmt.row_offset(m, r) + 88]
    st, h, g = s.req("GET", f"/ple/{sha}/batch?rows=7,1,7")
    assert st == 200 and h["cache-control"].endswith("immutable")
    assert g == sv.encode_batch(88, [7, 1, 7], [raw[fmt.row_offset(m, r):fmt.row_offset(m, r) + 88] for r in (7, 1, 7)])
    assert len(s.req("POST", f"/ple/{sha}/batch", body='{"rows":[]}')[2]) == 16
    assert s.req("POST", f"/ple/{sha}/batch", body='{"rows":[1,999]}')[0] == 416
    assert s.req("POST", f"/ple/{sha}/batch", body='{"rows":[true]}')[0] == 416
    assert s.req("POST", f"/ple/{sha}/batch", body="nope")[0] == 400
    assert s.req("POST", f"/ple/{sha}/batch", body="{}")[0] == 400


def test_server_batch_accepts_chunked_request_bodies(real_server):
    """Node's http.request / curl send POST bodies chunked (no Content-Length)."""
    s, sha = real_server
    import socket
    body = json.dumps({"rows": [3, 4]}).encode()
    msg = (f"POST /ple/{sha}/batch HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
           f"Connection: close\r\n\r\n").encode() + f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    with socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
        c.sendall(msg)
        data = b""
        while chunk := c.recv(65536):
            data += chunk
    assert data.startswith(b"HTTP/1.1 200")
    payload = data.split(b"\r\n\r\n", 1)[1]
    assert payload[:4] == b"PLEB" and len(payload) == 16 + 8 + 2 * 88


def test_server_batch_limit(tmp_path):
    s = Srv(sv.load_sources([str(REAL_PLE)]), max_batch=3)
    try:
        sha = REAL_DIG["body_sha256"]
        assert s.req("POST", f"/ple/{sha}/batch", body='{"rows":[1,2,3,4]}')[0] == 413
        assert s.req("POST", f"/ple/{sha}/batch", body='{"rows":[1,2,3]}')[0] == 200
    finally:
        s.close()


def test_server_file_range_needs_range(real_server):
    s, sha = real_server
    raw = REAL_PLE.read_bytes()
    m = fmt.read_header(str(REAL_PLE))
    a, b = m["header_len"] + 880, m["header_len"] + 1055
    st, h, d = s.req("GET", f"/ple/{sha}/file", headers={"Range": f"bytes={a}-{b}"})
    assert st == 206 and d == raw[a:b + 1] and h["content-range"] == f"bytes {a}-{b}/{len(raw)}"
    st, h, d = s.req("GET", f"/ple/{sha}/file", headers={"Range": "bytes=0-4095"})
    assert d == raw[:4096] and fmt.parse_header(d)["body_sha256"] == sha   # a client can bootstrap from /file alone
    assert s.req("GET", f"/ple/{sha}/file")[0] == 400
    assert s.req("GET", f"/ple/{sha}/file", headers={"Range": f"bytes={len(raw)}-"})[0] == 416


def test_gguf_backed_serving_equals_a_real_extraction(gguf, tmp_path):
    g, body, rb = gguf
    out = str(tmp_path / "e.ple")
    r = ex.extract(g, out, log=None)
    real = Path(out).read_bytes()
    src = sv.source_from_gguf(g, sha=r["sha"])
    s = Srv({src.sha: src})
    try:
        sha = r["sha"]
        # the virtual file is byte-identical to what ple-extract writes, header included
        got = b""
        for lo in range(0, len(real), 7777):
            st, _, d = s.req("GET", f"/ple/{sha}/file", headers={"Range": f"bytes={lo}-{min(lo + 7776, len(real) - 1)}"})
            assert st == 206
            got += d
        assert got == real
        for row in (0, 1, 299):
            assert s.req("GET", f"/ple/{sha}/{row}")[2] == body[row * rb:(row + 1) * rb]
        assert json.loads(s.req("GET", f"/ple/{sha}/manifest")[2])["n_rows"] == 300
    finally:
        s.close()


def test_gguf_source_requires_sha(gguf):
    g, body, _ = gguf
    with pytest.raises(fmt.PleFormatError):
        sv.source_from_gguf(g)
    assert sv.source_from_gguf(g, compute_sha=True).sha == hashlib.sha256(body).hexdigest()


def test_concurrent_clients_get_correct_rows(real_server):
    s, sha = real_server
    raw = REAL_PLE.read_bytes()
    m = fmt.read_header(str(REAL_PLE))
    errs = []

    def work(seed):
        rng = random.Random(seed)
        for _ in range(60):
            r = rng.randrange(256)
            _, _, d = s.req("GET", f"/ple/{sha}/{r}")
            if d != raw[fmt.row_offset(m, r):fmt.row_offset(m, r) + 88]:
                errs.append(r)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs


def test_cli_wiring(gguf, tmp_path, capsys):
    from awrun import cli
    g, body, _ = gguf
    out = str(tmp_path / "c.ple")
    assert cli.main(["ple-extract", g, out]) == 0
    assert cli.main(["ple-verify", g, out, "--sample", "10"]) == 0
    assert cli.main(["ple-serve", "--gguf", g]) == 2           # no --sha
    assert cli.main(["ple-serve"]) == 2                        # nothing to serve
    capsys.readouterr()


def test_pread_fallback_without_os_pread(gguf, tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pread", raising=False)
    g, body, rb = gguf
    out = str(tmp_path / "win.ple")
    res = ex.extract(g, out, log=None)
    assert res["sha"] == hashlib.sha256(body).hexdigest()
    ver = ex.verify(g, out, sample=16, log=None)
    assert ver["ok"] is True
    src = sv.source_from_ple(out)
    try:
        assert src.read_row(0) == body[:rb]
        assert src.read_row(5) == body[5 * rb:6 * rb]
    finally:
        os.close(src.fd)
