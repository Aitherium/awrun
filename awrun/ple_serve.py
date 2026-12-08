"""``awrun ple-serve``: the local twin of the ple-edge Worker. Zero cloud dependency.

    awrun ple-serve --ple zeal35b.ple                       # a .ple file (or a directory of them)
    awrun ple-serve --gguf model.gguf --sha <body-sha256>   # serve rows straight from the GGUF

Routes are identical to the edge server (see ple_format.py for the file layout):

    GET|HEAD /ple/<sha>/manifest          JSON manifest (dtype, n_rows, row_bytes, hash params)
    GET|HEAD /ple/<sha>/<row>             one row; Range is relative to the row (206)
    GET      /ple/<sha>/batch?rows=1,2,3  batch
    POST     /ple/<sha>/batch {"rows":[]} batch, rows in request order (application/x-ple-batch)
    GET|HEAD /ple/<sha>/file              the raw .ple bytes; REQUIRES a Range header
    OPTIONS  *                            CORS preflight

``<sha>`` is the sha256 of the row body (``manifest.body_sha256``). Batch wire format:
``"PLEB" u32 version=1 u32 count u32 row_bytes, count x u32 row id, count x row bytes``.

``--gguf`` needs no 14 GB copy: the header is synthesised exactly as ``ple-extract``
would write it and rows are ``pread`` straight out of the tensor, so ``/file`` returns the
same bytes a real extraction would. ``--sha`` is the body sha256 (``ple-extract`` prints it,
``ple-verify`` proves it); ``--compute-sha`` streams the tensor once to find it.

Binds 127.0.0.1 by default. Read-only; there is no write route.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

from . import ple_extract as ex
from . import ple_format as fmt

YEAR = "public, max-age=31536000, immutable"
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_BATCH = 4096
MAX_BODY = 1 << 20  # a 4096-row batch request is ~40 KB of JSON


class PleSource:
    """One servable table: a manifest plus a way to read FILE bytes and rows."""

    def __init__(self, manifest: dict, fd: int, row0_offset: int, virtual_header: bytes = b"",
                 virtual_size: Optional[int] = None):
        self.m = manifest
        self.fd = fd
        self._lock = threading.Lock()
        self.row0 = row0_offset          # absolute offset of row 0 in `fd`
        self.vheader = virtual_header    # non-empty => GGUF-backed: bytes [0, len) are synthetic
        self.row_bytes = manifest["row_bytes"]
        self.n_rows = manifest["n_rows"]
        self.size = virtual_size if virtual_size is not None else manifest["file_size"]
        self.sha = manifest["body_sha256"]

    def read_row(self, row: int) -> bytes:
        return self._pread(self.row_bytes, self.row0 + row * self.row_bytes)

    def read_rows(self, rows: Sequence[int]) -> List[bytes]:
        """Request-order rows; consecutive ids are coalesced into one pread."""
        uniq = sorted(set(rows))
        got: Dict[int, bytes] = {}
        i = 0
        while i < len(uniq):
            j = i
            while j + 1 < len(uniq) and uniq[j + 1] == uniq[j] + 1:
                j += 1
            lo, hi = uniq[i], uniq[j]
            buf = self._pread((hi - lo + 1) * self.row_bytes, self.row0 + lo * self.row_bytes)
            for r in range(lo, hi + 1):
                got[r] = buf[(r - lo) * self.row_bytes:(r - lo + 1) * self.row_bytes]
            i = j + 1
        return [got[r] for r in rows]

    def read_file(self, start: int, length: int) -> bytes:
        """Bytes [start, start+length) of the (possibly virtual) .ple file."""
        if not self.vheader:
            return self._pread(length, start)
        out = b""
        hl = len(self.vheader)
        if start < hl:
            out += self.vheader[start:start + length]
        body_start = max(start, hl)
        body_len = start + length - body_start
        if body_len > 0:
            out += self._pread(body_len, self.row0 + (body_start - hl))
        return out

    def _pread(self, n: int, off: int) -> bytes:
        buf = fmt.pread(self.fd, n, off, self._lock)
        if len(buf) != n:
            raise OSError(f"short read {len(buf)} of {n} at {off}")
        return buf


def source_from_ple(path: str) -> PleSource:
    m = fmt.read_header(path)
    return PleSource(m, fmt.open_rdonly(path), m["header_len"])


def source_from_gguf(path: str, sha: Optional[str] = None, compute_sha: bool = False,
                     tensor: str = ex.TENSOR) -> PleSource:
    meta, t, start, row_elems, n_rows = ex.locate(path, tensor)
    if sha is None:
        if not compute_sha:
            raise fmt.PleFormatError("--gguf needs --sha <body sha256> (or --compute-sha)")
        sha = ex.sample_gguf_region_sha(path, tensor=tensor, log=None)["sha256"]
    if not SHA_RE.match(sha):
        raise fmt.PleFormatError("--sha must be 64 lowercase hex chars")
    params = ex.build_params(meta, t, fmt.row_bytes_for(t.ggml_type, row_elems), 0, t.ggml_type)
    header = fmt.build_header(dtype=t.ggml_type, n_rows=n_rows, row_elems=row_elems,
                            body_sha256=bytes.fromhex(sha), params=params)
    m = fmt.parse_header(header)
    size = len(header) + n_rows * m["row_bytes"]
    m["file_size"] = size
    return PleSource(m, fmt.open_rdonly(path), start, header, size)


def load_sources(ple_paths: Sequence[str]) -> Dict[str, PleSource]:
    out: Dict[str, PleSource] = {}
    for p in ple_paths:
        files = ([os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith(".ple")]
                 if os.path.isdir(p) else [p])
        for f in files:
            s = source_from_ple(f)
            out[s.sha] = s
    return out


# --------------------------------------------------------------------------- http


def parse_range(h: Optional[str], size: int):
    """(start, end) | None (unsatisfiable) | False (malformed -> ignore)."""
    mm = re.match(r"^bytes=(\d*)-(\d*)$", (h or "").strip())
    if not mm or (mm.group(1) == "" and mm.group(2) == ""):
        return False
    if mm.group(1) == "":
        n = int(mm.group(2))
        if n == 0:
            return None
        start, end = max(0, size - n), size - 1
    else:
        start = int(mm.group(1))
        end = size - 1 if mm.group(2) == "" else min(int(mm.group(2)), size - 1)
    if start >= size or start > end:
        return None
    return start, end


def encode_batch(row_bytes: int, rows: Sequence[int], parts: Sequence[bytes]) -> bytes:
    return (b"PLEB" + struct.pack("<III", 1, len(rows), row_bytes)
            + struct.pack(f"<{len(rows)}I", *rows) + b"".join(parts))


def make_handler(sources: Dict[str, PleSource], max_batch: int):
    cors = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Range, Content-Type, If-None-Match",
        "Access-Control-Expose-Headers":
            "Content-Length, Content-Range, Accept-Ranges, ETag, X-PLE-Row-Bytes, X-PLE-Rows",
        "Access-Control-Max-Age": "86400",
        "Cross-Origin-Resource-Policy": "cross-origin",
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "awrun-ple"

        def log_message(self, fmt, *args):  # quiet unless asked
            if os.environ.get("AWRUN_PLE_LOG"):
                sys.stderr.write("ple-serve: " + fmt % args + "\n")

        # -- helpers
        def _send(self, status: int, body: bytes = b"", ctype: str = "application/octet-stream",
                  extra: Optional[dict] = None, head: bool = False, length: Optional[int] = None):
            self.send_response(status)
            h = dict(cors)
            h["Content-Type"] = ctype
            h["Content-Length"] = str(len(body) if length is None else length)
            h.update(extra or {})
            for k, v in h.items():
                self.send_header(k, v)
            self.end_headers()
            if not head and body:
                self.wfile.write(body)

        def _text(self, status: int, msg: str, extra: Optional[dict] = None, head: bool = False):
            self._send(status, (msg + "\n").encode(), "text/plain; charset=utf-8",
                       {"Cache-Control": "no-store", **(extra or {})}, head)

        # -- verbs
        def do_OPTIONS(self):
            self._send(204, b"", extra={"Content-Length": "0"})

        def do_HEAD(self):
            self._dispatch("HEAD")

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_PUT(self):
            self.close_connection = True  # an unread request body must not poison keep-alive
            self._text(405, "method not allowed", {"Allow": "GET, HEAD, OPTIONS"})

        do_DELETE = do_PATCH = do_PUT  # noqa: N815

        def _dispatch(self, method: str):
            try:
                self._route(method)
            except BrokenPipeError:
                pass
            except Exception as exc:  # never kill the connection thread silently
                try:
                    self._text(502, f"ple-serve: {exc}")
                except Exception:
                    pass

        def _route(self, method: str):
            head = method == "HEAD"
            u = urlsplit(self.path)
            if u.path in ("/", "/healthz"):
                body = json.dumps({"service": "awrun ple-serve",
                                   "tables": [{"sha": s.sha, "n_rows": s.n_rows,
                                               "row_bytes": s.row_bytes,
                                               "dtype": s.m["dtype_name"]}
                                              for s in sources.values()]}).encode()
                return self._send(200, body, "application/json", {"Cache-Control": "no-store"}, head)
            mm = re.match(r"^/ple/([^/]+)/([^/]+)$", u.path)
            if not mm:
                return self._text(404, "not found", head=head)
            sha, what = mm.groups()
            if not SHA_RE.match(sha):
                return self._text(400, "sha must be 64 lowercase hex chars", head=head)
            # Always drain the request body (keep-alive framing); only POST /batch uses it.
            body = self._read_body()
            raw = body if (what == "batch" and method == "POST") else b""
            src = sources.get(sha)
            if src is None:
                return self._text(404, "unknown table", {"Cache-Control": "public, max-age=60"}, head)
            if what == "batch":
                return self._batch(method, src, u, raw)
            if method == "POST":
                return self._text(405, "method not allowed", {"Allow": "GET, HEAD, OPTIONS"})
            if what == "manifest":
                body = json.dumps(src.m).encode()
                return self._send(200, body, "application/json", {"Cache-Control": YEAR}, head)
            if what == "file":
                return self._file(src, head)
            if not what.isdigit():
                return self._text(404, "not found", head=head)
            return self._row(src, int(what), head)

        def _read_body(self) -> bytes:
            """Content-Length OR chunked bodies (node http.request, curl -T - and friends)."""
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                out = b""
                while True:
                    size = int((self.rfile.readline(64).split(b";")[0].strip() or b"0"), 16)
                    if size == 0:
                        while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                            pass  # trailers
                        return out
                    out += self.rfile.read(size)
                    self.rfile.readline(8)
                    if len(out) > MAX_BODY:
                        raise ValueError("request body too large")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request body too large")
            return self.rfile.read(n) if n else b""

        def _row(self, src: PleSource, row: int, head: bool):
            if row >= src.n_rows:
                return self._text(416, f"row out of range 0..{src.n_rows - 1}", head=head)
            etag = f'"{src.sha[:16]}-{row}"'
            if self.headers.get("If-None-Match") == etag:
                return self._send(304, b"", extra={"ETag": etag, "Cache-Control": YEAR,
                                                   "Content-Length": "0"})
            data = src.read_row(row)
            base = {"Cache-Control": YEAR, "ETag": etag, "Accept-Ranges": "bytes",
                    "X-PLE-Row-Bytes": str(src.row_bytes)}
            rh = self.headers.get("Range")
            if rh:
                r = parse_range(rh, src.row_bytes)
                if r is None:
                    return self._text(416, "range not satisfiable",
                                      {"Content-Range": f"bytes */{src.row_bytes}"}, head)
                if r is not False:
                    s, e = r
                    return self._send(206, data[s:e + 1], extra={
                        **base, "Content-Range": f"bytes {s}-{e}/{src.row_bytes}"}, head=head)
            self._send(200, data, extra=base, head=head)

        def _batch(self, method: str, src: PleSource, u, raw: bytes):
            head = method == "HEAD"
            if method == "POST":
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    return self._text(400, 'body must be JSON {"rows":[...]}')
                rows = body.get("rows", body.get("ids")) if isinstance(body, dict) else None
            else:
                q = parse_qs(u.query, keep_blank_values=True).get("rows")
                rows = None
                if q is not None:
                    rows = [] if q[0] == "" else [int(s) if s.isdigit() else -1 for s in q[0].split(",")]
            if not isinstance(rows, list):
                return self._text(400, '"rows" must be an array of row ids', head=head)
            if len(rows) > max_batch:
                return self._text(413, f"batch of {len(rows)} exceeds {max_batch} rows; split the request",
                                  head=head)
            for r in rows:
                if isinstance(r, bool) or not isinstance(r, int) or r < 0 or r >= src.n_rows:
                    return self._text(416, f"row {r} out of range 0..{src.n_rows - 1}", head=head)
            out = encode_batch(src.row_bytes, rows, src.read_rows(rows) if rows else [])
            self._send(200, out, "application/x-ple-batch", {
                "Cache-Control": YEAR if method == "GET" else "no-store",
                "X-PLE-Row-Bytes": str(src.row_bytes), "X-PLE-Rows": str(len(rows))}, head)

        def _file(self, src: PleSource, head: bool):
            rh = self.headers.get("Range")
            if not rh:
                return self._text(400, "GET /file needs a Range header (use /<row> or /batch for rows)",
                                  head=head)
            r = parse_range(rh, src.size)
            if r is False:
                return self._text(400, "malformed Range", head=head)
            if r is None:
                return self._text(416, "range not satisfiable",
                                  {"Content-Range": f"bytes */{src.size}"}, head)
            s, e = r
            data = b"" if head else src.read_file(s, e - s + 1)
            self._send(206, data, extra={
                "Cache-Control": YEAR, "Accept-Ranges": "bytes", "ETag": f'"{src.sha[:16]}-file"',
                "Content-Range": f"bytes {s}-{e}/{src.size}"}, head=head, length=e - s + 1)

    return Handler


class PleServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def make_server(sources: Dict[str, PleSource], host: str = "127.0.0.1", port: int = 0,
                max_batch: int = DEFAULT_MAX_BATCH) -> PleServer:
    return PleServer((host, port), make_handler(sources, max_batch))


def serve_forever(sources: Dict[str, PleSource], listen: str, max_batch: int = DEFAULT_MAX_BATCH) -> int:
    host, _, port = listen.rpartition(":")
    srv = make_server(sources, host or "127.0.0.1", int(port), max_batch)
    print(f"[ple-serve] listening on http://{srv.server_address[0]}:{srv.server_address[1]}", flush=True)
    for s in sources.values():
        print(f"[ple-serve] /ple/{s.sha}/  {s.n_rows} rows x {s.row_bytes} B ({s.m['dtype_name']})",
              flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
