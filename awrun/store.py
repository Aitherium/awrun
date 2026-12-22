"""Durable, cross-process priority queue for agentic runs and ad-hoc CI builds.

Modeled directly on `awdk/adk/decisions/store.py` — that store already solved
the concurrency problem a run queue has (concurrent Claude Code sessions
racing to act on the same durable record) and is proven, load-bearing code in
this exact repo. Two design notes carried over unchanged, because they are
consequences of real constraints, not preference:

* **One file per item.** A single shared JSON document would make every
  submit/claim a read-modify-write against a file another process is also
  rewriting, and the loser's write vanishes silently.
* **Atomic replace, never in-place write.** A reader (the dispatcher, `awrun
  queue`) polls this directory. A partially-written file would read as
  corrupt JSON and the item would flicker out of the list and back.
  `os.replace` is atomic on both POSIX and Windows.

One thing is deliberately DIFFERENT from decisions/store.py, and it is the
reason this is not just a copy: **claiming an item is a directory move, not a
lock-guarded field write.** `decisions/store.py` protects `answer()` with a
`threading.RLock()` — real protection for one process, but two independent
processes (a CLI submit and a dispatcher loop, or two dispatcher instances)
racing to answer the same card can both pass the "is it still open" read
before either writes; the window is small, not zero. For a decision card,
answered by a human at human latency, that has never mattered. For a build
queue, where "exactly one worker claims this item" is the entire point,
it does. So status here is encoded by WHICH DIRECTORY the file lives in
(`queued/`, `claimed/`, `running/`, `done/`, `failed/`, `cancelled/`), and a
claim is `os.rename(queued/<id>.json, claimed/<id>.json)`. `os.rename` is
atomic and, when the source has already been moved by a competing claimant,
raises `FileNotFoundError` — the OS itself is the mutex, no lock file needed,
and it is correct across processes and across machines sharing the directory
over a network mount, which a Python-level lock is not.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

STATUS_QUEUED = "queued"
STATUS_CLAIMED = "claimed"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
#: Parked on purpose: not claimable, not closed. A suspended run keeps its id,
#: priority, age and `checkpoint`, and `resume()` puts it back in queued/.
STATUS_SUSPENDED = "suspended"

#: Every status has a directory. Order matters for _all_statuses() only in
#: that it is deterministic, not that it means anything else.
ALL_STATUSES = (STATUS_QUEUED, STATUS_CLAIMED, STATUS_RUNNING, STATUS_SUSPENDED,
                STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED)
CLOSED_STATUSES = frozenset({STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED})
OPEN_STATUSES = frozenset({STATUS_QUEUED, STATUS_CLAIMED, STATUS_RUNNING,
                           STATUS_SUSPENDED})

#: "comet-deploy" added for Phase 7 (the one cloud-facing kind: a thin
#: passthrough to AitherComet's own /deploy, which already tenant-scopes and
#: cost-gates -- see dispatcher.py's _run_comet_deploy).
#: `render` (2026-09-03): a media render claimed by a host-registered RunFn
#: (`awrun_render_worker.py`) -- the WebMCP Design Studio's render-video lane.
#: The queue knows nothing about rendering; it only carries the kind so several
#: renderer workers can claim from one queue.
#: `artpack` (2026-09-05): one Dark Matters character spec to bake into a
#: character_pack/ on an art node (`lib/compute/lambda_art_node.py` drains it).
#: Host-registered like `render`: the queue carries the item; the node driver
#: claims it. With no driver running, an `artpack` item waits in `queued/`.
#: `solve` (2026-09-06): one ProblemSpec (awpredict.contracts) to play through a
#: ProblemSession -- the general solver's unit of work. Host-registered like
#: `render`: `awgym.gym.awrun_solve.run_solve` is the RunFn; the queue only carries
#: the kind so the kernel/awsh can submit and any aitherd with awgym can claim.
#: `tunnel` (2026-09-19): open or retire a PUBLIC hostname -- the thing the
#: AitherTunnel plane does and no queue could ask for. Not a GPU kind. Authz-gated
#: at submit like comet-deploy (a public surface is money and perimeter), and the
#: executor lives outside awrun exactly like render/artpack/solve.
#: `flow` (2026-09-21): a journaled workflow (`module:function`, or a script path
#: plus a function name). The run id IS the journal id, so a suspended flow
#: resumes by replaying the calls it already made instead of making them again.
#: `lab-run` (2026-10-04): start a registered experiment through the lab service's own
#: run route. Spend-gated at submit like comet-deploy; the run itself still waits on
#: its own spend approval before anything is rented.
#: `node-op` (2026-10-08): provision / recover / check models on an owner mesh node
#: (ssh + the host's memory budget). Host-registered like `tunnel`: awrun stays free of
#: ssh and nodes.yaml; `services.mesh.awrun_node_op` is the RunFn. Authz-gated at
#: submit -- a model load that does not fit took a Windows host down that day.
#: `blender-frame` (2026-10-28): one contiguous frame range of a Blender proof
#: (construction film) for ONE named render host. Host-registered like `render`, and a
#: separate kind on purpose: the Remotion `render` worker claims every `render` item, so
#: a Blender range filed under `render` would be claimed by a worker that cannot run it.
#: The owner is `AitherOS/dev/tools/awrun_blender_worker.py` (claims kinds=[blender-frame] only).
#: `screen` (2026-11-19): one awscreen crop-inspection batch (a manifest of crop files
#: under the LOCAL awrun root). NOT a GPU kind: the vision model behind it is arbitrated
#: by its scheduler, and the item caps its own concurrency. Owner: `awscreen.awrun_kind`.
#: `eval` (2026-11-23): one agent-eval sweep -- `agent_ruler.py --arm A --suites S` for ONE
#: arm and ONE suite. Host-registered like `node-op`: the ruler and its harnesses live in
#: the monorepo, never in awrun. NOT in GPU_KINDS: a frontier/harness arm needs no card,
#: so the submit attaches a `gpu` request ONLY for an arm of kind "local", and the
#: dispatcher's lease door serializes those. Owner: `AitherOS/dev/tools/awrun_eval_worker.py`.
KINDS = ("agent", "ci", "comet-deploy", "render", "artpack", "solve", "tunnel", "flow",
         "lab-run", "node-op", "blender-frame", "screen", "eval", "aitherzero", "skill")

#: Kinds that touch a GPU. For these a `gpu` request is REQUIRED at submit --
#: an item that does not say what it needs cannot be admitted by a GPU lease
#: door, and "run it and see" is how a render walks onto a card with no free
#: memory and dies eleven minutes in. Other kinds MAY carry one.
GPU_KINDS = frozenset({"render", "artpack", "solve", "blender-frame"})

#: The priority classes a lease door arbitrates between, most urgent first.
GPU_CLASSES = ("arc", "interactive_media", "chat", "training", "detection")

_GPU_REQUIRED_KEYS = ("class", "vram_mb")
_GPU_ALLOWED_KEYS = frozenset({"class", "vram_mb", "host_pref", "ttl_s", "backend"})
_GPU_DEFAULT_TTL_S = 600


def validate_gpu(kind: str, gpu: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Normalise a `gpu` request, or raise RunError saying exactly what is wrong.

    Shape: ``{"class": <GPU_CLASSES>, "vram_mb": int > 0, "host_pref": str = "auto",
    "ttl_s": int > 0 = 600}`` plus an optional ``"backend"`` name. Optional in
    storage (an old item on disk with no `gpu` still loads); required at submit
    for GPU_KINDS.
    """
    if gpu is None:
        if kind in GPU_KINDS:
            raise RunError(
                f"kind={kind!r} runs on a GPU and needs a gpu request: "
                f"gpu={{'class': one of {GPU_CLASSES}, 'vram_mb': <int>}} "
                f"(optional: host_pref, ttl_s, backend)")
        return None
    if not isinstance(gpu, dict):
        raise RunError(f"gpu must be a mapping, got {type(gpu).__name__}")
    unknown = sorted(set(gpu) - _GPU_ALLOWED_KEYS)
    if unknown:
        raise RunError(f"gpu has unknown keys {unknown}; allowed: {sorted(_GPU_ALLOWED_KEYS)}")
    missing = [k for k in _GPU_REQUIRED_KEYS if k not in gpu]
    if missing:
        raise RunError(f"gpu is missing required keys {missing}")
    cls = gpu["class"]
    if cls not in GPU_CLASSES:
        raise RunError(f"gpu.class must be one of {GPU_CLASSES}, got {cls!r}")
    out: dict[str, Any] = {"class": cls}
    for key, default in (("vram_mb", None), ("ttl_s", _GPU_DEFAULT_TTL_S)):
        value = gpu.get(key, default)
        # bool is an int subclass; `vram_mb: true` is a typo, not one megabyte.
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RunError(f"gpu.{key} must be a positive integer, got {value!r}")
        out[key] = value
    for key, default in (("host_pref", "auto"), ("backend", "")):
        value = gpu.get(key, default)
        if not isinstance(value, str):
            raise RunError(f"gpu.{key} must be a string, got {value!r}")
        out[key] = value or default
    return out


# -- what a run is FOR, and what it may use ---------------------------------

#: Why this run exists. Free-form ids owned by whoever plans the work; the queue
#: only carries them so every run can be traced to what asked for it.
#: ``tenant_id``/``workspace_id`` joined this list with P2: queued work must be
#: sortable by workspace and answerable to the same scope model as the rest of
#: the platform (platform>tenant>workspace>project>group>user/agent). Both are
#: ordinary short-id values, so the existing validator already covers them.
LINEAGE_KEYS = ("intent", "goal", "expedition", "flow", "plan", "notebook",
                "parent_run", "tenant_id", "workspace_id")
_LINEAGE_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@#-]{0,199}$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")
_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_HOST_RE = re.compile(r"^(\*\.)?" + _LABEL + r"(\." + _LABEL + r")*(:\d{1,5})?$")
_LIMIT_KEYS = frozenset({"timeout_s", "cpus", "memory_mb"})
_EGRESS_KEYS = frozenset({"hosts", "proxy", "network"})


def validate_name(name: Optional[str]) -> str:
    """A run's declared name: what `apply` matches on, so applying the same
    manifest twice converges instead of queueing a duplicate."""
    if not name:
        return ""
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise RunError(f"name must match {_NAME_RE.pattern}, got {name!r}")
    return name


def validate_lineage(lineage: Optional[dict[str, Any]]) -> Optional[dict[str, str]]:
    if lineage is None:
        return None
    if not isinstance(lineage, dict):
        raise RunError(f"lineage must be a mapping, got {type(lineage).__name__}")
    unknown = sorted(set(lineage) - set(LINEAGE_KEYS))
    if unknown:
        raise RunError(f"lineage has unknown keys {unknown}; allowed: {list(LINEAGE_KEYS)}")
    out: dict[str, str] = {}
    for key, value in lineage.items():
        if not isinstance(value, str) or not _LINEAGE_VALUE_RE.match(value):
            raise RunError(f"lineage.{key} must be a short id string, got {value!r}")
        out[key] = value
    return out or None


def validate_limits(limits: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """``{"timeout_s": int, "cpus": number, "memory_mb": int}`` -- all optional,
    all positive. A limit the runner cannot enforce makes the run FAIL at
    dispatch; it is never quietly ignored."""
    if limits is None:
        return None
    if not isinstance(limits, dict):
        raise RunError(f"limits must be a mapping, got {type(limits).__name__}")
    unknown = sorted(set(limits) - _LIMIT_KEYS)
    if unknown:
        raise RunError(f"limits has unknown keys {unknown}; allowed: {sorted(_LIMIT_KEYS)}")
    out: dict[str, Any] = {}
    for key, value in limits.items():
        integral = key != "cpus"
        okay = isinstance(value, int) if integral else isinstance(value, (int, float))
        if isinstance(value, bool) or not okay or value <= 0:
            want = "a positive integer" if integral else "a positive number"
            raise RunError(f"limits.{key} must be {want}, got {value!r}")
        out[key] = value
    return out or None


def validate_egress(egress: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """``{"hosts": [...], "proxy": url, "network": name}``. `hosts` is the whole
    allowlist: ``[]`` means NO outbound traffic at all. Absent = unrestricted."""
    if egress is None:
        return None
    if not isinstance(egress, dict):
        raise RunError(f"egress must be a mapping, got {type(egress).__name__}")
    unknown = sorted(set(egress) - _EGRESS_KEYS)
    if unknown:
        raise RunError(f"egress has unknown keys {unknown}; allowed: {sorted(_EGRESS_KEYS)}")
    hosts = egress.get("hosts")
    if not isinstance(hosts, list):
        raise RunError("egress.hosts is required and must be a list ([] = no egress)")
    clean: list[str] = []
    for host in hosts:
        if not isinstance(host, str) or not _HOST_RE.match(host.strip().lower()):
            raise RunError(f"egress.hosts entry is not a host[:port]: {host!r}")
        clean.append(host.strip().lower())
    out: dict[str, Any] = {"hosts": sorted(set(clean))}
    for key in ("proxy", "network"):
        value = egress.get(key, "")
        if not isinstance(value, str):
            raise RunError(f"egress.{key} must be a string, got {value!r}")
        if value:
            out[key] = value
    return out


# -- a clock that never hands two submits the same instant ----------------------

_clock_lock = threading.Lock()
_last_created = 0.0


def next_created_at() -> float:
    """`time.time()`, made strictly increasing within this process.

    Windows quantises the wall clock to ~15.6 ms (measured 2026-09-21: 2000
    consecutive `time.time()` samples, all identical), so two submits in one tick
    got the same `created_at` and the promised FIFO among equal priorities fell to
    directory order -- random ids. Across processes the same tick is genuinely
    unordered; `RunStore.list` then breaks the tie on id, deterministically."""
    global _last_created
    with _clock_lock:
        now = time.time()
        if now <= _last_created:
            now = _last_created + 1e-6
        _last_created = now
        return now


#: Ids are typed by humans ("awrun bump r-7f3a --priority 5"), so short and an
#: unambiguous alphabet — no 0/o/1/l. Same convention as decisions/store.py.
_ID_ALPHABET = "23456789abcdefghjkmnpqrstuvwxyz"
_ID_RE = re.compile(r"^r-[" + _ID_ALPHABET + r"]{4,12}$")


class RunError(RuntimeError):
    """A run-queue operation that could not be completed as asked."""


def runs_dir() -> Path:
    """The queue root, honouring AITHER_AWRUN_DIR for tests and tenants."""
    env = os.getenv("AITHER_AWRUN_DIR", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".aither" / "awrun"


def _new_id() -> str:
    return "r-" + "".join(secrets.choice(_ID_ALPHABET) for _ in range(8))


@dataclass
class RunItem:
    id: str
    kind: str                       # "agent" | "ci"
    spec: dict[str, Any] = field(default_factory=dict)
    priority: int = 0               # higher = more urgent
    status: str = STATUS_QUEUED
    paths: list[str] = field(default_factory=list)
    claimed_by: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    #: What this run needs from a GPU (see validate_gpu). None = not a GPU run.
    gpu: Optional[dict[str, Any]] = None
    #: Epoch seconds before which claim_next() will not hand this item out.
    #: Set by requeue(); 0 = claimable now.
    not_before: float = 0.0
    #: How many times this item went back to queued/ (backoff input).
    requeues: int = 0
    #: Why it last went back -- the lease door's own words (reason, lanes,
    #: card id), so `awrun queue` can say what it is waiting for.
    wait: Optional[dict[str, Any]] = None
    #: Declared name (see validate_name). "" = anonymous.
    name: str = ""
    #: Why this run exists (see LINEAGE_KEYS).
    lineage: Optional[dict[str, str]] = None
    #: What it may use (see validate_limits / validate_egress).
    limits: Optional[dict[str, Any]] = None
    egress: Optional[dict[str, Any]] = None
    #: What the runner needs to continue after a suspend. The queue never reads it.
    checkpoint: Optional[dict[str, Any]] = None
    #: How many times this run was resumed.
    resumes: int = 0
    created_at: float = field(default_factory=next_created_at)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunItem":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


#: How long a rename waits out a Windows sharing violation: 12 tries, the
#: pause doubling from 5 ms to a 100 ms cap, a little under a second in all.
_SHARING_TRIES = 12

#: A move holds its item's lock for milliseconds. One this old belongs to a
#: process that died mid-move and is taken over.
_LOCK_STALE_S = 30.0

#: How long a move waits for another move of the same item to finish.
_LOCK_WAIT_S = 2.0


def _when_unshared(fn: Callable[..., Any], src: Any, dst: Any) -> Any:
    """Call `fn(src, dst)` (os.rename / os.replace), waiting out a sharing violation.

    Windows refuses to rename or replace a file for the milliseconds another
    process has it open -- a second worker reading the queue, `awrun queue`, a
    virus scanner -- and raises PermissionError. POSIX never refuses for that
    reason. One worker alone almost never met it; several on one queue do
    (measured 2026-11-10: 19 of 120 claims with six claimers). The call is
    retried briefly and then the error is raised as before: a real permission
    problem is not hidden, only delayed by under a second. FileNotFoundError
    and FileExistsError pass straight through; they are the race's answer."""
    pause = 0.005
    for attempt in range(_SHARING_TRIES):
        try:
            return fn(src, dst)
        except PermissionError:
            if attempt == _SHARING_TRIES - 1:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.1)
    return None  # pragma: no cover - the loop returns or raises


class RunStore:
    """Disk-backed run queue. Safe across processes; cheap enough to poll."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else runs_dir()
        for status in ALL_STATUSES:
            (self.path / status).mkdir(parents=True, exist_ok=True)

    # ── paths ────────────────────────────────────────────────────────────

    def _validate_id(self, item_id: str) -> None:
        if not _ID_RE.match(item_id or ""):
            # Ids reach this from a CLI argv and, later, an HTTP body — the
            # same "../../etc/passwd" concern decisions/store.py's _file()
            # exists for.
            raise RunError(f"not a valid run id: {item_id!r}")

    def _file_in(self, status: str, item_id: str) -> Path:
        self._validate_id(item_id)
        return self.path / status / f"{item_id}.json"

    def _locate(self, item_id: str) -> Optional[tuple[str, Path]]:
        """Find which status directory currently holds this id. A run moves
        directories over its life, so callers must not assume a status."""
        self._validate_id(item_id)
        for status in ALL_STATUSES:
            p = self.path / status / f"{item_id}.json"
            if p.exists():
                return status, p
        return None

    # ── writes ───────────────────────────────────────────────────────────

    def _write(self, status: str, item: RunItem) -> None:
        target = self._file_in(status, item.id)
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(item.to_dict(), indent=2), encoding="utf-8")
        _when_unshared(os.replace, tmp, target)

    def submit(self, kind: str, spec: dict[str, Any], *,
               priority: int = 0, paths: Optional[list[str]] = None,
               gpu: Optional[dict[str, Any]] = None, name: str = "",
               lineage: Optional[dict[str, Any]] = None,
               limits: Optional[dict[str, Any]] = None,
               egress: Optional[dict[str, Any]] = None) -> RunItem:
        if kind not in KINDS:
            raise RunError(f"kind must be one of {KINDS}, got {kind!r}")
        name = validate_name(name)
        lineage = validate_lineage(lineage)
        limits = validate_limits(limits)
        egress = validate_egress(egress)
        if name and self.find_by_name(name) is not None:
            raise RunError(f"an open run is already named {name!r}; "
                           f"use apply to converge it, or cancel it first")
        # `gpu=` wins; a submitter that can only send a spec (an HTTP body, a
        # CLI --spec-json) may carry it as spec["gpu"] instead. Validated
        # BEFORE an id is minted, so a refused submit leaves nothing on disk.
        if gpu is None and isinstance(spec, dict):
            gpu = spec.get("gpu")
        gpu = validate_gpu(kind, gpu)
        for _ in range(50):
            candidate = _new_id()
            if self._locate(candidate) is None:
                break
        else:
            raise RunError("could not mint an unused run id")
        item = RunItem(id=candidate, kind=kind, spec=dict(spec), priority=priority,
                        status=STATUS_QUEUED, paths=list(paths or []), gpu=gpu,
                        name=name, lineage=lineage, limits=limits, egress=egress)
        self._write(STATUS_QUEUED, item)
        _emit_transition(item, "submit")
        return item

    def bump(self, item_id: str, priority: int) -> RunItem:
        """Change priority in place — no directory move, so no claim race is
        possible here. Only legal on an OPEN item; bumping something already
        done/failed/cancelled is a no-op error, not a silent rewrite of
        history."""
        located = self._locate(item_id)
        if located is None:
            raise RunError(f"no such run: {item_id}")
        status, _ = located
        if status not in OPEN_STATUSES:
            raise RunError(f"run {item_id} is already {status}, cannot bump priority")
        item = self._read(status, item_id)
        if item is None:
            raise RunError(f"no such run: {item_id}")
        item.priority = priority
        item.updated_at = time.time()
        self._write(status, item)
        return item

    @contextmanager
    def _item_lock(self, item_id: str) -> Iterator[bool]:
        """Hold the one lock for moving this item; yields False if it could not
        be had. The lock is a file created with O_EXCL, which is exclusive on
        every platform. A lock left by a process that died is taken over once
        it is `_LOCK_STALE_S` old."""
        self._validate_id(item_id)
        locks = self.path / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        lock = locks / f"{item_id}.lock"
        deadline = time.monotonic() + _LOCK_WAIT_S
        held = False
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                held = True
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > _LOCK_STALE_S:
                        lock.unlink(missing_ok=True)
                        continue
                except OSError as exc:  # released while we looked: try again
                    logging.getLogger("awrun.store").debug("lock vanished: %s", exc)
            except PermissionError as exc:  # Windows: the name is still being deleted
                logging.getLogger("awrun.store").debug("lock busy: %s", exc)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.005)
        try:
            yield held
        finally:
            if held:
                try:
                    lock.unlink()
                except OSError as exc:
                    logging.getLogger("awrun.store").debug("lock unlink: %s", exc)

    def _move(self, item_id: str, from_status: str, to_status: str, *,
               mutate=None) -> Optional[RunItem]:
        """The core cross-process-safe primitive: move an item between status
        directories. Returns None (never raises) when the item is no longer in
        `from_status` -- that is a lost race, not an error, and callers
        (claim_next in particular) rely on being able to try the next candidate.

        Two things make it safe, and both were learned the hard way
        (2026-11-10, a second dispatcher beside the solve worker on Windows):

        1. Nothing is written at the OLD path. This used to os.replace() the
           new content onto `src` and then rename it. os.replace creates its
           target, so a racer that had read the item just before the winner
           renamed it put the file BACK in the old directory; its own rename
           then died on the winner's file (Windows, FileExistsError, uncaught)
           or replaced it (POSIX, two workers holding one claim). The
           resurrected copy was claimed and run a second time, and that worker
           died moving it to done/. Both workers down, one run executed twice.

        2. The rename is not trusted to pick the winner. On Windows a rename
           acts on an open handle, so two processes that both opened `src`
           before either renamed it BOTH get success (4 of 120 items with six
           claimers). The winner is picked by `_item_lock`; the rename then
           happens under it, once.
        """
        src = self._file_in(from_status, item_id)
        dst = self._file_in(to_status, item_id)
        seen = self._read(from_status, item_id)
        if seen is None:
            return None
        with self._item_lock(item_id) as held:
            if not held:
                return None
            try:
                _when_unshared(os.rename, src, dst)
            except (FileNotFoundError, FileExistsError):
                # Gone, or (Windows) already present at the destination: either
                # way another process moved it first.
                return None
            # Ours now. Read it again: an in-place edit (a priority bump) that
            # landed after the first look is kept, not written over.
            item = self._read_file(dst) or seen
            if mutate is not None:
                mutate(item)
            item.status = to_status
            item.updated_at = time.time()
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(item.to_dict(), indent=2), encoding="utf-8")
            _when_unshared(os.replace, tmp, dst)
            return item

    def claim(self, item_id: str, *, worker_id: str) -> Optional[RunItem]:
        """Attempt to claim a specific queued item. Returns None (not an
        exception) if someone else claimed it first — that is the expected,
        routine outcome of a race, not a failure."""
        def _set_claimant(item: RunItem) -> None:
            item.claimed_by = worker_id
        return self._move(item_id, STATUS_QUEUED, STATUS_CLAIMED, mutate=_set_claimant)

    def claim_next(self, *, worker_id: str, kind: Optional[str] = None,
                   skip: Optional[Callable[[RunItem], bool]] = None,
                   now: Optional[float] = None) -> Optional[RunItem]:
        """Claim the single highest-priority queued item, retrying the next
        candidate if a race loses the top one, or if `skip` says this
        particular item is not claimable right now (Phase 4: an item whose
        `paths` collide with a peer's live awgit lease). `skip` returning
        True does NOT remove the item from the queue -- it is tried again on
        the next dispatch cycle, once the lease has cleared. Returns None
        only when nothing claimable remains after both checks.

        An item whose `not_before` is still in the future (requeue() put it
        back with a backoff) is passed over the same way: it stays queued and
        a lower-priority item may run ahead of it meanwhile -- a run waiting
        on a busy GPU must not idle the whole queue. `now` is injectable for
        tests only."""
        at = time.time() if now is None else now
        for item in self.list(statuses=[STATUS_QUEUED], kind=kind):
            if item.not_before and item.not_before > at:
                continue
            if skip is not None and skip(item):
                continue
            claimed = self.claim(item.id, worker_id=worker_id)
            if claimed is not None:
                return claimed
        return None

    def start(self, item_id: str) -> Optional[RunItem]:
        item = self._move(item_id, STATUS_CLAIMED, STATUS_RUNNING)
        if item is not None:
            _emit_transition(item, "running")
        return item

    def finish(self, item_id: str, *, status: str, result: Optional[dict[str, Any]] = None
               ) -> Optional[RunItem]:
        if status not in (STATUS_DONE, STATUS_FAILED):
            raise RunError(f"finish() status must be done or failed, got {status!r}")

        def _set_result(item: RunItem) -> None:
            item.result = result

        done = self._move(item_id, STATUS_RUNNING, status, mutate=_set_result)
        self._suspend_marker(item_id).unlink(missing_ok=True)
        if done is not None:
            _emit_transition(done, status,
                             error=str((result or {}).get("message") or "")[:300])
        return done

    def requeue(self, item_id: str, not_before: float, *,
                wait: Optional[dict[str, Any]] = None) -> Optional[RunItem]:
        """Put a CLAIMED or RUNNING item back in queued/, not claimable before
        `not_before` (epoch seconds). This is "not now", never "failed": the
        item keeps its id, priority and age, loses its claimant, and counts
        the trip in `requeues`. `wait` records why (a lease door's refusal).

        Returns None when the item is no longer claimed/running under this id
        -- cancelled meanwhile, or requeued by someone else -- which is a lost
        race, not an error. Requeueing a queued or closed item is an error:
        the first is a no-op that would silently reset a backoff, the second
        would rewrite history."""
        located = self._locate(item_id)
        if located is None:
            raise RunError(f"no such run: {item_id}")
        status, _ = located
        if status not in (STATUS_CLAIMED, STATUS_RUNNING):
            raise RunError(f"run {item_id} is {status}, only a claimed or running "
                           f"run can be requeued")
        try:
            when = float(not_before)
        except (TypeError, ValueError):
            raise RunError(f"not_before must be epoch seconds, got {not_before!r}") from None

        def _back(item: RunItem) -> None:
            item.claimed_by = None
            item.not_before = when
            item.requeues = int(item.requeues or 0) + 1
            item.wait = wait

        back = self._move(item_id, status, STATUS_QUEUED, mutate=_back)
        if back is not None:
            _emit_transition(back, "requeued",
                             reason=str((wait or {}).get("reason") or "")[:300])
        return back

    # -- suspend / resume -------------------------------------------------

    def _suspend_marker(self, item_id: str) -> Path:
        self._validate_id(item_id)
        return self.path / STATUS_RUNNING / f"{item_id}.suspend"

    def suspend_requested(self, item_id: str) -> bool:
        """Polled by whoever is RUNNING the item. Cheap: one stat."""
        return self._suspend_marker(item_id).exists()

    def suspend(self, item_id: str) -> RunItem:
        """Park a run. Queued or claimed: moved to suspended/ now, by the same
        rename a claim uses, so a suspend and a claim cannot both win. RUNNING:
        the queue cannot stop someone else's process, so it leaves a request
        beside the item and returns it still `running`; the runner sees the
        request, stops, and calls park(). The request is a separate file, never
        a rewrite of the item -- a rewrite racing finish() would resurrect a
        finished run inside running/."""
        for _ in range(3):
            located = self._locate(item_id)
            if located is None:
                raise RunError(f"no such run: {item_id}")
            status, _path = located
            if status == STATUS_SUSPENDED:
                item = self._read(status, item_id)
                if item is not None:
                    return item
                continue
            if status in CLOSED_STATUSES:
                raise RunError(f"run {item_id} is already {status}, cannot suspend")
            if status == STATUS_RUNNING:
                marker = self._suspend_marker(item_id)
                marker.write_text(str(time.time()), encoding="utf-8")
                item = self._read(STATUS_RUNNING, item_id)
                if item is not None:
                    return item
                marker.unlink(missing_ok=True)   # it finished under us
                continue
            moved = self._move(item_id, status, STATUS_SUSPENDED)
            if moved is not None:
                return moved
        raise RunError(f"run {item_id} kept changing state; try again")

    def park(self, item_id: str, checkpoint: Optional[dict[str, Any]] = None
             ) -> Optional[RunItem]:
        """The runner's half of suspending a RUNNING item: running -> suspended,
        carrying whatever it needs to continue."""
        def _checkpoint(item: RunItem) -> None:
            item.checkpoint = checkpoint
            item.claimed_by = None

        parked = self._move(item_id, STATUS_RUNNING, STATUS_SUSPENDED, mutate=_checkpoint)
        self._suspend_marker(item_id).unlink(missing_ok=True)
        if parked is not None:
            _emit_transition(parked, "suspended")
        return parked

    def resume(self, item_id: str) -> RunItem:
        located = self._locate(item_id)
        if located is None:
            raise RunError(f"no such run: {item_id}")
        status, _path = located
        if status != STATUS_SUSPENDED:
            raise RunError(f"run {item_id} is {status}, only a suspended run can be resumed")

        def _back(item: RunItem) -> None:
            item.not_before = 0.0
            item.resumes = int(item.resumes or 0) + 1

        item = self._move(item_id, STATUS_SUSPENDED, STATUS_QUEUED, mutate=_back)
        if item is None:
            raise RunError(f"run {item_id} was resumed or cancelled by someone else")
        return item

    def adopt(self, item: RunItem) -> RunItem:
        """Take in a run suspended on ANOTHER queue, under its own id. It lands
        suspended -- never queued -- so arriving is not the same as being run."""
        self._validate_id(item.id)
        if item.kind not in KINDS:
            raise RunError(f"kind must be one of {KINDS}, got {item.kind!r}")
        if self._locate(item.id) is not None:
            raise RunError(f"run {item.id} already exists in this queue")
        if item.name and self.find_by_name(item.name) is not None:
            raise RunError(f"an open run is already named {item.name!r}")
        item.status = STATUS_SUSPENDED
        item.claimed_by = None
        item.updated_at = time.time()
        self._write(STATUS_SUSPENDED, item)
        return item

    def find_by_name(self, name: str) -> Optional[RunItem]:
        """The OPEN run carrying this declared name, if any."""
        if not name:
            return None
        for item in self.list(statuses=list(OPEN_STATUSES)):
            if item.name == name:
                return item
        return None

    def cancel(self, item_id: str) -> Optional[RunItem]:
        located = self._locate(item_id)
        if located is None:
            raise RunError(f"no such run: {item_id}")
        status, _ = located
        if status not in OPEN_STATUSES:
            return self._read(status, item_id)
        cancelled = self._move(item_id, status, STATUS_CANCELLED)
        if cancelled is not None:
            _emit_transition(cancelled, "cancelled")
        return cancelled

    # ── reads ────────────────────────────────────────────────────────────

    @staticmethod
    def _read_file(target: Path) -> Optional[RunItem]:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A file mid-write, or genuinely corrupt. Skipped, never fatal —
            # one bad file must not empty the whole queue.
            return None
        try:
            return RunItem.from_dict(raw)
        except TypeError:
            return None

    def _read(self, status: str, item_id: str) -> Optional[RunItem]:
        target = self._file_in(status, item_id)
        if not target.exists():
            return None
        return self._read_file(target)

    def get(self, item_id: str) -> Optional[RunItem]:
        located = self._locate(item_id)
        if located is None:
            return None
        _, target = located
        return self._read_file(target)

    def list(self, *, statuses: Optional[list[str]] = None,
              kind: Optional[str] = None) -> list[RunItem]:
        """Sorted by priority (highest first), then submission order
        (oldest first) — a FIFO among equal priorities, never arbitrary."""
        wanted = statuses if statuses is not None else list(ALL_STATUSES)
        items: list[RunItem] = []
        for status in wanted:
            d = self.path / status
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.json")):
                item = self._read_file(f)
                if item is None:
                    continue
                if kind is not None and item.kind != kind:
                    continue
                items.append(item)
        items.sort(key=lambda it: (-it.priority, it.created_at, it.id))
        return items


def get_store() -> RunStore:
    return RunStore()


def _emit_transition(item: RunItem, event: str, **extra: Any) -> None:
    """Record an awrun transition on the lifecycle sinks. Best-effort.

    awrun is import-safe on hosts without AitherOS (its own self-tests run
    standalone), so the sink is an optional import: a host without ``lib``
    simply has no lifecycle sink and the queue is unaffected.
    """
    try:
        import importlib  # noqa: PLC0415 - optional, resolves only in the monorepo
        emit_awrun_transition = importlib.import_module(
            "lib.collective.lifecycle").emit_awrun_transition
    except Exception:  # noqa: BLE001 - standalone awrun host
        return
    try:
        emit_awrun_transition(item, event, **extra)
    except Exception as exc:  # noqa: BLE001 - telemetry never fails a queue move
        logging.getLogger("awrun.store").debug("transition emit skipped: %s", exc)
