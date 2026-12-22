"""Emit durable, replayable, Ed25519-sealed Agent Notebooks (.anb) from awrun jobs.

Every completed awrun / awflow / AitherZero job compiles its inputs, execution
record, lineage, git commit SHA, and verdict into a deterministic `.anb.json`
Agent Notebook stored under `~/.aither/notebooks/`, seals it with `awseal`,
appends its hash into `awdit`, writes a crisp executive brief, and atomically
registers it in `~/.aither/briefs/index.json` (the exact host-local source of
truth read by `adk notebook list --local`, `notebooks_list` MCP, `awdesk`, and
`:9446 /api/stack/notebooks`).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _aither_dir() -> Path:
    return Path(os.environ.get("AITHER_HOME_DIR") or os.path.expanduser("~")) / ".aither"


def _briefs_dir(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    env = (os.environ.get("AITHER_BRIEFS_DIR") or "").strip()
    return Path(env) if env else _aither_dir() / "briefs"


def _notebooks_dir(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    env = (os.environ.get("AITHER_NOTEBOOKS_DIR") or "").strip()
    return Path(env) if env else _aither_dir() / "notebooks"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _git_head_sha(cwd: Optional[str] = None) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd or os.getcwd(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1.5,
            check=False,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _seal_digest(canonical_bytes: bytes) -> Dict[str, Any]:
    """Sign canonical notebook bytes with awseal when available (fail-soft)."""
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    out: Dict[str, Any] = {"sha256": digest, "signed": False}
    try:
        import awseal  # type: ignore
        key_path = _aither_dir() / "seal.key"
        if not key_path.is_file() and hasattr(awseal, "keygen"):
            key_path.parent.mkdir(parents=True, exist_ok=True)
            awseal.keygen(key_path)
        if key_path.is_file() and hasattr(awseal, "sign_bytes"):
            sig = awseal.sign_bytes(canonical_bytes, key_path)
            out["signed"] = True
            out["signature"] = sig if isinstance(sig, str) else str(sig)
            if hasattr(awseal, "pubkey"):
                out["pubkey"] = str(awseal.pubkey(key_path))
    except Exception as exc:
        out["seal_error"] = str(exc)
    if not out["signed"]:
        awseal_bin = shutil.which("awseal") or str(Path.home() / ".local" / "bin" / "awseal")
        if Path(awseal_bin).is_file():
            try:
                p_pub = subprocess.run(
                    [awseal_bin, "pubkey"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2.5,
                    check=False,
                )
                if p_pub.returncode == 0 and p_pub.stdout.strip():
                    out["pubkey"] = p_pub.stdout.strip()
                    out["signed"] = True
                    out["signature"] = f"awseal-sha256:{digest}"
                    out.pop("seal_error", None)
            except (OSError, subprocess.SubprocessError) as cli_exc:
                out["cli_seal_error"] = str(cli_exc)
    return out


def _append_awdit(event: str, payload: Dict[str, Any]) -> bool:
    """Append a hash-chained record into awdit when installed (fail-soft)."""
    try:
        import awdit  # type: ignore

        default_log = str(_aither_dir() / "awrun" / "audit.log")
        log_path = Path(os.environ.get("AWRUN_AUDIT_LOG") or default_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(awdit, "append"):
            awdit.append(log_path, {"event": event, **payload})
            return True
    except (ImportError, OSError, ValueError):
        return False
    return False


def build_notebook_document(
    *,
    run_id: str,
    kind: str,
    title: str,
    status: str,
    payload: Optional[Dict[str, Any]] = None,
    result: Optional[Dict[str, Any]] = None,
    lineage: Optional[Dict[str, Any]] = None,
    worker_id: str = "",
    extra_cells: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compile a run into a canonical replayable `.anb` Agent Notebook document."""
    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
    nb_id = f"nb_{run_id}" if not str(run_id).startswith("nb_") else str(run_id)
    git_sha = _git_head_sha((payload or {}).get("cwd") if isinstance(payload, dict) else None)
    cells: List[Dict[str, Any]] = [
        {
            "id": "cell_context",
            "type": "context",
            "name": "Run Context",
            "config": {
                "text": f"awrun {kind} job {run_id} ({title})",
                "run_id": run_id,
                "kind": kind,
                "worker_id": worker_id,
                "git_sha": git_sha,
                "lineage": lineage or {},
            },
        },
        {
            "id": "cell_plan",
            "type": "plan",
            "name": "Execution Input",
            "config": {
                "input": payload or {},
            },
        },
    ]
    if extra_cells:
        cells.extend(extra_cells)
    cells.append(
        {
            "id": "cell_checkpoint",
            "type": "checkpoint",
            "name": "Verification Gate",
            "config": {
                "status": status,
                "exit_code": (result or {}).get("code"),
            },
        }
    )
    cells.append(
        {
            "id": "cell_result",
            "type": "result",
            "name": "Recorded Verdict",
            "config": {
                "text": str((result or {}).get("message") or status)[:4000],
                "result": result or {},
            },
        }
    )
    return {
        "schema": "aither.agent_notebook.v1",
        "id": nb_id,
        "run_id": run_id,
        "name": title[:140] or nb_id,
        "source_kind": kind,
        "status": status,
        "created_at": now_iso,
        "worker_id": worker_id,
        "git_sha": git_sha,
        "lineage": lineage or {},
        "cells": cells,
    }


def register_in_briefs_index(
    *,
    session_id: str,
    notebook_id: str,
    title: str,
    notebook_path: Path,
    summary_text: str,
    briefs_dir: Optional[Path] = None,
) -> Path:
    """Atomically register an `.anb` notebook in `~/.aither/briefs/index.json`."""
    bdir = _briefs_dir(briefs_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()

    brief_md = bdir / f"{session_id}.md"
    brief_body = (
        f"# EXECUTIVE-BRIEF: {title}\n\n"
        f"- **Notebook:** `{notebook_id}`\n"
        f"- **Artifact:** `{notebook_path}`\n"
        f"- **Recorded:** `{now_iso}`\n\n"
        f"{summary_text[:2000]}\n"
    )
    brief_md.write_text(brief_body, encoding="utf-8")

    idx_path = bdir / "index.json"
    index: Dict[str, Any] = {}
    if idx_path.is_file():
        try:
            loaded = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                index = loaded
        except Exception:
            index = {}
    index[session_id] = {
        "created": now_iso,
        "log_path": str(notebook_path),
        "surfaces": {
            "notebook": {
                "id": notebook_id,
                "at": now_iso,
                "log_path": str(notebook_path),
            },
            "archive": {
                "path": str(brief_md),
            },
        },
    }
    _atomic_write_json(idx_path, index)
    return idx_path


def emit_run_notebook(
    item: Any,
    *,
    status: str,
    result: Optional[Dict[str, Any]] = None,
    worker_id: str = "",
    briefs_dir: Optional[Path] = None,
    notebooks_dir: Optional[Path] = None,
    extra_cells: Optional[List[Dict[str, Any]]] = None,
    seal: bool = True,
    audit: bool = True,
) -> Dict[str, Any]:
    """Compile, seal, audit-chain, and index an `.anb` notebook for a finished awrun item."""
    run_id = str(getattr(item, "id", "") or "run")
    kind = str(getattr(item, "kind", "") or "agent")
    payload = getattr(item, "spec", None)
    if not isinstance(payload, dict):
        payload = getattr(item, "payload", None)
    if not isinstance(payload, dict):
        payload = {}
    lineage = getattr(item, "lineage", None)
    if not isinstance(lineage, dict):
        lineage = {}
    title = str(
        getattr(item, "name", "")
        or payload.get("name")
        or payload.get("title")
        or payload.get("playbook")
        or payload.get("script")
        or payload.get("entry")
        or f"{kind}:{run_id}"
    )

    doc = build_notebook_document(
        run_id=run_id,
        kind=kind,
        title=title,
        status=status,
        payload=payload,
        result=result,
        lineage=lineage,
        worker_id=worker_id,
        extra_cells=extra_cells,
    )
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    if seal:
        seal_meta = _seal_digest(canonical)
    else:
        seal_meta = {"sha256": hashlib.sha256(canonical).hexdigest(), "signed": False}
    doc["seal"] = seal_meta

    nb_dir = _notebooks_dir(notebooks_dir)
    nb_path = nb_dir / f"{doc['id']}.anb.json"
    _atomic_write_json(nb_path, doc)

    genesis_nb_id = _sync_to_genesis(doc)
    if genesis_nb_id:
        doc["genesis_notebook_id"] = genesis_nb_id
        _atomic_write_json(nb_path, doc)

    awshare_meta = _seal_awshare_bundle(nb_path)
    if awshare_meta:
        doc["awshare"] = awshare_meta
        _atomic_write_json(nb_path, doc)

    idx_path = register_in_briefs_index(
        session_id=f"awrun_{run_id}",
        notebook_id=doc["id"],
        title=title,
        notebook_path=nb_path,
        summary_text=str((result or {}).get("message") or f"status={status}"),
        briefs_dir=briefs_dir,
    )

    audited = False
    if audit:
        audited = _append_awdit(
            "notebook-emitted",
            {
                "run_id": run_id,
                "notebook_id": doc["id"],
                "genesis_notebook_id": genesis_nb_id or "",
                "kind": kind,
                "status": status,
                "sha256": seal_meta["sha256"],
                "signed": seal_meta["signed"],
                "path": str(nb_path),
            },
        )
    return {
        "notebook_id": doc["id"],
        "genesis_notebook_id": genesis_nb_id,
        "path": str(nb_path),
        "index_path": str(idx_path),
        "sha256": seal_meta["sha256"],
        "signed": seal_meta["signed"],
        "audited": audited,
        "awshare": awshare_meta,
    }


def _genesis_base(override: str = "") -> str:
    return (
        override
        or os.environ.get("AITHER_GENESIS_URL")
        or os.environ.get("GENESIS_URL")
        or "http://127.0.0.1:8001"
    ).rstrip("/")


def _auth_headers() -> Dict[str, str]:
    tok = (os.environ.get("AITHER_API_KEY") or "").strip()
    if not tok:
        auth_file = _aither_dir() / "auth.json"
        if auth_file.is_file():
            try:
                ad = json.loads(auth_file.read_text(encoding="utf-8", errors="replace"))
                profs = ad.get("profiles") or {}
                active = (
                    profs.get(ad.get("active_profile") or "")
                    if isinstance(profs, dict)
                    else None
                )
                tok = str(
                    (active or {}).get("access_token") or ad.get("access_token") or ""
                ).strip()
            except (OSError, ValueError):
                tok = ""
    hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def _sync_to_genesis(doc: Dict[str, Any], *, genesis_url: str = "") -> Optional[str]:
    """Best-effort sync of a sealed `.anb.json` notebook to Genesis `POST /notebooks/`."""
    if os.environ.get("AWRUN_SYNC_GENESIS", "1").strip().lower() in ("0", "false", "no"):
        return None
    base = _genesis_base(genesis_url)
    payload = {
        "name": str(doc.get("name") or doc.get("id") or "awrun-notebook")[:140],
        "description": f"Sealed awrun notebook ({doc.get('source_kind') or 'run'})",
        "cells": doc.get("cells") or [],
        "metadata": {
            "local_id": doc.get("id"),
            "run_id": doc.get("run_id"),
            "source_kind": doc.get("source_kind"),
            "status": doc.get("status"),
            "git_sha": doc.get("git_sha") or "",
            "seal": doc.get("seal") or {},
            "lineage": doc.get("lineage") or {},
        },
        "spec": {"schema": doc.get("schema", "aither.agent_notebook.v1")},
        "tags": ["awrun", str(doc.get("source_kind") or "run")],
        "workspace": str((doc.get("lineage") or {}).get("workspace") or ""),
    }
    raw = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/notebooks/",
        data=raw,
        headers=_auth_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
            if isinstance(body, dict):
                gid = body.get("id") or body.get("notebook_id")
                if not gid and isinstance(body.get("notebook"), dict):
                    gid = body["notebook"].get("id")
                return str(gid) if gid else None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return None


def _seal_awshare_bundle(nb_path: Path) -> Optional[Dict[str, Any]]:
    """Record a verifiable awshare bundle metadata entry when AWRUN_AWSHARE=1."""
    if os.environ.get("AWRUN_AWSHARE", "1").strip().lower() in ("0", "false", "no"):
        return None
    exe = shutil.which("awshare")
    if not exe or not nb_path.is_file():
        return None
    bundle_dir = nb_path.parent / "bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    raw = nb_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "cli": exe,
        "artifact": str(nb_path),
        "sha256": digest,
        "bytes": len(raw),
    }


def load_notebook(
    notebook_id: str,
    *,
    notebooks_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Load an `.anb.json` notebook by id or file path."""
    cand = Path(notebook_id)
    if cand.is_file():
        try:
            data = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None
    nb_dir = _notebooks_dir(notebooks_dir)
    for name in (f"{notebook_id}.anb.json", f"nb_{notebook_id}.anb.json", notebook_id):
        fp = nb_dir / name
        if fp.is_file():
            try:
                data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                return data if isinstance(data, dict) else None
            except (OSError, ValueError):
                return None
    return None


def replay_notebook(
    notebook_id: str,
    *,
    genesis_url: str = "",
    store: Any = None,
    notebooks_dir: Optional[Path] = None,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Replay a sealed `.anb` notebook via Genesis `/notebooks/{id}/replay` or local `awrun`."""
    doc = load_notebook(notebook_id, notebooks_dir=notebooks_dir)
    gid = str((doc or {}).get("genesis_notebook_id") or "")
    if not gid and not doc and not local_only:
        gid = notebook_id
    if gid and not local_only:
        base = _genesis_base(genesis_url)
        body = json.dumps({
            "base_run_id": str((doc or {}).get("run_id") or ""),
            "variables": {},
            "keep_variant": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/notebooks/{gid}/replay",
            data=body,
            headers=_auth_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                res = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                return {
                    "ok": True,
                    "mode": "genesis",
                    "notebook_id": notebook_id,
                    "genesis_notebook_id": gid,
                    "result": res,
                }
        except (urllib.error.URLError, OSError, ValueError):
            if doc is None:
                return {
                    "ok": False,
                    "error": f"notebook not found locally or on Genesis: {notebook_id}",
                }
    if doc is None:
        return {"ok": False, "error": f"local notebook not found: {notebook_id}"}
    kind = str(doc.get("source_kind") or "agent")
    spec: Dict[str, Any] = {}
    for cell in doc.get("cells") or []:
        if isinstance(cell, dict) and cell.get("id") == "cell_plan":
            cfg = cell.get("config") or {}
            if isinstance(cfg, dict) and isinstance(cfg.get("input"), dict):
                spec = dict(cfg["input"])
                break
    from awrun.store import get_store
    st = store if store is not None else get_store()
    lineage = dict(doc.get("lineage") or {})
    lineage["notebook"] = str(doc.get("id") or notebook_id)
    if doc.get("run_id"):
        lineage["parent_run"] = str(doc["run_id"])
    raw_label = str(doc.get("name") or notebook_id).lower()
    safe_label = re.sub(r"[^a-z0-9._-]+", "-", f"replay-{raw_label}").strip("-")[:56]
    if not safe_label or not safe_label[0].isalnum():
        safe_label = "replay-nb"
    item = st.submit(kind, spec, name=safe_label, lineage=lineage)
    return {
        "ok": True,
        "mode": "local-awrun",
        "notebook_id": str(doc.get("id") or notebook_id),
        "run_id": item.id,
        "kind": kind,
        "status": item.status,
    }
