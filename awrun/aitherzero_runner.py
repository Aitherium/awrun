"""First-class AitherZero PowerShell 7+ playbook executor for awrun (kind='aitherzero').

Bridges the `AitherZero` automation framework (77 numbered PowerShell playbooks)
into the `awrun` priority queue, `awrecover` rollback safety, `awdit` audit log,
and sealed `.anb` Agent Notebook artifact pipeline.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

_SAFE_PLAYBOOK_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


def _find_aitherzero_root(explicit: str = "") -> Optional[Path]:
    candidates = [
        explicit,
        os.environ.get("AITHERZERO_ROOT", ""),
        os.path.expanduser("~/dev/AitherZero"),
        os.path.expanduser("~/AitherZero"),
    ]
    for c in candidates:
        c = (c or "").strip()
        if c and Path(c).is_dir():
            return Path(c)
    return None


def _take_awrecover_snapshot(label: str, target_dir: Optional[Path]) -> Optional[str]:
    """Best-effort pre-flight rollback snapshot via `awrecover` when requested."""
    if target_dir is None or not target_dir.is_dir():
        return None
    exe = shutil.which("awrecover")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "snapshot", str(target_dir), "--label", label],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()[:200] or "snapshot-ok"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def run_aitherzero_item(item: Any) -> tuple[int, str]:
    """Execute one `kind='aitherzero'` awrun item via pwsh (or return dry-run plan)."""
    payload = getattr(item, "spec", None)
    if not isinstance(payload, dict):
        payload = getattr(item, "payload", None)
    if not isinstance(payload, dict):
        return 2, "aitherzero item requires a dict spec with 'playbook' or 'script'"
    playbook = str(payload.get("playbook") or payload.get("script") or "").strip()
    if not playbook or not _SAFE_PLAYBOOK_RE.match(playbook) or ".." in playbook:
        return 2, f"invalid aitherzero playbook name: {playbook!r}"

    dry_run = bool(payload.get("dry_run", False))
    args_list = [str(a) for a in (payload.get("args") or []) if isinstance(a, (str, int, float))]
    root = _find_aitherzero_root(str(payload.get("repo_dir") or ""))
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        local_pwsh = Path.home() / ".local" / "bin" / "pwsh"
        if local_pwsh.is_file():
            pwsh = str(local_pwsh)

    if dry_run:
        return 0, json.dumps({
            "dry_run": True,
            "playbook": playbook,
            "args": args_list,
            "repo_root": str(root) if root else None,
            "pwsh": pwsh,
        })

    if not pwsh:
        return 3, "pwsh (PowerShell 7+) is not installed on this host"
    if root is None:
        return 3, "AitherZero checkout not found (set AITHERZERO_ROOT or payload.repo_dir)"

    script_path = root / playbook
    if not script_path.is_file():
        found: Optional[Path] = None
        for rel in (
            root / "library" / "automation-scripts" / playbook,
            root / "automation-scripts" / playbook,
        ):
            if rel.is_file():
                found = rel
                break
        if found is None and "/" not in playbook:
            lib_dir = root / "library" / "automation-scripts"
            if lib_dir.is_dir():
                matches = sorted(lib_dir.rglob(playbook))
                if matches and matches[0].is_file():
                    found = matches[0]
        if found is not None:
            script_path = found
        else:
            return 2, f"AitherZero playbook not found under {root}: {playbook}"

    snap_info = None
    if payload.get("snapshot_dir"):
        snap_info = _take_awrecover_snapshot(
            f"awrun-{getattr(item, 'id', 'az')}", Path(str(payload["snapshot_dir"]))
        )

    timeout_s = max(5, min(int(payload.get("timeout_s") or 300), 3600))
    cmd = [pwsh, "-NoProfile", "-NonInteractive", "-File", str(script_path), *args_list]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, f"aitherzero playbook timed out after {timeout_s}s: {playbook}"
    except Exception as exc:
        return 1, f"aitherzero execution error: {type(exc).__name__}: {exc}"

    tail = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()[-3000:]
    if snap_info:
        tail = f"[awrecover:{snap_info}]\n{tail}"
    return proc.returncode, tail or f"aitherzero {playbook} exited {proc.returncode}"
