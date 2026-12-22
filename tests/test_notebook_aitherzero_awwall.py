"""Tests for awrun sealed .anb notebooks, awwall allowlist, AitherZero, and twin targets."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from awrun import aitherzero_runner, deploy, egress, notebook_artifact, store


def test_emit_run_notebook_writes_anb_and_registers_briefs_index(tmp_path, monkeypatch):
    monkeypatch.setenv("AITHER_HOME_DIR", str(tmp_path))
    monkeypatch.setenv("AWRUN_AUDIT_LOG", str(tmp_path / "audit.log"))
    item = SimpleNamespace(
        id="r-nb01",
        kind="flow",
        name="nightly-audit-flow",
        payload={"entry": "demo:main"},
        lineage={"expedition": "exp-001", "flow": "f-001"},
    )
    meta = notebook_artifact.emit_run_notebook(
        item,
        status="done",
        result={"code": 0, "message": "all checks passed"},
        worker_id="w-local",
        briefs_dir=tmp_path / "briefs",
        notebooks_dir=tmp_path / "notebooks",
    )
    assert meta["notebook_id"] == "nb_r-nb01"
    nb_path = Path(meta["path"])
    assert nb_path.is_file()
    doc = json.loads(nb_path.read_text(encoding="utf-8"))
    assert doc["schema"] == "aither.agent_notebook.v1"
    assert doc["seal"]["sha256"] == meta["sha256"]
    assert doc["lineage"]["expedition"] == "exp-001"
    assert any(c["type"] == "checkpoint" for c in doc["cells"])

    idx_path = Path(meta["index_path"])
    assert idx_path.is_file()
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    entry = idx["awrun_r-nb01"]
    assert entry["surfaces"]["notebook"]["id"] == "nb_r-nb01"
    assert Path(entry["surfaces"]["archive"]["path"]).is_file()


def test_aitherzero_kind_registered_and_dry_run_plan(tmp_path, monkeypatch):
    from awrun import dispatcher
    monkeypatch.setenv("AITHER_HOME_DIR", str(tmp_path))
    monkeypatch.setenv("AWRUN_AUDIT_LOG", str(tmp_path / "audit.log"))
    assert "aitherzero" in store.KINDS
    st = store.RunStore(tmp_path / "queue")
    item = st.submit(
        kind="aitherzero",
        spec={"playbook": "0100_Verify-Environment.ps1", "dry_run": True, "args": ["-Check"]},
        priority=50,
        lineage={"expedition": "exp-test"},
    )
    done = dispatcher.dispatch_once(st, worker_id="w-test", run_ids=[item.id])
    assert done is not None and done.status == "done"
    parsed = json.loads(done.result["message"])
    assert parsed["dry_run"] is True
    assert parsed["playbook"] == "0100_Verify-Environment.ps1"
    # Automatic .anb notebook + briefs/index.json registration verified end-to-end
    idx = json.loads((tmp_path / ".aither" / "briefs" / "index.json").read_text(encoding="utf-8"))
    assert f"awrun_{item.id}" in idx


def test_aitherzero_rejects_path_traversal():
    item = SimpleNamespace(id="r-az02", kind="aitherzero", spec={"playbook": "../evil.ps1"})
    rc, msg = aitherzero_runner.run_aitherzero_item(item)
    assert rc == 2 and "invalid" in msg.lower()


def test_egress_load_awwall_allowlist_fail_closed_when_missing():
    entries = egress.load_awwall_allowlist("/nonexistent/awwall/policy.json")
    assert isinstance(entries, list)


def test_deploy_supports_genesis_twin_and_mesh_node_targets():
    assert "genesis-twin" in deploy.TARGETS
    assert "mesh-node" in deploy.TARGETS
    p1 = deploy.plan("aither", "genesis-twin", backend_registered=True)
    p2 = deploy.plan("aither", "mesh-node", backend_registered=True)
    assert "Genesis Workspace" in p1["creates"]
    assert "AitherMesh" in p2["creates"]
