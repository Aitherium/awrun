"""Typed job-kind specs, validators, and queue helpers for Aither Model Forge.

Standard-library only: ``awrun`` ships without the monorepo, so nothing in this
module imports ``lib`` or third-party packages.

Four forge job kinds ride through the shared ``awrun`` queue:

* ``forge.compress``    -- compress/quantize a Hugging Face repo (``ptq1_0``,
  ``mixed_v3_hadamard``, ``both``, or ``none``).
* ``forge.lora``        -- post-train a LoRA adapter from a JSONL dataset or an
  ``awm`` cartridge.
* ``forge.audio_graft`` -- graft a native Whisper-Small audio encoder/projector
  onto a forged text model.
* ``forge.deploy``      -- deploy a verified GGUF bundle to ``awzeal-d`` (or an
  ``AitherComet`` Podman Quadlet) and register ``forge/<slug>`` with
  ``AitherMicroScheduler :8150``.

Placement budget & GPU lease:
  Every forge job declares its VRAM, RAM, and disk budget. When running on a
  joined fleet placement node, :func:`compute_placement_budget` folds in
  ``awrun.placement_budget.read()`` (tighten-only: never lowers the host memory
  floor).

Owner approval:
  Whenever ``estimated_cost_usd > 0`` (cloud GPU burst / paid compute) OR a
  ``hosted_maas`` public ``a30.run`` tunnel is requested, owner approval is
  REQUIRED via ``awrun.approval`` bound to the deterministic canonical JSON
  digest of the exact job spec.
"""

from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from urllib.parse import urlparse

from . import approval, placement_budget
from .store import (
    GPU_CLASSES,
    STATUS_QUEUED,
    RunError,
    RunItem,
    RunStore,
    _emit_transition,
    _new_id,
    validate_egress,
    validate_gpu,
    validate_limits,
    validate_lineage,
    validate_name,
)

# ── canonical kind names ────────────────────────────────────────────────────

KIND_COMPRESS = "forge.compress"
KIND_LORA = "forge.lora"
KIND_AUDIO_GRAFT = "forge.audio_graft"
KIND_DEPLOY = "forge.deploy"
KIND_CARTRIDGE = "forge.cartridge"

FORGE_KINDS: Tuple[str, ...] = (
    KIND_COMPRESS,
    KIND_LORA,
    KIND_AUDIO_GRAFT,
    KIND_DEPLOY,
    KIND_CARTRIDGE,
)
FORGE_GPU_KINDS = frozenset(FORGE_KINDS)

#: Mapping from forge dot-kind to awrun.approval's ^[a-z][a-z0-9-]{1,40}$ kind.
_APPROVAL_KIND_MAP: Dict[str, str] = {
    KIND_COMPRESS: "forge-compress",
    KIND_LORA: "forge-lora",
    KIND_AUDIO_GRAFT: "forge-audio-graft",
    KIND_DEPLOY: "forge-deploy",
    KIND_CARTRIDGE: "forge-cartridge",
}

LICENSE_LANES: Tuple[str, ...] = ("sovereign_local", "hosted_maas")
COMPUTE_LANES: Tuple[str, ...] = ("auto", "local", "aws_burst")
COMPRESS_PROFILES: Tuple[str, ...] = ("ptq1_0", "mixed_v3_hadamard", "both", "none")
LORA_SOURCES: Tuple[str, ...] = ("none", "jsonl", "cartridge_awm")
COMET_TARGETS: Tuple[str, ...] = ("quadlet", "local", "cloud-gpu")
SPINE_VERSIONS: Tuple[str, ...] = ("14b", "8b")
DEFAULT_CARTRIDGE_INSTANCE_TYPE = "g6e.xlarge"

_CARTRIDGE_SPINE_REPOS: Dict[str, str] = {
    "14b": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
}

#: Default loopback port pool for forged awzeal-d deployments (never collides
#: with awzeal-v2-5070.service on :10000).
FORGE_PORT_POOL_MIN = 10020
FORGE_PORT_POOL_MAX = 10039

#: DNS-safe & Quadlet-safe slug: <= 48 chars so ``awzeal-forge-<slug>`` stays
#: within AitherComet's 63-char service_name limit.
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DECISION_CARD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,80}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_S3_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
_S3_URI_RE = re.compile(r"^s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+)$")


class ForgeSpecError(RunError):
    """Raised when a forge.* job spec fails strict typed validation."""


# ── primitive validators ────────────────────────────────────────────────────


def approval_kind_for(kind: str) -> str:
    """Return the ``awrun.approval``-compatible kind token for a forge kind."""
    mapped = _APPROVAL_KIND_MAP.get(str(kind or ""))
    if not mapped:
        raise ForgeSpecError(
            f"unknown forge kind {kind!r}; expected one of {FORGE_KINDS}"
        )
    return mapped


def _reject_control(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ForgeSpecError(f"{field_name} must be a string, got {type(value).__name__}")
    if _CONTROL_RE.search(value):
        raise ForgeSpecError(f"{field_name} contains disallowed control characters")
    return value


def validate_slug(slug: str) -> str:
    """Validate a DNS/Quadlet-safe forged model slug."""
    text = _reject_control(slug, "slug").strip()
    if "--" in text or text.endswith("-") or not _SLUG_RE.fullmatch(text):
        raise ForgeSpecError(
            f"invalid slug {slug!r}: want lowercase [a-z0-9-], 1..48 chars, "
            "no trailing hyphen or '--'"
        )
    return text


def slug_from_repo(repo_id: str) -> str:
    """Derive a clean DNS/Quadlet-safe slug from a Hugging Face repo ID."""
    validated = validate_repo_id(repo_id)
    tail = validated.split("/", 1)[1].lower()
    slug = re.sub(r"[^a-z0-9]+", "-", tail).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:48].rstrip("-")
    if not slug or not _SLUG_RE.fullmatch(slug):
        raise ForgeSpecError(f"could not derive a valid slug from repo_id {repo_id!r}")
    return slug


def validate_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face ``owner/model`` repo identifier."""
    text = _reject_control(repo_id, "repo_id").strip()
    if ".." in text or not _REPO_ID_RE.fullmatch(text):
        raise ForgeSpecError(
            f"invalid repo_id {repo_id!r}: want 'owner/model' with no '..' or spaces"
        )
    return text


def _validate_path(path: Optional[str], field_name: str, *, required: bool = False) -> Optional[str]:
    if path is None or str(path).strip() == "":
        if required:
            raise ForgeSpecError(f"{field_name} is required")
        return None
    text = _reject_control(str(path), field_name).strip()
    if ".." in Path(text).parts:
        raise ForgeSpecError(f"{field_name} must not contain '..' path traversal: {text!r}")
    return text


def _validate_positive_int(value: Any, field_name: str, *, minimum: int = 1, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ForgeSpecError(f"{field_name} must be an integer, got {value!r}")
    if value < minimum:
        raise ForgeSpecError(f"{field_name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ForgeSpecError(f"{field_name} must be <= {maximum}, got {value}")
    return value


def _validate_nonneg_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ForgeSpecError(f"{field_name} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ForgeSpecError(f"{field_name} must be finite and >= 0, got {value!r}")
    return round(fval, 6)


def _validate_optional_port(port: Any) -> Optional[int]:
    if port is None:
        return None
    p = _validate_positive_int(port, "port", minimum=1024, maximum=65535)
    return p


def _validate_choice(value: Any, field_name: str, choices: Tuple[str, ...]) -> str:
    text = _reject_control(str(value or ""), field_name).strip()
    if text not in choices:
        raise ForgeSpecError(f"{field_name} must be one of {choices}, got {value!r}")
    return text


def _validate_optional_approval_id(approval_id: Optional[str]) -> Optional[str]:
    if approval_id is None or str(approval_id).strip() == "":
        return None
    aid = _reject_control(str(approval_id), "approval_id").strip()
    if not approval.ID_RE.fullmatch(aid):
        raise ForgeSpecError(
            f"invalid approval_id {approval_id!r}: expected apr-<16 lowercase hex>"
        )
    return aid


def _validate_optional_decision_card(card_id: Optional[str]) -> Optional[str]:
    if card_id is None or str(card_id).strip() == "":
        return None
    cid = _reject_control(str(card_id), "decision_card_id").strip()
    if not _DECISION_CARD_RE.fullmatch(cid):
        raise ForgeSpecError(f"invalid decision_card_id {card_id!r}")
    return cid


def _validate_cartridge_token(value: Any, field_name: str) -> str:
    text = _reject_control(value, field_name).strip() if isinstance(value, str) else ""
    if not isinstance(value, str):
        raise ForgeSpecError(f"{field_name} must be a string, got {type(value).__name__}")
    if not text or ".." in text or "/" in text or "\\" in text or not _SAFE_ID_RE.fullmatch(text):
        raise ForgeSpecError(
            f"invalid {field_name} {value!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,95}}$ "
            "with no '..' or slashes"
        )
    return text


def _validate_expert_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ForgeSpecError(f"expert_name must be a string, got {type(value).__name__}")
    raw = _reject_control(value, "expert_name")
    text = raw.strip()
    if (
        not text
        or len(text) > 128
        or ".." in text
        or "/" in text
        or "\\" in text
        or "," in text
        or ":" in text
    ):
        raise ForgeSpecError(
            f"invalid expert_name {value!r}: must be 1..128 chars without "
            "'..', slashes, ',', or ':'"
        )
    return text


def _validate_s3_uri(value: Any, field_name: str = "dataset_s3_uri") -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ForgeSpecError(f"{field_name} must be a string, got {type(value).__name__}")
    raw = _reject_control(value, field_name)
    text = raw.strip()
    if not text:
        return ""
    m = _S3_URI_RE.fullmatch(text)
    if not m:
        raise ForgeSpecError(f"invalid {field_name} {value!r}: expected s3://<bucket>/<key>")
    bucket, key = m.group(1), m.group(2)
    if ".." in bucket:
        raise ForgeSpecError(f"invalid {field_name} {value!r}: invalid bucket")
    if not key.strip("/") or "\\" in key or ".." in key.split("/"):
        raise ForgeSpecError(
            f"invalid {field_name} {value!r}: path traversal or empty key not allowed"
        )
    return text


def _validate_s3_bucket(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ForgeSpecError(f"s3_bucket must be a string, got {type(value).__name__}")
    raw = _reject_control(value, "s3_bucket")
    text = raw.strip()
    if not text:
        return ""
    if ".." in text or not _S3_BUCKET_RE.fullmatch(text):
        raise ForgeSpecError(f"invalid s3_bucket {value!r}")
    return text


def _derive_cartridge_slug(tenant_id: str, expert_name: str, cartridge_id: str) -> str:
    raw = f"{tenant_id}-{expert_name}".lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:48].rstrip("-")
    if not slug or not _SLUG_RE.fullmatch(slug):
        fallback = re.sub(r"[^a-z0-9]+", "-", cartridge_id.lower()).strip("-")
        fallback = re.sub(r"-{2,}", "-", fallback)[:48].rstrip("-")
        slug = fallback or "cartridge"
    return validate_slug(slug)


# ── placement budget & approval models ──────────────────────────────────────


@dataclass(frozen=True)
class PlacementBudgetSpec:
    """GPU VRAM, host RAM, and disk budget for one forge job."""

    vram_mb: int
    disk_gb: float
    ram_mb: int
    gpu_class: str = "training"
    host_pref: str = "auto"
    ttl_s: int = 3600
    node_headroom_gb: float = 0.0
    node_pending_gb: float = 0.0
    effective_memory_floor_mb: int = 0
    placement_note: str = ""

    def to_gpu_request(self, *, backend: str = "awzeal-forge") -> Dict[str, Any]:
        """Return a normalized ``awrun`` GPU lease request."""
        req: Dict[str, Any] = {
            "class": self.gpu_class,
            "vram_mb": int(self.vram_mb),
            "host_pref": self.host_pref or "auto",
            "ttl_s": int(self.ttl_s),
            "backend": backend,
        }
        validated = validate_gpu("render", req)
        assert validated is not None
        return validated

    def to_limits(self, *, timeout_s: Optional[int] = None, cpus: Optional[float] = None) -> Dict[str, Any]:
        """Return an ``awrun.store``-compatible ``limits`` mapping."""
        raw: Dict[str, Any] = {
            "memory_mb": int(max(self.ram_mb, self.effective_memory_floor_mb)),
            "timeout_s": int(timeout_s if timeout_s is not None else self.ttl_s),
        }
        if cpus is not None:
            raw["cpus"] = float(cpus)
        validated = validate_limits(raw)
        assert validated is not None
        return validated

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_placement_budget(
    *,
    vram_mb: int,
    disk_gb: float,
    ram_mb: int,
    gpu_class: str = "training",
    host_pref: str = "auto",
    ttl_s: int = 3600,
    placement_root: Optional[Path] = None,
    is_active: Any = None,
) -> PlacementBudgetSpec:
    """Combine a job's declared budget with local fleet placement reserves.

    Tighten-only: on a joined placement node, ``effective_memory_floor_mb`` is
    raised by ``headroom_gb + pending_gb`` from ``awrun.placement_budget.read``.
    """
    vram = _validate_positive_int(vram_mb, "vram_mb", minimum=256)
    ram = _validate_positive_int(ram_mb, "ram_mb", minimum=512)
    disk = _validate_nonneg_float(disk_gb, "disk_gb")
    if disk <= 0.0:
        raise ForgeSpecError(f"disk_gb must be > 0, got {disk_gb!r}")
    cls = _validate_choice(gpu_class, "gpu_class", GPU_CLASSES)
    ttl = _validate_positive_int(ttl_s, "ttl_s", minimum=60, maximum=24 * 3600)
    pref = _reject_control(str(host_pref or "auto"), "host_pref").strip() or "auto"

    placed = placement_budget.read(root=placement_root, is_active=is_active)
    if placed is None:
        return PlacementBudgetSpec(
            vram_mb=vram,
            disk_gb=disk,
            ram_mb=ram,
            gpu_class=cls,
            host_pref=pref,
            ttl_s=ttl,
            effective_memory_floor_mb=ram,
        )

    headroom_gb = float(placed.get("headroom_gb") or 0.0)
    pending_gb = float(placed.get("pending_gb") or 0.0)
    reserved_mb = int(math.ceil((headroom_gb + pending_gb) * 1024.0))
    return PlacementBudgetSpec(
        vram_mb=vram,
        disk_gb=disk,
        ram_mb=ram,
        gpu_class=cls,
        host_pref=pref,
        ttl_s=ttl,
        node_headroom_gb=round(headroom_gb, 3),
        node_pending_gb=round(pending_gb, 3),
        effective_memory_floor_mb=ram + reserved_mb,
        placement_note=str(placed.get("note") or ""),
    )


@dataclass(frozen=True)
class ApprovalRequirement:
    """Owner approval policy verdict for a forge.* job."""

    required: bool
    estimated_cost_usd: float
    action: str
    approval_kind: str
    reason: str
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    payload_digest: str = ""

    @property
    def satisfied_by_token(self) -> bool:
        """Whether the caller supplied an approval_id or decision_card_id."""
        if not self.required:
            return True
        return bool(self.approval_id or self.decision_card_id)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── typed job specs ─────────────────────────────────────────────────────────


@dataclass
class ForgeCompressSpec:
    repo_id: str
    slug: str
    profile: str = "mixed_v3_hadamard"
    target_lane: str = "sovereign_local"
    compute_lane: str = "auto"
    auto_deploy: bool = False
    publish_hf: bool = False
    estimated_cost_usd: float = 0.0
    vram_mb: int = 12288
    disk_gb: float = 40.0
    ram_mb: int = 16384
    gpu_class: str = "training"
    host_pref: str = "auto"
    ttl_s: int = 7200
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    license_id: str = ""
    license_flags: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default=KIND_COMPRESS, init=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ForgeLoraSpec:
    repo_id: str
    slug: str
    lora_source: str = "jsonl"
    lora_dataset_path: str = ""
    base_gguf_path: Optional[str] = None
    rank: int = 16
    epochs: int = 2
    target_lane: str = "sovereign_local"
    compute_lane: str = "auto"
    auto_deploy: bool = False
    estimated_cost_usd: float = 0.0
    vram_mb: int = 12288
    disk_gb: float = 30.0
    ram_mb: int = 16384
    gpu_class: str = "training"
    host_pref: str = "auto"
    ttl_s: int = 7200
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    license_id: str = ""
    license_flags: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default=KIND_LORA, init=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ForgeAudioGraftSpec:
    repo_id: str
    slug: str
    base_gguf_path: Optional[str] = None
    whisper_model: str = "whisper-small"
    target_lane: str = "sovereign_local"
    compute_lane: str = "auto"
    auto_deploy: bool = False
    estimated_cost_usd: float = 0.0
    vram_mb: int = 8192
    disk_gb: float = 20.0
    ram_mb: int = 12288
    gpu_class: str = "training"
    host_pref: str = "auto"
    ttl_s: int = 3600
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    license_id: str = ""
    license_flags: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default=KIND_AUDIO_GRAFT, init=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ForgeDeploySpec:
    slug: str
    gguf_path: str
    repo_id: Optional[str] = None
    lane: str = "sovereign_local"
    port: Optional[int] = None
    mmproj_path: Optional[str] = None
    audio_proj_path: Optional[str] = None
    whisper_gguf_path: Optional[str] = None
    lora_path: Optional[str] = None
    register_router: bool = True
    expose_tunnel: bool = False
    comet_target: str = "quadlet"
    estimated_cost_usd: float = 0.0
    vram_mb: int = 8192
    disk_gb: float = 10.0
    ram_mb: int = 8192
    gpu_class: str = "chat"
    host_pref: str = "auto"
    ttl_s: int = 1800
    dry_run: bool = False
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    license_id: str = ""
    license_flags: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default=KIND_DEPLOY, init=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ForgeCartridgeSpec:
    tenant_id: str
    cartridge_id: str
    expert_name: str
    spine_version: str = "14b"
    dataset_s3_uri: str = ""
    eval_s3_uri: str = ""
    lora_dataset_path: str = ""
    repo_url: str = ""
    zero_retention: bool = True
    s3_bucket: str = ""
    s3_prefix: str = ""
    skip_compression: bool = False
    existing_ptq2_prefix: str = ""
    s3_kms_key_id: str = ""
    slug: str = ""
    repo_id: str = ""
    rank: int = 16
    alpha: float = 32.0
    steps: int = 100
    lr: float = 5e-5
    max_seq_len: int = 768
    lora_dtype: str = "f16"
    target_lane: str = "hosted_maas"
    compute_lane: str = "aws_burst"
    instance_type: str = DEFAULT_CARTRIDGE_INSTANCE_TYPE
    estimated_cost_usd: float = 0.0
    vram_mb: int = 12288
    disk_gb: float = 30.0
    ram_mb: int = 16384
    gpu_class: str = "training"
    host_pref: str = "auto"
    ttl_s: int = 7200
    approval_id: Optional[str] = None
    decision_card_id: Optional[str] = None
    license_id: str = "apache-2.0"
    license_flags: Dict[str, Any] = field(default_factory=dict)

    kind: str = field(default=KIND_CARTRIDGE, init=False)

    def __post_init__(self) -> None:
        if not self.s3_prefix and self.tenant_id and self.cartridge_id:
            self.s3_prefix = self.s3_output_prefix()
        if not self.repo_id:
            self.repo_id = _CARTRIDGE_SPINE_REPOS.get(
                str(self.spine_version or "14b"), _CARTRIDGE_SPINE_REPOS["14b"]
            )
        if not self.slug and self.tenant_id and self.cartridge_id:
            self.slug = _derive_cartridge_slug(
                self.tenant_id, self.expert_name or self.cartridge_id, self.cartridge_id
            )

    def s3_output_prefix(self) -> str:
        return f"tenants/{self.tenant_id}/cartridges/{self.cartridge_id}/"

    def to_batch_entry(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "cartridge_id": self.cartridge_id,
            "expert_name": self.expert_name,
            "spine_version": self.spine_version,
            "slug": self.slug,
            "repo_id": self.repo_id,
            "profile": "tenant-cartridge",
            "dataset_s3_uri": self.dataset_s3_uri,
            "eval_s3_uri": self.eval_s3_uri,
            "lora_dataset_path": self.lora_dataset_path,
            "repo_url": self.repo_url,
            "zero_retention": bool(self.zero_retention),
            "s3_bucket": self.s3_bucket,
            "s3_prefix": self.s3_output_prefix(),
            "skip_compression": bool(self.skip_compression),
            "existing_ptq2_prefix": self.existing_ptq2_prefix,
            "s3_kms_key_id": self.s3_kms_key_id,
            "rank": int(self.rank),
            "alpha": float(self.alpha),
            "steps": int(self.steps),
            "lr": float(self.lr),
            "max_seq_len": int(self.max_seq_len),
            "lora_dtype": self.lora_dtype,
            "target_lane": self.target_lane,
            "compute_lane": self.compute_lane,
            "instance_type": self.instance_type,
            "artifact_filename": "adapter.gguf",
            "lora_name": "adapter.gguf",
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


ForgeJobSpec = Union[
    ForgeCompressSpec,
    ForgeLoraSpec,
    ForgeAudioGraftSpec,
    ForgeDeploySpec,
    ForgeCartridgeSpec,
]
_FORGE_SPEC_TYPES = (
    ForgeCompressSpec,
    ForgeLoraSpec,
    ForgeAudioGraftSpec,
    ForgeDeploySpec,
    ForgeCartridgeSpec,
)


def _validate_license_flags(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ForgeSpecError(f"license_flags must be a mapping, got {type(raw).__name__}")
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        key = _reject_control(str(k), "license_flags key")
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[key] = v
        elif isinstance(v, list):
            out[key] = [_reject_control(str(x), f"license_flags.{key}[]") for x in v]
        else:
            raise ForgeSpecError(f"unsupported license_flags.{key} value type {type(v).__name__}")
    return out


def validate_forge_spec(kind: str, raw: Dict[str, Any]) -> ForgeJobSpec:
    """Validate and normalize a raw spec dict into a typed forge job spec."""
    if kind not in FORGE_KINDS:
        raise ForgeSpecError(f"unknown forge kind {kind!r}; expected one of {FORGE_KINDS}")
    if not isinstance(raw, dict):
        raise ForgeSpecError(f"spec must be a mapping, got {type(raw).__name__}")

    cost = _validate_nonneg_float(raw.get("estimated_cost_usd", 0.0), "estimated_cost_usd")
    aid = _validate_optional_approval_id(raw.get("approval_id"))
    cid = _validate_optional_decision_card(raw.get("decision_card_id"))
    lic = _reject_control(str(raw.get("license_id") or ""), "license_id").strip()
    lflags = _validate_license_flags(raw.get("license_flags"))

    if kind == KIND_COMPRESS:
        repo_id = validate_repo_id(str(raw.get("repo_id") or ""))
        slug = validate_slug(str(raw["slug"])) if raw.get("slug") else slug_from_repo(repo_id)
        profile = _validate_choice(raw.get("profile", "mixed_v3_hadamard"), "profile", COMPRESS_PROFILES)
        target_lane = _validate_choice(raw.get("target_lane", "sovereign_local"), "target_lane", LICENSE_LANES)
        compute_lane = _validate_choice(raw.get("compute_lane", "auto"), "compute_lane", COMPUTE_LANES)
        vram_mb = _validate_positive_int(raw.get("vram_mb", 12288), "vram_mb", minimum=256)
        disk_gb = _validate_nonneg_float(raw.get("disk_gb", 40.0), "disk_gb")
        if disk_gb <= 0.0:
            raise ForgeSpecError("disk_gb must be > 0")
        ram_mb = _validate_positive_int(raw.get("ram_mb", 16384), "ram_mb", minimum=512)
        gpu_class = _validate_choice(raw.get("gpu_class", "training"), "gpu_class", GPU_CLASSES)
        host_pref = _reject_control(str(raw.get("host_pref", "auto")), "host_pref").strip() or "auto"
        ttl_s = _validate_positive_int(raw.get("ttl_s", 7200), "ttl_s", minimum=60, maximum=24 * 3600)
        return ForgeCompressSpec(
            repo_id=repo_id,
            slug=slug,
            profile=profile,
            target_lane=target_lane,
            compute_lane=compute_lane,
            auto_deploy=bool(raw.get("auto_deploy", False)),
            publish_hf=bool(raw.get("publish_hf", False)),
            estimated_cost_usd=cost,
            vram_mb=vram_mb,
            disk_gb=disk_gb,
            ram_mb=ram_mb,
            gpu_class=gpu_class,
            host_pref=host_pref,
            ttl_s=ttl_s,
            approval_id=aid,
            decision_card_id=cid,
            license_id=lic,
            license_flags=lflags,
        )

    if kind == KIND_LORA:
        repo_id = validate_repo_id(str(raw.get("repo_id") or ""))
        slug = validate_slug(str(raw["slug"])) if raw.get("slug") else slug_from_repo(repo_id)
        lora_source = _validate_choice(raw.get("lora_source", "jsonl"), "lora_source", ("jsonl", "cartridge_awm"))
        dataset = _validate_path(raw.get("lora_dataset_path"), "lora_dataset_path", required=True)
        assert dataset is not None
        base_gguf = _validate_path(raw.get("base_gguf_path"), "base_gguf_path", required=False)
        rank = _validate_positive_int(raw.get("rank", 16), "rank", minimum=1, maximum=256)
        epochs = _validate_positive_int(raw.get("epochs", 2), "epochs", minimum=1, maximum=50)
        target_lane = _validate_choice(raw.get("target_lane", "sovereign_local"), "target_lane", LICENSE_LANES)
        compute_lane = _validate_choice(raw.get("compute_lane", "auto"), "compute_lane", COMPUTE_LANES)
        vram_mb = _validate_positive_int(raw.get("vram_mb", 12288), "vram_mb", minimum=256)
        disk_gb = _validate_nonneg_float(raw.get("disk_gb", 30.0), "disk_gb")
        if disk_gb <= 0.0:
            raise ForgeSpecError("disk_gb must be > 0")
        ram_mb = _validate_positive_int(raw.get("ram_mb", 16384), "ram_mb", minimum=512)
        gpu_class = _validate_choice(raw.get("gpu_class", "training"), "gpu_class", GPU_CLASSES)
        host_pref = _reject_control(str(raw.get("host_pref", "auto")), "host_pref").strip() or "auto"
        ttl_s = _validate_positive_int(raw.get("ttl_s", 7200), "ttl_s", minimum=60, maximum=24 * 3600)
        return ForgeLoraSpec(
            repo_id=repo_id,
            slug=slug,
            lora_source=lora_source,
            lora_dataset_path=dataset,
            base_gguf_path=base_gguf,
            rank=rank,
            epochs=epochs,
            target_lane=target_lane,
            compute_lane=compute_lane,
            auto_deploy=bool(raw.get("auto_deploy", False)),
            estimated_cost_usd=cost,
            vram_mb=vram_mb,
            disk_gb=disk_gb,
            ram_mb=ram_mb,
            gpu_class=gpu_class,
            host_pref=host_pref,
            ttl_s=ttl_s,
            approval_id=aid,
            decision_card_id=cid,
            license_id=lic,
            license_flags=lflags,
        )

    if kind == KIND_AUDIO_GRAFT:
        repo_id = validate_repo_id(str(raw.get("repo_id") or ""))
        slug = validate_slug(str(raw["slug"])) if raw.get("slug") else slug_from_repo(repo_id)
        base_gguf = _validate_path(raw.get("base_gguf_path"), "base_gguf_path", required=False)
        whisper_model = _reject_control(str(raw.get("whisper_model", "whisper-small")), "whisper_model").strip()
        if not whisper_model:
            raise ForgeSpecError("whisper_model must be non-empty")
        target_lane = _validate_choice(raw.get("target_lane", "sovereign_local"), "target_lane", LICENSE_LANES)
        compute_lane = _validate_choice(raw.get("compute_lane", "auto"), "compute_lane", COMPUTE_LANES)
        vram_mb = _validate_positive_int(raw.get("vram_mb", 8192), "vram_mb", minimum=256)
        disk_gb = _validate_nonneg_float(raw.get("disk_gb", 20.0), "disk_gb")
        if disk_gb <= 0.0:
            raise ForgeSpecError("disk_gb must be > 0")
        ram_mb = _validate_positive_int(raw.get("ram_mb", 12288), "ram_mb", minimum=512)
        gpu_class = _validate_choice(raw.get("gpu_class", "training"), "gpu_class", GPU_CLASSES)
        host_pref = _reject_control(str(raw.get("host_pref", "auto")), "host_pref").strip() or "auto"
        ttl_s = _validate_positive_int(raw.get("ttl_s", 3600), "ttl_s", minimum=60, maximum=24 * 3600)
        return ForgeAudioGraftSpec(
            repo_id=repo_id,
            slug=slug,
            base_gguf_path=base_gguf,
            whisper_model=whisper_model,
            target_lane=target_lane,
            compute_lane=compute_lane,
            auto_deploy=bool(raw.get("auto_deploy", False)),
            estimated_cost_usd=cost,
            vram_mb=vram_mb,
            disk_gb=disk_gb,
            ram_mb=ram_mb,
            gpu_class=gpu_class,
            host_pref=host_pref,
            ttl_s=ttl_s,
            approval_id=aid,
            decision_card_id=cid,
            license_id=lic,
            license_flags=lflags,
        )

    if kind == KIND_CARTRIDGE:
        tenant_id = _validate_cartridge_token(raw.get("tenant_id"), "tenant_id")
        cartridge_id = _validate_cartridge_token(raw.get("cartridge_id"), "cartridge_id")
        expert_name = _validate_expert_name(raw.get("expert_name"))
        spine_version = _validate_choice(
            str(raw.get("spine_version") or "14b").lower(),
            "spine_version",
            SPINE_VERSIONS,
        )
        raw_zr = raw.get("zero_retention", True)
        if not isinstance(raw_zr, bool):
            raise ForgeSpecError(f"zero_retention must be a boolean, got {raw_zr!r}")
        zero_retention = bool(raw_zr)
        target_lane = _validate_choice(
            raw.get("target_lane", "hosted_maas"), "target_lane", LICENSE_LANES
        )
        if target_lane == "hosted_maas" and not zero_retention:
            raise ForgeSpecError(
                "zero_retention=True is required when target_lane='hosted_maas'"
            )
        compute_lane = _validate_choice(
            raw.get("compute_lane", "aws_burst"), "compute_lane", COMPUTE_LANES
        )
        dataset_s3_uri = _validate_s3_uri(raw.get("dataset_s3_uri"), "dataset_s3_uri")
        eval_s3_uri = _validate_s3_uri(raw.get("eval_s3_uri"), "eval_s3_uri")
        lora_dataset_path = (
            _validate_path(raw.get("lora_dataset_path"), "lora_dataset_path", required=False) or ""
        )
        if lora_dataset_path and (target_lane == "hosted_maas" or compute_lane == "aws_burst"):
            raise ForgeSpecError(
                "lora_dataset_path is not permitted for hosted_maas / aws_burst forge.cartridge"
            )
        raw_repo_url = raw.get("repo_url") or ""
        if not isinstance(raw_repo_url, str):
            raise ForgeSpecError(f"repo_url must be a string, got {type(raw_repo_url).__name__}")
        repo_url = _reject_control(raw_repo_url, "repo_url").strip()
        if repo_url:
            parsed_repo = urlparse(repo_url)
            repo_scheme = (parsed_repo.scheme or "").lower()
            repo_host = (parsed_repo.hostname or "").strip().lower().rstrip(".")
            if (
                repo_scheme == "file"
                or repo_scheme not in ("https", "git")
                or not parsed_repo.netloc
                or not repo_host
                or ".." in (parsed_repo.path or "").split("/")
                or any(ch.isspace() for ch in repo_url)
            ):
                raise ForgeSpecError(f"invalid repo_url for forge.cartridge: {repo_url!r}")
            if (
                repo_host
                in (
                    "localhost",
                    "localhost.localdomain",
                    "metadata.google.internal",
                    "metadata",
                )
                or repo_host.endswith((".local", ".internal", ".localhost"))
            ):
                raise ForgeSpecError(
                    f"unsafe internal/metadata repo_url for forge.cartridge: {repo_url!r}"
                )
            try:
                repo_ip = ipaddress.ip_address(repo_host)
            except ValueError:
                repo_ip = None
            if repo_ip is not None and (
                repo_ip.is_loopback
                or repo_ip.is_private
                or repo_ip.is_link_local
                or repo_ip.is_multicast
                or repo_ip.is_reserved
                or repo_ip.is_unspecified
            ):
                raise ForgeSpecError(
                    f"unsafe non-public IP repo_url for forge.cartridge: {repo_url!r}"
                )
        if not dataset_s3_uri and not lora_dataset_path and not repo_url:
            raise ForgeSpecError(
                "dataset_s3_uri, repo_url, or lora_dataset_path is required for forge.cartridge"
            )
        s3_bucket = _validate_s3_bucket(raw.get("s3_bucket"))
        raw_skip_comp = raw.get("skip_compression", False)
        if not isinstance(raw_skip_comp, bool):
            raise ForgeSpecError(f"skip_compression must be a boolean, got {raw_skip_comp!r}")
        skip_compression = bool(raw_skip_comp)
        raw_ptq2_pref = raw.get("existing_ptq2_prefix", "")
        if raw_ptq2_pref is None:
            existing_ptq2_prefix = ""
        elif not isinstance(raw_ptq2_pref, str):
            raise ForgeSpecError(
                f"existing_ptq2_prefix must be a string, got {type(raw_ptq2_pref).__name__}"
            )
        else:
            existing_ptq2_prefix = _reject_control(raw_ptq2_pref, "existing_ptq2_prefix").strip()
        if existing_ptq2_prefix and (
            ".." in existing_ptq2_prefix
            or "\\" in existing_ptq2_prefix
            or any(ch.isspace() for ch in existing_ptq2_prefix)
        ):
            raise ForgeSpecError(f"invalid existing_ptq2_prefix {raw_ptq2_pref!r}")
        if skip_compression and not existing_ptq2_prefix:
            raise ForgeSpecError("skip_compression=True requires existing_ptq2_prefix")
        raw_kms = raw.get("s3_kms_key_id", "")
        if raw_kms is None:
            s3_kms_key_id = ""
        elif not isinstance(raw_kms, str):
            raise ForgeSpecError(
                f"s3_kms_key_id must be a string, got {type(raw_kms).__name__}"
            )
        else:
            s3_kms_key_id = _reject_control(raw_kms, "s3_kms_key_id").strip()
        if s3_kms_key_id and any(ch.isspace() for ch in s3_kms_key_id):
            raise ForgeSpecError(f"invalid s3_kms_key_id {raw_kms!r}: whitespace not allowed")
        expected_prefix = f"tenants/{tenant_id}/cartridges/{cartridge_id}/"
        raw_prefix_val = raw.get("s3_prefix")
        if raw_prefix_val is not None and not isinstance(raw_prefix_val, str):
            raise ForgeSpecError(
                f"s3_prefix must be a string, got {type(raw_prefix_val).__name__}"
            )
        raw_prefix = _reject_control(raw_prefix_val or "", "s3_prefix").strip()
        if raw_prefix:
            if ".." in raw_prefix or "\\" in raw_prefix:
                raise ForgeSpecError(
                    f"invalid s3_prefix {raw_prefix!r}: path traversal not allowed"
                )
            norm_prefix = raw_prefix.lstrip("/")
            if not norm_prefix.endswith("/"):
                norm_prefix += "/"
            if norm_prefix != expected_prefix:
                raise ForgeSpecError(
                    f"s3_prefix {raw_prefix!r} must match tenant-isolated prefix "
                    f"{expected_prefix!r}"
                )
            s3_prefix = norm_prefix
        else:
            s3_prefix = expected_prefix

        slug = (
            validate_slug(str(raw["slug"]))
            if raw.get("slug")
            else _derive_cartridge_slug(tenant_id, expert_name, cartridge_id)
        )
        repo_id = (
            validate_repo_id(str(raw["repo_id"]))
            if raw.get("repo_id")
            else _CARTRIDGE_SPINE_REPOS[spine_version]
        )
        rank = _validate_positive_int(raw.get("rank", 16), "rank", minimum=1, maximum=256)
        raw_alpha = raw.get("alpha", float(2 * rank))
        alpha = _validate_nonneg_float(raw_alpha, "alpha")
        if alpha <= 0.0:
            raise ForgeSpecError("alpha must be > 0")
        steps = _validate_positive_int(raw.get("steps", 100), "steps", minimum=1, maximum=10000)
        raw_lr = raw.get("lr", 5e-5)
        if isinstance(raw_lr, bool) or not isinstance(raw_lr, (int, float)):
            raise ForgeSpecError(f"lr must be a number, got {raw_lr!r}")
        lr = float(raw_lr)
        if not math.isfinite(lr) or lr <= 0.0:
            raise ForgeSpecError(f"lr must be finite and > 0, got {raw_lr!r}")
        max_seq_len = _validate_positive_int(
            raw.get("max_seq_len", 768), "max_seq_len", minimum=64, maximum=32768
        )
        lora_dtype = _validate_choice(
            str(raw.get("lora_dtype", "f16")).lower(), "lora_dtype", ("f16", "f32")
        )
        instance_type = _reject_control(
            str(raw.get("instance_type") or DEFAULT_CARTRIDGE_INSTANCE_TYPE),
            "instance_type",
        ).strip()
        if not instance_type or any(ch.isspace() for ch in instance_type):
            raise ForgeSpecError(f"invalid instance_type {raw.get('instance_type')!r}")
        vram_mb = _validate_positive_int(raw.get("vram_mb", 12288), "vram_mb", minimum=256)
        disk_gb = _validate_nonneg_float(raw.get("disk_gb", 30.0), "disk_gb")
        if disk_gb <= 0.0:
            raise ForgeSpecError("disk_gb must be > 0")
        ram_mb = _validate_positive_int(raw.get("ram_mb", 16384), "ram_mb", minimum=512)
        gpu_class = _validate_choice(raw.get("gpu_class", "training"), "gpu_class", GPU_CLASSES)
        host_pref = (
            _reject_control(str(raw.get("host_pref", "auto")), "host_pref").strip() or "auto"
        )
        ttl_s = _validate_positive_int(
            raw.get("ttl_s", 7200), "ttl_s", minimum=60, maximum=24 * 3600
        )
        effective_lic = lic or "apache-2.0"
        return ForgeCartridgeSpec(
            tenant_id=tenant_id,
            cartridge_id=cartridge_id,
            expert_name=expert_name,
            spine_version=spine_version,
            dataset_s3_uri=dataset_s3_uri,
            eval_s3_uri=eval_s3_uri,
            lora_dataset_path=lora_dataset_path,
            repo_url=repo_url,
            zero_retention=zero_retention,
            s3_bucket=s3_bucket,
            s3_prefix=s3_prefix,
            skip_compression=skip_compression,
            existing_ptq2_prefix=existing_ptq2_prefix,
            s3_kms_key_id=s3_kms_key_id,
            slug=slug,
            repo_id=repo_id,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            max_seq_len=max_seq_len,
            lora_dtype=lora_dtype,
            target_lane=target_lane,
            compute_lane=compute_lane,
            instance_type=instance_type,
            estimated_cost_usd=cost,
            vram_mb=vram_mb,
            disk_gb=disk_gb,
            ram_mb=ram_mb,
            gpu_class=gpu_class,
            host_pref=host_pref,
            ttl_s=ttl_s,
            approval_id=aid,
            decision_card_id=cid,
            license_id=effective_lic,
            license_flags=lflags,
        )

    # KIND_DEPLOY
    slug = validate_slug(str(raw.get("slug") or ""))
    gguf_path = _validate_path(raw.get("gguf_path"), "gguf_path", required=True)
    assert gguf_path is not None
    repo_raw = raw.get("repo_id")
    repo_id = validate_repo_id(str(repo_raw)) if repo_raw else None
    lane = _validate_choice(raw.get("lane", "sovereign_local"), "lane", LICENSE_LANES)
    port = _validate_optional_port(raw.get("port"))
    comet_target = _validate_choice(raw.get("comet_target", "quadlet"), "comet_target", COMET_TARGETS)
    vram_mb = _validate_positive_int(raw.get("vram_mb", 8192), "vram_mb", minimum=256)
    disk_gb = _validate_nonneg_float(raw.get("disk_gb", 10.0), "disk_gb")
    if disk_gb <= 0.0:
        raise ForgeSpecError("disk_gb must be > 0")
    ram_mb = _validate_positive_int(raw.get("ram_mb", 8192), "ram_mb", minimum=512)
    gpu_class = _validate_choice(raw.get("gpu_class", "chat"), "gpu_class", GPU_CLASSES)
    host_pref = _reject_control(str(raw.get("host_pref", "auto")), "host_pref").strip() or "auto"
    ttl_s = _validate_positive_int(raw.get("ttl_s", 1800), "ttl_s", minimum=60, maximum=24 * 3600)
    expose_tunnel = bool(raw.get("expose_tunnel", lane == "hosted_maas"))
    return ForgeDeploySpec(
        slug=slug,
        gguf_path=gguf_path,
        repo_id=repo_id,
        lane=lane,
        port=port,
        mmproj_path=_validate_path(raw.get("mmproj_path"), "mmproj_path"),
        audio_proj_path=_validate_path(raw.get("audio_proj_path"), "audio_proj_path"),
        whisper_gguf_path=_validate_path(raw.get("whisper_gguf_path"), "whisper_gguf_path"),
        lora_path=_validate_path(raw.get("lora_path"), "lora_path"),
        register_router=bool(raw.get("register_router", True)),
        expose_tunnel=expose_tunnel,
        comet_target=comet_target,
        estimated_cost_usd=cost,
        vram_mb=vram_mb,
        disk_gb=disk_gb,
        ram_mb=ram_mb,
        gpu_class=gpu_class,
        host_pref=host_pref,
        ttl_s=ttl_s,
        dry_run=bool(raw.get("dry_run", False)),
        approval_id=aid,
        decision_card_id=cid,
        license_id=lic,
        license_flags=lflags,
    )


# ── approval payload & requirement helpers ──────────────────────────────────


def _sanitize_spec_for_approval(spec_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip ephemeral runtime keys (``_awrun``, ``_gpu_lease``, ``approval_id``)
    so the approval digest matches deterministically before and after signing."""
    skip = {"_awrun", "_gpu_lease", "approval_id", "decision_card_id"}
    return {
        k: v
        for k, v in spec_dict.items()
        if k not in skip and not str(k).startswith("_") and v is not None
    }


def build_approval_payload(
    kind: str,
    spec_dict: Dict[str, Any],
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Build ``(payload_text, sha256_digest)`` using ``awrun.approval``."""
    akind = approval_kind_for(kind)
    clean_spec = _sanitize_spec_for_approval(spec_dict)
    text = approval.payload(akind, [clean_spec], options=options)
    return text, approval.digest(text)


def requires_owner_approval(
    kind: str,
    spec: Union[ForgeJobSpec, Dict[str, Any]],
    *,
    options: Optional[Dict[str, Any]] = None,
) -> ApprovalRequirement:
    """Evaluate whether a forge job requires owner approval.

    Fail-closed rules:
    1. Any job with ``estimated_cost_usd > 0`` ALWAYS requires owner approval.
    2. Any job targeting ``compute_lane == "aws_burst"`` ALWAYS requires owner
       approval (even if an estimate was passed as 0).
    3. Any ``forge.deploy`` requesting a public ``hosted_maas`` ``a30.run``
       tunnel exposure requires owner approval (perimeter opening).
    """
    typed = spec if isinstance(spec, _FORGE_SPEC_TYPES) else validate_forge_spec(kind, spec)
    spec_dict = typed.to_dict()
    akind = approval_kind_for(kind)
    action = approval.action_for(akind)

    reasons = []
    if typed.estimated_cost_usd > 0.0:
        reasons.append(f"estimated compute cost ${typed.estimated_cost_usd:.2f} > $0")
    if getattr(typed, "compute_lane", "") == "aws_burst" or (
        kind == KIND_CARTRIDGE and getattr(typed, "compute_lane", "") != "local"
    ):
        reasons.append(
            f"cloud burst compute_lane={getattr(typed, 'compute_lane', 'aws_burst')} "
            "incurs AWS spend"
        )
    if kind == KIND_DEPLOY and getattr(typed, "expose_tunnel", False) and getattr(typed, "lane", "") == "hosted_maas":
        reasons.append("public https://<slug>.a30.run perimeter tunnel exposure")

    required = bool(reasons)
    _, digest = build_approval_payload(kind, spec_dict, options=options)
    return ApprovalRequirement(
        required=required,
        estimated_cost_usd=float(typed.estimated_cost_usd),
        action=action,
        approval_kind=akind,
        reason="; ".join(reasons) if reasons else "local $0 sovereign compute (no spend or public perimeter)",
        approval_id=typed.approval_id,
        decision_card_id=typed.decision_card_id,
        payload_digest=digest,
    )


# ── RunStore submission helper (non-invasive to awrun/store.py) ─────────────


def submit_forge_run(
    store: RunStore,
    kind: str,
    spec: Union[ForgeJobSpec, Dict[str, Any]],
    *,
    priority: int = 0,
    paths: Optional[list[str]] = None,
    gpu: Optional[Dict[str, Any]] = None,
    name: str = "",
    lineage: Optional[Dict[str, Any]] = None,
    limits: Optional[Dict[str, Any]] = None,
    egress: Optional[Dict[str, Any]] = None,
    placement_root: Optional[Path] = None,
) -> RunItem:
    """Validate and atomically enqueue a ``forge.*`` item in ``RunStore``.

    Uses the exact same atomic-write, id-minting, name/lineage/limits/egress/gpu
    validation and lifecycle emission path as ``RunStore.submit`` without
    requiring edits to ``awrun/store.py``.
    """
    typed = spec if isinstance(spec, _FORGE_SPEC_TYPES) else validate_forge_spec(kind, spec)
    spec_dict = typed.to_dict()

    budget = compute_placement_budget(
        vram_mb=typed.vram_mb,
        disk_gb=typed.disk_gb,
        ram_mb=typed.ram_mb,
        gpu_class=typed.gpu_class,
        host_pref=typed.host_pref,
        ttl_s=typed.ttl_s,
        placement_root=placement_root,
    )
    resolved_gpu = validate_gpu("render", gpu if gpu is not None else budget.to_gpu_request())
    resolved_limits = validate_limits(limits if limits is not None else budget.to_limits())
    clean_name = validate_name(name)
    clean_lineage = validate_lineage(lineage)
    clean_egress = validate_egress(egress)

    if clean_name and store.find_by_name(clean_name) is not None:
        raise ForgeSpecError(
            f"an open run is already named {clean_name!r}; cancel it before resubmitting"
        )

    spec_dict["placement_budget"] = budget.to_dict()
    approval_req = requires_owner_approval(kind, typed)
    spec_dict["approval_requirement"] = approval_req.to_dict()

    candidate = ""
    for _ in range(50):
        c = _new_id()
        if store._locate(c) is None:  # noqa: SLF001 - same package store primitive
            candidate = c
            break
    if not candidate:
        raise ForgeSpecError("could not mint an unused awrun id")

    item = RunItem(
        id=candidate,
        kind=kind,
        spec=spec_dict,
        priority=int(priority),
        status=STATUS_QUEUED,
        paths=list(paths or []),
        gpu=resolved_gpu,
        name=clean_name,
        lineage=clean_lineage,
        limits=resolved_limits,
        egress=clean_egress,
    )
    store._write(STATUS_QUEUED, item)  # noqa: SLF001 - atomic replace in queued/
    _emit_transition(item, "submit")
    return item
