"""Verify and publish the source datasets of the shared MathE catalog."""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from threading import Lock
from urllib.parse import unquote, urlsplit
from uuid import UUID

from pydantic import BaseModel, ValidationError, model_validator

from dataset_recsys.workflows.mathe_document_mount import mounted_document_directory
from dataset_recsys.errors import ServiceError
from dataset_recsys.ingestion.moma_dataset import MomaDataset
from dataset_recsys.storage.mathe_mirror_client import mathe_mirror_location
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.utils.mathe_syncer import MathE_Syncer
from dataset_recsys.workflows.mathe_sync_pipeline import (
    run_full_mathe_pipeline,
    run_incremental_mathe_pipeline,
)

logger = logging.getLogger(__name__)
_sync_lock = Lock()


class MatheDatasetSources(BaseModel):
    document_dataset_id: UUID
    relational_dataset_id: UUID

    @model_validator(mode="after")
    def distinct_sources(self) -> "MatheDatasetSources":
        if self.document_dataset_id == self.relational_dataset_id:
            raise ValueError("The document and relational datasets must be distinct.")
        return self

    def browse_ids(self, *, videos_only: bool) -> set[str]:
        dataset_ids = {str(self.relational_dataset_id)}
        if not videos_only:
            dataset_ids.add(str(self.document_dataset_id))
        return dataset_ids


@dataclass(frozen=True)
class MatheCatalogBinding:
    sources: MatheDatasetSources
    source_key: str
    archive: str | None = None


def document_directory(legacy: Path | None, archive: str | None) -> Path:
    mount = os.getenv("MATHE_STORAGE_MOUNT")
    if mount and archive is not None:
        return mounted_document_directory(Path(mount), archive)
    if legacy is not None:
        if mount:
            try:
                allowed = Path(mount)
                path = legacy.resolve(strict=True)
                if (not allowed.is_absolute() or not path.is_dir()
                        or allowed.resolve(strict=True) not in path.parents):
                    raise ValueError
            except (OSError, RuntimeError, ValueError):
                raise ServiceError(503, "SERVICE_UNAVAILABLE", "The legacy document location is outside the configured mount.") from None
        return legacy
    raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE document location requires registration.")


def _binding_source_key(document_root: Path) -> str:
    parts = (str(document_root.resolve()), *mathe_mirror_location())
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _archive_matches(archive: str, document_root: Path) -> bool:
    """Compare MoMa's S3 bucket and key with the corresponding mounted path."""
    location = urlsplit(archive)
    if location.query or location.fragment:
        return False
    root = document_root.resolve()
    if not location.scheme and not location.netloc and location.path.startswith("/"):
        return PurePosixPath(unquote(location.path)) == PurePosixPath(root)
    if location.scheme != "s3" or not location.netloc or "@" in location.netloc:
        return False
    parts = PurePosixPath(location.netloc, unquote(location.path).lstrip("/")).parts
    return ".." not in parts and len(parts) >= 2 and root.parts[-len(parts):] == parts


def _verify_sources(sources: MatheDatasetSources, document_root: Path | None, token: str) -> str | None:
    moma = MomaDataset(user_token=token)
    document_id = str(sources.document_dataset_id)
    documents = moma.get_dataset_graph(document_id)
    root = next(node for node in documents if node["id"] == document_id and "sc:Dataset" in node["labels"])
    archive = root["properties"].get("archivedAt")

    relational = moma.get_dataset_graph(str(sources.relational_dataset_id))
    _, _, database, schema = mathe_mirror_location()
    required_refs = {
        f"{database}.{schema}.{table}"
        for table in ("platform_materials", "platform__sna__questions")
    }
    file_refs = {
        ref
        for node in relational
        if "cr:FileObject" in node["labels"]
        and isinstance(ref := node["properties"].get("contentUrl"), str)
    }
    if (
        not isinstance(archive, str)
        or (not os.getenv("MATHE_STORAGE_MOUNT") and not _archive_matches(archive, document_directory(document_root, None)))
        or not any("RelationalDatabase" in node["labels"] for node in relational)
        or not required_refs.issubset(file_refs)
    ):
        raise ServiceError(
            422, "INVALID_REQUEST", "The MoMa datasets do not match the MathE source locations.", "user"
        )
    return archive if os.getenv("MATHE_STORAGE_MOUNT") else None


def read_mathe_catalog_sources(
    qdrant: QdrantStorageClient, document_root: Path | None
) -> MatheCatalogBinding | None:
    """Read the binding for the active collection and configured sources."""
    binding = qdrant.get_mathe_source_binding()
    if binding is None:
        return None
    try:
        archive = binding.get("archive")
        source_key = _binding_source_key(document_directory(document_root, archive))
        if binding["source_key"] == source_key:
            return MatheCatalogBinding(MatheDatasetSources.model_validate(binding), source_key, archive)
    except (AttributeError, KeyError, TypeError, ValidationError, ServiceError):
        pass
    raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog source binding is invalid.")


def prepare_mathe_sync(
    qdrant: QdrantStorageClient,
    document_root: Path | None,
    sources: MatheDatasetSources | None,
    token: str,
) -> MatheCatalogBinding:
    """Validate registration before accepting a rebuild or incremental sync."""
    try:
        current = read_mathe_catalog_sources(qdrant, document_root)
    except ServiceError:
        if sources is None:
            raise
        # The stored binding no longer matches the configured source locations
        # (e.g. MATHE_PATH or the mirror database moved). An admin may re-register
        # by supplying the sources again; they are re-verified against MoMa below.
        logger.warning("Re-registering MathE sources over a stale catalog binding")
        current = None
    if sources is not None and os.getenv("MATHE_STORAGE_MOUNT"):
        stored = qdrant.get_mathe_source_binding()
        try:
            stored_sources = MatheDatasetSources.model_validate(stored) if stored is not None else None
        except ValidationError:
            raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog source binding is invalid.") from None
        if stored_sources is not None and stored_sources != sources:
            raise ServiceError(409, "MATHE_CATALOG_SOURCE_CONFLICT", "The catalog is bound to different datasets.", "user")
        archive = _verify_sources(sources, document_root, token)
        key = _binding_source_key(document_directory(document_root, archive))
        if stored is not None and stored.get("source_key") != key:
            raise ServiceError(409, "MATHE_CATALOG_SOURCE_CONFLICT", "The verified location differs from the bound location.", "user")
        return MatheCatalogBinding(sources, key, archive)
    if current is None:
        if sources is None:
            raise ServiceError(
                409, "MATHE_CATALOG_UNBOUND", "Register the MathE source datasets with a full rebuild.", "user"
            )
        source_key = _binding_source_key(document_directory(document_root, None))
        _verify_sources(sources, document_root, token)
        return MatheCatalogBinding(sources, source_key)
    if sources is not None and current.sources != sources:
        raise ServiceError(
            409, "MATHE_CATALOG_SOURCE_CONFLICT", "The MathE index is already bound to different datasets.", "user"
        )
    return current


def run_bound_mathe_sync(
    syncer: MathE_Syncer,
    qdrant: QdrantStorageClient,
    document_root: Path | None,
    binding: MatheCatalogBinding,
    *,
    full: bool,
) -> None:
    """Serialize writes in the sync worker and publish a binding after a rebuild."""
    if not _sync_lock.acquire(blocking=False):
        logger.info("A MathE catalog sync is already running")
        return
    try:
        if binding.source_key != _binding_source_key(document_directory(document_root, binding.archive)):
            logger.error("MathE source locations changed before the scheduled sync")
            return
        try:
            current = read_mathe_catalog_sources(qdrant, document_directory(document_root, binding.archive))
        except ServiceError:
            if not full or binding.archive is not None:
                raise
            current = None  # stale binding being replaced by a verified re-registration
        upgrading = full and binding.archive is not None and current is not None and current.archive is None and (
            current.sources == binding.sources and current.source_key == binding.source_key
        )
        if not upgrading and current != binding and (current is not None or not full):
            logger.error("MathE catalog binding changed before the scheduled sync")
            return
        if not full:
            run_incremental_mathe_pipeline(syncer, qdrant_client=qdrant)
            return
        result = run_full_mathe_pipeline(
            syncer, qdrant_client=qdrant, require_video_registry=current is None
        )
        if (current is None or upgrading) and result["status"] == "completed":
            try:
                if binding.source_key != _binding_source_key(document_directory(document_root, binding.archive)):
                    raise RuntimeError("MathE source locations changed during the rebuild")
                qdrant.publish_mathe_source_binding(
                    {**binding.sources.model_dump(mode="json"), "source_key": binding.source_key,
                     **({"archive": binding.archive} if binding.archive is not None else {})}
                )
            except Exception:
                syncer.save_sync_status({**syncer.get_sync_status(), "sync_status": "failed"})
                logger.exception("Could not publish the MathE catalog binding")
                raise
    finally:
        _sync_lock.release()
