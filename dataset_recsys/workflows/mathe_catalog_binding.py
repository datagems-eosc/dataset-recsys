"""Verify and publish the source datasets of the shared MathE catalog.

The binding also records where the MathE mirror database lives. That location
is read from MoMa, from the ``dg:DatabaseConnection`` node of the registered
relational dataset, every time a sync is accepted, so deployments do not have
to configure the database host, port or name.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import UUID

from pydantic import BaseModel, ValidationError, model_validator

from dataset_recsys.errors import ServiceError
from dataset_recsys.ingestion.moma_dataset import MomaDataset
from dataset_recsys.storage.mathe_mirror_client import (
    MirrorLocation,
    env_override_active,
    mathe_mirror_location,
    set_active_mirror_location,
)
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.utils.mathe_syncer import MathE_Syncer
from dataset_recsys.workflows.mathe_document_mount import mounted_document_directory
from dataset_recsys.workflows.mathe_sync_pipeline import (
    run_full_mathe_pipeline,
    run_incremental_mathe_pipeline,
)

logger = logging.getLogger(__name__)
_sync_lock = Lock()

# Tables the recommender reads; the relational dataset must list both.
REQUIRED_MIRROR_TABLES = ("platform_materials", "platform__sna__questions")
_POSTGRES_SCHEMES = {"postgresql", "postgres"}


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
    # Mirror database location read from MoMa. None only for a binding stored
    # before locations came from MoMa; the next sync fills it in.
    location: MirrorLocation | None = None
    # The stored binding seen when this one was prepared, used to detect a
    # concurrent change before the sync worker writes.
    observed: Any = field(default=None, compare=False, repr=False)
    # True when no usable binding existed for these sources (first registration
    # or re-registration over a stale binding): published only after a rebuild.
    registering: bool = field(default=False, compare=False)

    archive: str | None = None

    def to_stored(self) -> dict[str, Any]:
        stored: dict[str, Any] = {
            **self.sources.model_dump(mode="json"),
            "source_key": self.source_key,
        }
        if self.location is not None:
            stored["mirror"] = self.location.as_dict()
        if self.archive is not None:
            stored["archive"] = self.archive
        return stored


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


def _binding_source_key(document_root: Path, location: MirrorLocation) -> str:
    parts = (
        str(document_root.resolve()),
        location.host,
        location.port,
        location.dbname,
        location.schema,
    )
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _legacy_source_key(document_root: Path) -> str:
    """Key of bindings stored when the location came only from the environment."""
    parts = (
        str(document_root.resolve()),
        os.getenv("DATAGEMS_POSTGRES_HOST", "localhost"),
        os.getenv("DATAGEMS_POSTGRES_PORT", "5432"),
        os.getenv("DB_DS_NAME", "postgres"),
        os.getenv("DATAGEMS_POSTGRES_SCHEMA", "public"),
    )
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


def database_location_from_graph(nodes: list[dict]) -> MirrorLocation | None:
    """Read the mirror location from a MoMa relational dataset graph.

    The host, port and database come from the ``dg:DatabaseConnection`` node's
    ``contentUrl`` (``postgresql://host:port/dbname``). The schema comes from the
    table nodes, whose ``contentUrl`` is ``dbname.schema.table``. Returns None
    when the graph has no single, well-formed connection, or does not list every
    required table in one schema of that database.
    """
    urls = {
        node["properties"].get("contentUrl")
        for node in nodes
        if "dg:DatabaseConnection" in node["labels"]
    }
    if len(urls) != 1:
        return None
    url = urls.pop()
    if not isinstance(url, str):
        return None
    parts = urlsplit(url.strip())
    try:
        port = parts.port
    except ValueError:
        return None
    dbname = unquote(parts.path).lstrip("/")
    if (
        parts.scheme not in _POSTGRES_SCHEMES
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not dbname
        or "/" in dbname
    ):
        return None

    tables_by_schema: dict[str, set[str]] = {}
    for node in nodes:
        ref = node["properties"].get("contentUrl")
        if "cr:FileObject" not in node["labels"] or not isinstance(ref, str):
            continue
        ref_parts = ref.split(".")
        if len(ref_parts) == 3 and ref_parts[0] == dbname:
            tables_by_schema.setdefault(ref_parts[1], set()).add(ref_parts[2])
    schemas = [
        schema
        for schema, tables in tables_by_schema.items()
        if set(REQUIRED_MIRROR_TABLES) <= tables
    ]
    if len(schemas) != 1:
        return None

    return MirrorLocation(
        host=parts.hostname,
        port=str(port or 5432),
        dbname=dbname,
        schema=schemas[0],
    )


def _verify_sources(
    sources: MatheDatasetSources, document_root: Path | None, token: str
) -> tuple[MirrorLocation, str | None]:
    """Check both datasets against MoMa and return the mirror location and mounted archive."""
    moma = MomaDataset(user_token=token)
    document_id = str(sources.document_dataset_id)
    documents = moma.get_dataset_graph(document_id)
    root = next(node for node in documents if node["id"] == document_id and "sc:Dataset" in node["labels"])
    archive = root["properties"].get("archivedAt")

    relational = moma.get_dataset_graph(str(sources.relational_dataset_id))
    location = database_location_from_graph(relational)
    use_mount = bool(os.getenv("MATHE_STORAGE_MOUNT"))
    if (
        not isinstance(archive, str)
        or location is None
        or (not use_mount and not _archive_matches(archive, document_directory(document_root, None)))
    ):
        raise ServiceError(
            422, "INVALID_REQUEST", "The MoMa datasets do not match the MathE source locations.", "user"
        )
    return location, archive if use_mount else None


def _parse_binding(raw: Any, document_root: Path | None, *, allow_legacy: bool) -> MatheCatalogBinding:
    """Validate a stored binding; raises ServiceError(503) when it is unusable."""
    try:
        sources = MatheDatasetSources.model_validate(raw)
        source_key = raw["source_key"]
        archive = raw.get("archive")
        if archive is not None and not isinstance(archive, str):
            raise TypeError
        directory = document_directory(document_root, archive)
        mirror = raw.get("mirror")
        location = None if mirror is None else MirrorLocation(**mirror)
    except (AttributeError, KeyError, TypeError, ValidationError, ServiceError):
        raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog source binding is invalid.")

    if location is not None:
        if source_key != _binding_source_key(directory, location):
            raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog source binding is invalid.")
        return MatheCatalogBinding(sources, source_key, location, observed=raw, archive=archive)

    # Stored before the location came from MoMa.
    if allow_legacy:
        return MatheCatalogBinding(sources, source_key, None, observed=raw, archive=archive)
    if env_override_active() and source_key == _legacy_source_key(directory):
        return MatheCatalogBinding(sources, source_key, mathe_mirror_location(), observed=raw, archive=archive)
    raise ServiceError(
        503,
        "SERVICE_UNAVAILABLE",
        "The MathE catalog binding has no database location; run /dataset-recsys/mathe/sync to read it from MoMa.",
    )


def read_mathe_catalog_sources(
    qdrant: QdrantStorageClient, document_root: Path | None
) -> MatheCatalogBinding | None:
    """Read the binding for the active collection and configured sources.

    The binding's MoMa location becomes the mirror location of this process.
    """
    raw = qdrant.get_mathe_source_binding()
    if raw is None:
        return None
    binding = _parse_binding(raw, document_root, allow_legacy=False)
    if raw.get("mirror") is not None:
        set_active_mirror_location(binding.location)
    return binding


def prepare_mathe_sync(
    qdrant: QdrantStorageClient,
    document_root: Path | None,
    sources: MatheDatasetSources | None,
    token: str,
) -> MatheCatalogBinding:
    """Validate registration and read the mirror location before accepting a sync."""
    raw = qdrant.get_mathe_source_binding()
    current = None
    if raw is not None:
        try:
            current = _parse_binding(raw, document_root, allow_legacy=True)
        except ServiceError:
            if sources is None or os.getenv("MATHE_STORAGE_MOUNT"):
                raise
            # The stored binding no longer matches the configured source locations
            # (e.g. MATHE_PATH moved). An admin may re-register by supplying the
            # sources again; they are re-verified against MoMa below.
            logger.warning("Re-registering MathE sources over a stale catalog binding")
    if current is None and sources is None:
        raise ServiceError(
            409, "MATHE_CATALOG_UNBOUND", "Register the MathE source datasets with a full rebuild.", "user"
        )
    if current is not None and sources is not None and current.sources != sources:
        raise ServiceError(
            409, "MATHE_CATALOG_SOURCE_CONFLICT", "The MathE index is already bound to different datasets.", "user"
        )

    chosen = current.sources if current is not None else sources
    # Re-read on every sync so a moved database is picked up from MoMa.
    location, archive = _verify_sources(chosen, document_root, token)
    directory = document_directory(document_root, archive)
    if current is not None and directory.resolve() != document_directory(document_root, current.archive).resolve():
        raise ServiceError(
            409, "MATHE_CATALOG_SOURCE_CONFLICT",
            "The MoMa archive points to a different MathE document directory.", "user",
        )
    return MatheCatalogBinding(
        chosen,
        _binding_source_key(directory, location),
        location,
        observed=raw,
        registering=current is None,
        archive=archive,
    )


def run_bound_mathe_sync(
    syncer: MathE_Syncer,
    qdrant: QdrantStorageClient,
    document_root: Path | None,
    binding: MatheCatalogBinding,
    *,
    full: bool,
) -> None:
    """Serialize writes in the sync worker and publish the binding when it changes.

    A new registration is published only after a successful rebuild. For an
    existing registration, a new MoMa location (or one missing from an older
    binding) is published before the sync, so the sync and the API use it.
    """
    if not _sync_lock.acquire(blocking=False):
        logger.info("A MathE catalog sync is already running")
        return
    try:
        if binding.location is None or binding.source_key != _binding_source_key(
            document_directory(document_root, binding.archive), binding.location
        ):
            logger.error("MathE source locations changed before the scheduled sync")
            return
        stored = qdrant.get_mathe_source_binding()
        if stored != binding.observed:
            logger.error("MathE catalog binding changed before the scheduled sync")
            return
        if binding.registering and not full:
            logger.error("MathE sources can only be registered by a full rebuild")
            return

        set_active_mirror_location(binding.location)
        desired = binding.to_stored()

        if binding.registering:
            result = run_full_mathe_pipeline(
                syncer, qdrant_client=qdrant, require_video_registry=True
            )
            if result["status"] == "completed":
                try:
                    if binding.source_key != _binding_source_key(document_directory(document_root, binding.archive), binding.location):
                        raise RuntimeError("MathE source locations changed during the rebuild")
                    qdrant.publish_mathe_source_binding(desired)
                except Exception:
                    syncer.save_sync_status({**syncer.get_sync_status(), "sync_status": "failed"})
                    logger.exception("Could not publish the MathE catalog binding")
                    raise
            return

        if stored != desired:
            qdrant.publish_mathe_source_binding(desired)
            logger.info(
                "Updated the MathE mirror location from MoMa: %s:%s/%s (schema %s)",
                binding.location.host,
                binding.location.port,
                binding.location.dbname,
                binding.location.schema,
            )
        if full:
            run_full_mathe_pipeline(syncer, qdrant_client=qdrant, require_video_registry=False)
        else:
            run_incremental_mathe_pipeline(syncer, qdrant_client=qdrant)
    finally:
        _sync_lock.release()
