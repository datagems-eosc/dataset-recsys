from __future__ import annotations

import logging
import os
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, TypedDict

from dataset_recsys.mathe_recommenders.constants import MatheApplication
from dataset_recsys.mathe_recommenders.precomputed_rankings import (
    precomputed_rankings_enabled,
    refresh_question_rankings,
)
from dataset_recsys.storage.mathe_mirror_client import MatheMirrorClient
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.retrieval import rank_similar_entities
from dataset_recsys.utils.mathe_syncer import MathE_Syncer
from dataset_recsys.embeddings import encode_texts
import numpy as np

logger = logging.getLogger(__name__)

# The mixed "mathe" namespace (legacy processing IDs such as "6.pdf") is
# retired: nothing reads it, and it is no longer published. A full rebuild
# deletes what an earlier version stored there.
# TRANSITIONAL: remove this constant and its delete call in
# run_full_mathe_pipeline after every deployed index has been rebuilt once.
RETIRED_LEGACY_APPLICATION = "mathe"
MATHE_SPLIT_APPLICATIONS = (
    MatheApplication.DOCUMENTS,
    MatheApplication.VIDEOS,
)
DEFAULT_MATHE_EMBEDDING_MODEL = os.getenv(
    "MATHE_EMBEDDING_MODEL",
    "BAAI/bge-m3",
)

DOCUMENT_EXTENSIONS = (".pdf", ".docx", ".pptx")
VIDEO_EXTENSIONS = (".txt",)

class CompletedMaterial(TypedDict):
    """Completed sync entry used to build the MathE indexes."""
    sync_entry_id: str
    platform_material_id: str | None  # None only for legacy unresolved rows
    type: str
    text: str


def _get_completed_materials(
    syncer: MathE_Syncer,
) -> list[CompletedMaterial]:
    """Load normalized completed OCR and transcript materials."""
    materials: list[CompletedMaterial] = []

    try:
        rows = syncer.get_completed_materials()
        for row in rows:
            sync_entry_id = str(row["id"] or "").strip()
            material_type = str(row["type"]).strip().lower()
            platform_material_id = (
                str(row["platform_material_id"] or "").strip() or None
            )
            ocr_text = str(row["claude_ocr_text"]).strip()

            if not sync_entry_id or not ocr_text:
                continue

            materials.append(
                CompletedMaterial(
                    sync_entry_id=sync_entry_id,
                    platform_material_id=platform_material_id,
                    type=material_type,
                    text=ocr_text,
                )
            )

    except Exception:
        logger.exception("Failed to load completed materials from SQLite database.")
        raise
        
    return materials

def _resolve_application(sync_entry_id: str, material_type: str) -> MatheApplication | None:
    sync_id_lower = sync_entry_id.lower()
    mat_type_lower = material_type.lower()
    if sync_id_lower.endswith(VIDEO_EXTENSIONS) or mat_type_lower == "video":
        return MatheApplication.VIDEOS
    elif sync_id_lower.endswith(DOCUMENT_EXTENSIONS) or mat_type_lower == "document":
        return MatheApplication.DOCUMENTS
    return None

def _source_key(material: CompletedMaterial) -> tuple[str, str]:
    """Identify the processed source (document file or video) of a material.

    MathE materials that point to the same YouTube video share one catalog
    entry, so they share this key, their text and their embedding.
    """
    return (material.get("type", "").lower(), material["sync_entry_id"])


def _build_collection_indices(
    materials: list[CompletedMaterial],
) -> dict[MatheApplication, dict[str, int]]:
    """Map each permanent split-collection ID to its shared embedding row.

    Video entries (*.txt) are routed to MatheApplication.VIDEOS.
    Document entries (*.pdf, *.docx, *.pptx) are routed to MatheApplication.DOCUMENTS.
    """
    collection_indices: dict[MatheApplication, dict[str, int]] = {
        application: {} for application in MATHE_SPLIT_APPLICATIONS
    }

    for index, material in enumerate(materials):
        platform_material_id = material.get("platform_material_id")
        if not platform_material_id:
            logger.warning(
                "Skipping %s from split MathE indexes because platform_material_id is missing",
                material["sync_entry_id"],
            )
            continue

        sync_entry_id = material["sync_entry_id"].lower()
        material_type = material.get("type", "").lower()

        # Route by extension first, falling back to material type
        if sync_entry_id.endswith(VIDEO_EXTENSIONS) or material_type == "video":
            application = MatheApplication.VIDEOS
        elif (
            sync_entry_id.endswith(DOCUMENT_EXTENSIONS) or material_type == "document"
        ):
            application = MatheApplication.DOCUMENTS
        else:
            logger.warning(
                "Skipping material %s due to unrecognized extension and type '%s'",
                material["sync_entry_id"],
                material_type,
            )
            continue

        if platform_material_id in collection_indices[application]:
            logger.warning(
                "Duplicate MathE platform material %s in %s; keeping the last completed row",
                platform_material_id,
                application,
            )
        collection_indices[application][platform_material_id] = index

    return collection_indices


def _replace_embedding_and_recommendation_collection(
    application: MatheApplication,
    entity_indices: dict[str, int],
    materials: list[CompletedMaterial],
    embeddings: np.ndarray,
    qdrant_client: QdrantStorageClient,
    run_id: str,
) -> dict[str, int]:
    """Replace one Qdrant collection without crossing content types."""
    entity_ids = list(entity_indices)
    if not entity_ids:
        qdrant_client.delete_application(application, collection_name=qdrant_client.COLLECTION_MATHE)
        qdrant_client.store_recommendations(application, {}, collection_name=qdrant_client.COLLECTION_MATHE)
        return {
            "processed_materials": 0,
            "embeddings_stored": 0,
            "qdrant_records_updated": 0,
        }

    indices = list(entity_indices.values())
    collection_embeddings = embeddings[indices]
    embedding_inputs = [materials[index]["text"] for index in indices]
    embeddings_stored = qdrant_client.store_embeddings(
        application=application,
        dataset_ids=entity_ids,
        embeddings=collection_embeddings,
        embedding_inputs=embedding_inputs,
        embedding_model=DEFAULT_MATHE_EMBEDDING_MODEL,
        collection_name=qdrant_client.COLLECTION_MATHE,
        run_id=run_id,
        # A full rebuild is authoritative: drop this application's materials
        # that are no longer in the catalog.
        replace=True,
    )
    # Materials that share a video have identical embeddings; they are not
    # recommended as each other's neighbours.
    recommendations = rank_similar_entities(
        entity_ids,
        collection_embeddings,
        groups=[_source_key(materials[index]) for index in indices],
    )
    qdrant_records_updated = qdrant_client.store_recommendations(
        application=application,
        data=recommendations,
        collection_name=qdrant_client.COLLECTION_MATHE
    )
    return {
        "processed_materials": len(entity_ids),
        "embeddings_stored": embeddings_stored,
        "qdrant_records_updated": qdrant_records_updated,
    }


def _build_qdrant_client():
    return QdrantStorageClient()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _progress_bar(current: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[" + "-" * width + "] 0/0 0%"

    filled = round(width * current / total)
    percent = round(100 * current / total)
    return f"[{'#' * filled}{'-' * (width - filled)}] {current}/{total} {percent}%"


def _save_sync_status(syncer: MathE_Syncer, **updates: Any) -> dict[str, Any]:
    current_status = {}
    if hasattr(syncer, "get_sync_status"):
        try:
            current_status = syncer.get_sync_status()
        except Exception:
            logger.exception("Could not read MathE sync status")

    current_status.update(updates)

    if hasattr(syncer, "save_sync_status"):
        syncer.save_sync_status(current_status)

    return current_status


def _refresh_precomputed_rankings(
    syncer: MathE_Syncer, qdrant: QdrantStorageClient, started_at: str
) -> None:
    if not precomputed_rankings_enabled():
        _save_sync_status(syncer, ranking_refresh={"status": "disabled"})
        return
    refresh_started = _utc_now()
    _save_sync_status(syncer, ranking_refresh={"status": "running", "started_at": refresh_started})
    try:
        with closing(MatheMirrorClient()) as mirror:
            count = refresh_question_rankings(
                mirror,
                qdrant,
                syncer.get_sync_status,
                sync_generation=started_at,
                heartbeat=lambda: _save_sync_status(syncer, last_sync_heartbeat_at=_utc_now()),
            )
        _save_sync_status(syncer, ranking_refresh={
            "status": "completed", "started_at": refresh_started,
            "completed_at": _utc_now(), "question_count": count,
        })
    except Exception:
        # Material writes have already succeeded. Requests for this generation
        # can use live scoring until the ranking snapshot is refreshed.
        logger.exception("Could not refresh precomputed MathE question rankings")
        _save_sync_status(syncer, ranking_refresh={
            "status": "failed", "started_at": refresh_started, "completed_at": _utc_now(),
        })


def run_full_mathe_pipeline(
    syncer: MathE_Syncer,
    *,
    qdrant_client: QdrantStorageClient | None = None,
    require_video_registry: bool = False,
) -> dict:
    """Full catalog rebuild pipeline from scratch (reprocesses and re-embeds everything)."""
    if getattr(syncer, "is_running", False):
        logger.warning("MathE refresh pipeline is already running")
        return {
            "status": "already_running",
            "processed_materials": 0,
            "embeddings_created": 0,
            "qdrant_records_updated": 0,
            "reason": "A MathE refresh pipeline is already running.",
        }

    syncer.is_running = True
    try:
        logger.info("Starting MathE full refresh pipeline")
        started_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="running",
            last_sync_started_at=started_at,
            last_sync_heartbeat_at=started_at,
            last_sync_completed_at=None,
            embeddings_created=0,
        )

        syncer.require_source_directories()
        requeued = syncer.requeue_documents_for_reprocessing()
        logger.info("Requeued %d documents for OCR re-run", requeued)

        logger.info("Reconciling MathE document and video sources")
        if require_video_registry:
            syncer.reconcile_sources(require_video_registry=True)
        else:
            syncer.reconcile_sources()
        _save_sync_status(syncer, last_sync_heartbeat_at=_utc_now())

        logger.info("Processing pending MathE documents and videos")
        syncer.process_pending_materials()
        _save_sync_status(syncer, last_sync_heartbeat_at=_utc_now())
        logger.info("MathE sync and OCR complete, loading data for recommendation refresh")

        materials = _get_completed_materials(syncer)
        logger.info("Loaded %d completed materials from SQLite", len(materials))

        qdrant_client = qdrant_client or _build_qdrant_client()
        embeddings_created = 0
        embeddings = np.empty((0, 0), dtype=float)

        if materials:
            # Encode each processed source once; materials that share a video
            # reuse its embedding.
            source_positions: dict[tuple[str, str], int] = {}
            texts = []
            material_positions = []
            for material in materials:
                key = _source_key(material)
                if key not in source_positions:
                    source_positions[key] = len(texts)
                    texts.append(material["text"])
                material_positions.append(source_positions[key])
            logger.info(
                "Generating MathE OCR text embeddings for %d sources "
                "(%d materials)",
                len(texts),
                len(materials),
            )

            batch_size = 16
            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                batch_number = i // batch_size + 1
                print(f"Encoding batch {batch_number} with {len(batch)} materials...")
                batch_encodings = encode_texts(
                    batch,
                    model_name=DEFAULT_MATHE_EMBEDDING_MODEL,
                )
                all_embeddings.append(batch_encodings)
                embeddings_created += len(batch_encodings)
                _save_sync_status(
                    syncer,
                    embeddings_created=embeddings_created,
                    last_sync_heartbeat_at=_utc_now(),
                )
                print(
                    f"Embedding progress "
                    f"{_progress_bar(embeddings_created, len(texts))}"
                )
                logger.info(
                    "MathE embedding progress %s batch=%s",
                    _progress_bar(embeddings_created, len(texts)),
                    batch_number,
                )

            embeddings = np.vstack(all_embeddings)[material_positions]
        else:
            # A successful empty catalog is authoritative. Publish empty
            # collections so removed materials cannot remain recommendable.
            logger.info("MathE catalog has no completed recommendation materials")
            embeddings = np.empty((0, 0), dtype=float)

        collection_indices = _build_collection_indices(materials)
        retired_legacy_entries = qdrant_client.delete_entities_not_in(
            RETIRED_LEGACY_APPLICATION,
            [],
            collection_name=qdrant_client.COLLECTION_MATHE,
        )
        if retired_legacy_entries:
            logger.info(
                "Deleted %d entries of the retired legacy MathE namespace",
                retired_legacy_entries,
            )
        collection_summaries = {}
        for application, entity_indices in collection_indices.items():
            logger.info(
                "Refreshing MathE embedding and Qdrant collection %s with %d materials",
                application,
                len(entity_indices),
            )
            collection_summaries[str(application)] = (
                _replace_embedding_and_recommendation_collection(
                    application=application,
                    entity_indices=entity_indices,
                    materials=materials,
                    embeddings=embeddings,
                    qdrant_client=qdrant_client,
                    run_id=started_at,
                )
            )

        qdrant_records_updated = sum(
            collection["qdrant_records_updated"]
            for collection in collection_summaries.values()
        )
        _refresh_precomputed_rankings(syncer, qdrant_client, started_at)
        completed_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="completed",
            last_sync_heartbeat_at=completed_at,
            last_sync_completed_at=completed_at,
            embeddings_created=embeddings_created,
        )

        summary = {
            "status": "completed",
            "processed_materials": len(materials),
            "embeddings_created": embeddings_created,
            "qdrant_records_updated": qdrant_records_updated,
            "collections": collection_summaries,
        }
        logger.info("Finished full MathE catalog rebuild pipeline: %s", summary)
        return summary
    except Exception:
        failed_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="failed",
            last_sync_heartbeat_at=failed_at,
            last_sync_completed_at=failed_at,
        )
        logger.exception("MathE full catalog rebuild pipeline failed")
        raise
    finally:
        syncer.is_running = False


def run_incremental_mathe_pipeline(
    syncer: MathE_Syncer, *, qdrant_client: QdrantStorageClient | None = None
) -> dict:
    """Incremental sync of the split MathE document and video collections.

    Compared with what is stored in Qdrant, the completed catalog entries are
    handled as follows:

    - new material: embedded, given its full ranking of the other materials
      of its content kind, and inserted into each of their lists, as a full
      rebuild would store it;
    - material no longer in the catalog: deleted, together with every
      reference to it;
    - material already stored: left as it is, without re-embedding.

    A stored material is not embedded again when its text changes; that needs
    a full rebuild.
    """
    if getattr(syncer, "is_running", False):
        logger.warning("MathE refresh pipeline is already running")
        return {
            "status": "already_running",
            "processed_materials": 0,
            "embeddings_created": 0,
            "qdrant_records_updated": 0,
            "reason": "A MathE refresh pipeline is already running.",
        }

    syncer.is_running = True
    try:
        logger.info("Starting MathE online refresh pipeline")
        started_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="running",
            last_sync_started_at=started_at,
            last_sync_heartbeat_at=started_at,
            last_sync_completed_at=None,
            embeddings_created=0,
        )

        syncer.require_source_directories()

        logger.info("Reconciling MathE document and video sources")
        syncer.reconcile_sources()
        _save_sync_status(syncer, last_sync_heartbeat_at=_utc_now())

        logger.info("Processing pending MathE documents and videos")
        syncer.process_pending_materials()
        _save_sync_status(syncer, last_sync_heartbeat_at=_utc_now())
        logger.info("MathE sync and OCR complete, loading data for recommendation refresh")

        materials = _get_completed_materials(syncer)
        logger.info("Loaded %d completed materials from SQLite", len(materials))

        qdrant_client = qdrant_client or _build_qdrant_client()
        collection = qdrant_client.COLLECTION_MATHE

        # The completed catalog entries are authoritative for the split
        # collections, as in the full rebuild. Group them by content kind.
        catalog: dict[MatheApplication, dict[str, CompletedMaterial]] = {
            application: {} for application in MATHE_SPLIT_APPLICATIONS
        }
        for material in materials:
            pid = material.get("platform_material_id")
            if not pid:
                continue
            app = _resolve_application(material["sync_entry_id"], material["type"])
            if not app:
                continue
            catalog[app][pid] = material

        embeddings_created = 0
        processed_count = 0
        removed_count = 0

        for app, current in catalog.items():
            stored_ids = set(qdrant_client.list_entities(app, collection))

            # 1. Materials that left the catalog: delete them and every
            #    reference to them in other materials' recommendation lists.
            removed_ids = sorted(stored_ids - set(current))
            for pid in removed_ids:
                qdrant_client.remove_dataset(app, pid, collection_name=collection)
                removed_count += 1
                logger.info("Removed material %s from %s: no longer in the catalog", pid, app)

            new_ids = [pid for pid in current if pid not in stored_ids]
            logger.info(
                "Incremental sync for %s: %d new, %d removed, %d total completed",
                app,
                len(new_ids),
                len(removed_ids),
                len(current),
            )

            # Materials that share a video are not each other's neighbours.
            pids_by_source: dict[tuple[str, str], set[str]] = {}
            for pid, material in current.items():
                pids_by_source.setdefault(_source_key(material), set()).add(pid)
            vectors_by_source: dict[tuple[str, str], Any] = {}

            # 2. Embed new materials and link them to their neighbours.
            for pid in new_ids:
                material = current[pid]
                source_key = _source_key(material)
                vector = vectors_by_source.get(source_key)
                if vector is None:
                    encodings = encode_texts([material["text"]], model_name=DEFAULT_MATHE_EMBEDDING_MODEL)
                    vector = encodings[0]
                    vectors_by_source[source_key] = vector
                    embeddings_created += 1
                same_source_pids = pids_by_source[source_key]

                qdrant_client.store_embeddings(
                    application=app,
                    dataset_ids=[pid],
                    embeddings=[vector],
                    embedding_inputs=[material["text"]],
                    embedding_model=DEFAULT_MATHE_EMBEDDING_MODEL,
                    collection_name=collection,
                    run_id=started_at,
                )

                # Rank every other material of this content kind, exactly, so
                # the stored list matches what a full rebuild would compute.
                similar_results = qdrant_client.find_similar(
                    application=app,
                    query_vector=vector.tolist() if hasattr(vector, "tolist") else list(vector),
                    top_k=None,
                    collection_name=collection,
                )

                # Format recommendations {neighbor_id: score}
                recs_map = {
                    res["dataset_id"]: float(res["score"])
                    for res in similar_results
                    if res["dataset_id"] != pid
                    and res["dataset_id"] not in same_source_pids
                }
                logger.info("Neighbours of material %s in %s: %s", pid, app, sorted(recs_map))

                # Store recommendations for the new material
                qdrant_client.update_single_entity_recs(app, pid, recs_map, collection_name=collection)

                # Inject the new material into its neighbors' recommendation lists
                for neighbor_id, score in recs_map.items():
                    qdrant_client.update_neighbor_recs(
                        application=app,
                        neighbor_id=neighbor_id,
                        new_entity_id=pid,
                        score=score,
                        limit=None,
                        collection_name=collection,
                    )

                processed_count += 1

        _refresh_precomputed_rankings(syncer, qdrant_client, started_at)
        completed_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="completed",
            last_sync_heartbeat_at=completed_at,
            last_sync_completed_at=completed_at,
            embeddings_created=embeddings_created,
        )
        
        return {
            "status": "completed",
            "mode": "incremental",
            "processed_new_materials": processed_count,
            "removed_materials": removed_count,
            "embeddings_created": embeddings_created,
        }
        
    except Exception:
        failed_at = _utc_now()
        _save_sync_status(
            syncer,
            sync_status="failed",
            last_sync_heartbeat_at=failed_at,
            last_sync_completed_at=failed_at,
        )
        logger.exception("Incremental MathE sync pipeline failed")
        raise
    finally:
        syncer.is_running = False

__all__ = ["run_full_mathe_pipeline"]
