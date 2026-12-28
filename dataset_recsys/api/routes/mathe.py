from functools import lru_cache
import os
from pathlib import Path
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

import structlog
from fastapi import APIRouter, Body, Depends, HTTPException, status, BackgroundTasks
from starlette.concurrency import run_in_threadpool

from dataset_recsys.api.analytical_patterns.models import (
    MatheRecommendation,
    MatheRecsRequest,
    MatheRecsResponse,
)
from dataset_recsys.mathe_recommenders.curricular_pool_ranker import (
    recommend_from_curricular_pool,
)
from dataset_recsys.mathe_recommenders.precomputed_rankings import (
    get_precomputed_ranking,
    precomputed_rankings_enabled,
)
from dataset_recsys.mathe_recommenders.video_pool_ranker import (
    recommend_videos_for_question,
)
from dataset_recsys.storage.mathe_mirror_client import MatheMirrorClient, mathe_mirror_location
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.utils.mathe_syncer import MathE_Syncer
from dataset_recsys.workflows.mathe_catalog_binding import (
    MatheDatasetSources,
    document_directory,
    prepare_mathe_sync,
    read_mathe_catalog_sources,
    run_bound_mathe_sync,
)
from dataset_recsys.api.security import security
from dataset_recsys.errors import ServiceError
from dataset_recsys.utils.sqlite_log_writer import logged_request

MATHE_PATH = Path(os.environ["MATHE_PATH"]) if os.getenv("MATHE_PATH") else None
SYNC_HEARTBEAT_STALE_AFTER = timedelta(minutes=30)
syncer = MathE_Syncer(base_dir=MATHE_PATH) if MATHE_PATH and not os.getenv("MATHE_STORAGE_MOUNT") else None


@lru_cache(maxsize=1)
def _mounted_syncer(directory: Path) -> MathE_Syncer:
    return MathE_Syncer(base_dir=directory)


def _get_syncer(qdrant=None, binding=None) -> MathE_Syncer:
    if syncer is not None:
        return syncer
    if binding is None:
        binding = read_mathe_catalog_sources(qdrant or get_qdrant_client(), MATHE_PATH)
    if binding is None:
        raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog is not registered.")
    return _mounted_syncer(document_directory(MATHE_PATH, binding.archive))

logger = structlog.get_logger(__name__)
accounting_logger = structlog.get_logger("accounting")

router = APIRouter(prefix="/dataset-recsys/mathe", tags=["MathE Recommendation Service"])


async def require_mathe_browse_grant(
    claims: dict, token: str, *, videos_only: bool = False
) -> None:
    """Require browse access to every catalog source used by the endpoint."""
    authorized_entities = await security.get_authorized_entity_ids(claims, token)
    if authorized_entities is None:
        return
    browse_ids = {dataset_id for dataset_id, role in authorized_entities.items() if role == "dg_ds-browse"}
    if browse_ids:
        binding = await run_in_threadpool(
            lambda: read_mathe_catalog_sources(get_qdrant_client(), MATHE_PATH)
        )
        if binding is None:
            raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog is not registered.")
        if binding.sources.browse_ids(videos_only=videos_only).issubset(browse_ids):
            return
    logger.warning(
        "User not authorized for the MathE source datasets",
        UserId=(claims or {}).get("sub"),
        videos_only=videos_only,
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Insufficient permissions for the MathE source datasets.",
    )
mathe_client: MatheMirrorClient | None = None
qdrant_client: QdrantStorageClient | None = None

def get_mathe_client() -> MatheMirrorClient:
    """Return a mirror client for the current database location.

    The location comes from environment overrides when set, otherwise from the
    MoMa location stored in the catalog binding. A sync that finds a new
    location in MoMa updates it, and the next call reconnects.
    """
    global mathe_client
    location = mathe_mirror_location()
    if location is None:
        if read_mathe_catalog_sources(get_qdrant_client(), MATHE_PATH) is None:
            raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE catalog is not registered.")
        location = mathe_mirror_location()
        if location is None:
            raise ServiceError(503, "SERVICE_UNAVAILABLE", "The MathE database location is unknown.")
    if mathe_client is None or mathe_client.location != location:
        # A replaced client is not closed here: a request in another thread may
        # still be using it. Its connection closes when it is garbage collected.
        mathe_client = MatheMirrorClient()
    return mathe_client

def get_qdrant_client() -> QdrantStorageClient:
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = QdrantStorageClient()
    return qdrant_client


def _parse_utc_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _resolve_sync_status(sync_status: dict) -> str:
    status = sync_status.get("sync_status", "never_run")
    if status != "running":
        return status

    heartbeat_at = _parse_utc_timestamp(sync_status.get("last_sync_heartbeat_at"))
    if heartbeat_at is None:
        return "stale"

    if datetime.now(timezone.utc) - heartbeat_at > SYNC_HEARTBEAT_STALE_AFTER:
        return "stale"

    return "running"


async def _get_content_recommendations(
    request: MatheRecsRequest,
    claims: dict,
    token: str,
    content_type: str,
    recommender: Callable[..., list[str]],
) -> dict | MatheRecsResponse:
    with logged_request(
        f"get_mathe_{content_type}_recommendations",
        claims.get("sub"),
        entity_id=request.question_id.strip(),
        requested_n=request.n,
    ):
        start_time = time.time()
        user_subject = claims.get("sub")
        question_id = request.question_id.strip()
        question = request.question.strip()
        log = logger.bind(
            question_id=question_id,
            content_type=content_type,
            UserId=user_subject,
        )

        accounting_logger.info(
            "Recommendation Request Received",
            Action="get_recommendations",
            Resource="question_to_material_recommender",
            Domain="mathe",
            ContentType=content_type,
            QuestionId=question_id,
            UserId=user_subject,
            Timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )

        if not question_id:
            log.warning("Missing question_id.")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Question ID is required.",
            )
        if not question:
            log.warning("Missing question.")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Question text is required.",
            )

        try:
            try:
                question_id_int = int(question_id)
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Question ID must be an integer.",
                )

            await require_mathe_browse_grant(claims, token, videos_only=content_type == "video")

            ranking_syncer = None
            if precomputed_rankings_enabled():
                try:
                    ranking_syncer = _get_syncer()
                except ServiceError:
                    log.warning("MathE ranking status is unavailable")

            def run_recommender() -> list[str]:
                qdrant = get_qdrant_client()
                if ranking_syncer is not None:
                    try:
                        ranking = get_precomputed_ranking(
                            qdrant,
                            question_id_int,
                            question,
                            content_type,
                            request.n,
                            ranking_syncer.get_sync_status(),
                        )
                        if ranking is not None:
                            return ranking
                    except Exception:
                        log.warning("Could not read precomputed MathE ranking", exc_info=True)
                return recommender(
                    question_id=question_id_int,
                    question=question,
                    k=request.n,
                    mathe_mirror_client=get_mathe_client(),
                    qdrant_client=qdrant,
                )

            recommended_material_ids = await run_in_threadpool(run_recommender)
            # Gracefully return 200 OK with empty recommendations and status message
            if not recommended_material_ids:
                log.info(
                    "No %s recommendations found for question_id %s. Indicating no materials available.",
                    content_type,
                    question_id,
                )
                return MatheRecsResponse(
                    question_id=question_id,
                    recommendations=[],
                )

            recommendations = [
                MatheRecommendation(material_id=material_id)
                for material_id in recommended_material_ids[: request.n]
            ]
            log.info(
                "Returning %d MathE %s recommendations in %.3fs",
                len(recommendations),
                content_type,
                time.time() - start_time,
            )
            return MatheRecsResponse(
                question_id=question_id,
                recommendations=recommendations,
            )
        except (HTTPException, ServiceError):
            raise
        except Exception as error:
            log.error(
                "Unexpected error in MathE recommendations",
                error=str(error),
                exc_info=True,
            )
            raise HTTPException(status_code=500, detail="Internal Server Error")


@router.post(
    "/recommend/documents",
    response_model=MatheRecsResponse,
    summary="Get document material recommendations for a math question",
    description="""
Given a MathE question ID, return a list of recommended document teaching materials.

When there is nothing to recommend, the response is `200` with an empty
`recommendations` list. This covers an unknown question ID, a question whose
topic and subtopic have no eligible materials, and a pool in which no material
has a ranking signal.
    """,
)
async def get_document_recommendations(
    request: MatheRecsRequest = Body(...),
    claims: dict = Depends(security.require_role(["dg_user"])),
    token: str = Depends(security.oauth2_scheme),
):
    return await _get_content_recommendations(
        request=request,
        claims=claims,
        token=token,
        content_type="document",
        recommender=recommend_from_curricular_pool,
    )


@router.post(
    "/recommend/videos",
    response_model=MatheRecsResponse,
    summary="Get video recommendations for a math question",
    description="""
Given a MathE question ID, return video lessons and reviews from its curricular pool.

When there is nothing to recommend, the response is `200` with an empty
`recommendations` list. This covers an unknown question ID, a question whose
topic and subtopic have no eligible videos, and a pool in which no video has a
ranking signal.
    """,
)
async def get_video_recommendations(
    request: MatheRecsRequest = Body(...),
    claims: dict = Depends(security.require_role(["dg_user"])),
    token: str = Depends(security.oauth2_scheme),
):
    return await _get_content_recommendations(
        request=request,
        claims=claims,
        token=token,
        content_type="video",
        recommender=recommend_videos_for_question,
    )


@router.post("/sync")
async def sync_data(
    background_tasks: BackgroundTasks,
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
    token: str = Depends(security.oauth2_scheme),
):
    """
    Triggers the incremental sync, OCR, and embedding process.
    New materials are embedded and linked, and materials no longer in the
    catalog are removed. Materials already stored are skipped; use
    /sync/rebuild to re-embed everything.
    """
    with logged_request("mathe_sync_data", (claims if isinstance(claims, dict) else {}).get("sub")):
        claims = claims if isinstance(claims, dict) else {}
        qdrant = get_qdrant_client()
        binding = await run_in_threadpool(prepare_mathe_sync, qdrant, MATHE_PATH, None, token)
        user_subject = claims.get("sub")
        accounting_logger.info(
            "Incremental Sync Triggered",
            Action="sync_data",
            Domain="mathe",
            UserId=user_subject,
            Timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )    
        # Trigger the lifecycle as a background task
        background_tasks.add_task(run_bound_mathe_sync, _get_syncer(qdrant, binding), qdrant, MATHE_PATH, binding, full=False)
    
        return {
            "message": "Incremental sync and recommendation update initiated.",
            "status": "Accepted",
            "details": (
                "The system is reconciling MathE documents and videos, processing "
                "pending content, and rebuilding recommendations in the background."
            ),
        }

@router.post("/sync/rebuild")
async def rebuild_catalog(
    background_tasks: BackgroundTasks,
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
    token: str = Depends(security.oauth2_scheme),
    sources: MatheDatasetSources | None = Body(default=None),
):
    """
    Triggers a full rebuild: sync, re-OCR of every document, transcription of
    pending videos, and re-embedding of every completed material, replacing the
    stored document and video collections. Use /sync for the cheaper incremental update.
    Uses BackgroundTasks so the API returns immediately.
    """
    with logged_request("mathe_rebuild_catalog", (claims if isinstance(claims, dict) else {}).get("sub")):
        claims = claims if isinstance(claims, dict) else {}
        if sources is not None and not security.has_privileged_read_role(claims):
            raise HTTPException(status_code=403, detail="Only administrators and system clients can register MathE sources.")
        qdrant = get_qdrant_client()
        binding = await run_in_threadpool(prepare_mathe_sync, qdrant, MATHE_PATH, sources, token)
        user_subject = claims.get("sub")
        accounting_logger.info(
            "Full Catalog Rebuild Triggered",
            Action="rebuild_catalog",
            Domain="mathe",
            UserId=user_subject,
            Timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )    
        # Trigger the lifecycle as a background task
        background_tasks.add_task(run_bound_mathe_sync, _get_syncer(qdrant, binding), qdrant, MATHE_PATH, binding, full=True)
    
        return {
            "message": "Full catalog rebuild from scratch initiated.",
            "status": "Accepted",
            "details": (
                "The system is reconciling MathE documents and videos, processing "
                "pending content, and rebuilding recommendations in the background."
            ),
        }

@router.get("/status")
async def get_status(
    claims: dict = Depends(security.require_role(["dg_user"])),
    token: str = Depends(security.oauth2_scheme),    
):
    """Returns the current MathE sync status and metadata about the materials being processed."""
    with logged_request("mathe_get_status", (claims if isinstance(claims, dict) else {}).get("sub")):
        claims = claims if isinstance(claims, dict) else {}
        user_subject = claims.get("sub")
        await require_mathe_browse_grant(claims, token)
        accounting_logger.info(
            "Sync Status Requested",
            Action="get_status",
            Domain="mathe",
            UserId=user_subject,
            Timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )

        syncer = _get_syncer()
        df = syncer.get()
        total = len(df)
        completed = int(df[df["status"] == "completed"].shape[0]) if "status" in df else 0
        pending = int(df[df["status"] == "pending"].shape[0]) if "status" in df else 0
        failed_material_ids = (
            df.loc[df["status"] == "failed", "material_id"].dropna().astype(str).tolist()
            if {"status", "material_id"}.issubset(df.columns)
            else []
        )
        sync_status = syncer.get_sync_status()
        get_video_registry_gaps = getattr(syncer, "get_video_registry_gaps", None)
        video_registry_gaps = [
            {
                "material_id": gap["platform_material_id"],
                "video_id": gap["video_id"],
                "link": gap["link"],
                "reason": gap["reason"],
            }
            for gap in (get_video_registry_gaps() if get_video_registry_gaps else [])
        ]
        get_document_registry_gaps = getattr(syncer, "get_document_registry_gaps", None)
        document_registry_gaps = [
            {
                "material_id": gap["platform_material_id"],
                "file_ext": gap["file_ext"],
                "reason": gap["reason"],
            }
            for gap in (get_document_registry_gaps() if get_document_registry_gaps else [])
        ]
    
        return {
            "sync_status": _resolve_sync_status(sync_status),
            "last_sync_started_at": sync_status.get("last_sync_started_at"),
            "last_sync_heartbeat_at": sync_status.get("last_sync_heartbeat_at"),
            "last_sync_completed_at": sync_status.get("last_sync_completed_at"),
            "ranking_refresh": sync_status.get("ranking_refresh"),
            "total_materials": total,
            "ocr_completed_materials": completed,
            "ocr_pending_materials": pending,
            "ocr_failed_material_ids": failed_material_ids,
            "video_registry_gaps": video_registry_gaps,
            "document_registry_gaps": document_registry_gaps,
            "embeddings_created": sync_status.get("embeddings_created", 0),
        }
