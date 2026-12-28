import time
from datetime import datetime, timezone
from typing import List
import threading
import structlog
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status, BackgroundTasks

from dataset_recsys.api.api_docs_loader import DOCS_ERROR_EXAMPLES_PATH, load_json_file
from dataset_recsys.api.security import security
from dataset_recsys.ingestion.moma_dataset import MomaDataset
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.workflows.incremental_update import process_incremental_update
from dataset_recsys.errors import ServiceError, dataset_not_found
from dataset_recsys.utils.sqlite_log_writer import logged_request
from starlette.concurrency import run_in_threadpool

logger = structlog.get_logger(__name__)
accounting_logger = structlog.get_logger("accounting")
router = APIRouter(prefix="/dataset-recsys", tags=["DataGEMS Dataset Management"])
qdrant_client = QdrantStorageClient()

DEFAULT_APPLICATION = "ds2ds"
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_MAX_JOBS = 500   # keeps memory bounded; oldest finished jobs are dropped first

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _claim_job(entity_id: str) -> bool:
    """Registers a running job. Returns False if one is already running for this ID."""
    with _JOBS_LOCK:
        job = _JOBS.get(entity_id)
        if job and job["state"] == "running":
            return False
        _JOBS[entity_id] = {"state": "running", "started_at": _now(), "_t0": time.time()}
        if len(_JOBS) > _MAX_JOBS:
            finished = sorted(
                (k for k, v in _JOBS.items() if v["state"] != "running"),
                key=lambda k: _JOBS[k]["started_at"],
            )
            for k in finished[: len(_JOBS) - _MAX_JOBS]:
                del _JOBS[k]
        return True

def _drop_job(entity_id: str) -> None:
    """Removes a job that never got started (e.g. the MoMa fetch failed)."""
    with _JOBS_LOCK:
        _JOBS.pop(entity_id, None)

def _finish_job(entity_id: str, state: str, error: str | None = None) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(entity_id)
        if job is None:
            return
        job["state"] = state
        job["finished_at"] = _now()
        job["seconds"] = round(time.time() - job["_t0"], 2)
        if error:
            job["error"] = error

errors_data = load_json_file(DOCS_ERROR_EXAMPLES_PATH)

def _run_add(profile, entity_id: str, user_subject: str) -> None:
    """Heavy part of the add: LLM enrichment, embedding, Qdrant writes, fan-out.
    Runs after the 202 response has been sent, in FastAPI's threadpool."""
    log = logger.bind(item_id=entity_id, UserId=user_subject)
    t0 = time.time()
    log.info("add_dataset_background_started")
    try:
        was_added = process_incremental_update(
            profile,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )
        _finish_job(entity_id, "succeeded" if was_added else "already_indexed")        
        log.info(
            "add_dataset_background_finished",
            added=was_added,
            seconds=round(time.time() - t0, 2),
        )
        accounting_logger.info(
            "Dataset Addition Processed",
            UserId=user_subject,
            Action="add_dataset",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as e:
        _finish_job(entity_id, "failed", error=type(e).__name__)        
        log.error(
            "add_dataset_background_failed",
            seconds=round(time.time() - t0, 2),
            exc_info=True,
        )

async def _run_update(profile, entity_id: str, user_subject: str) -> None:
    """Background part of a metadata update: remove the old entry, then re-add it."""
    from dataset_recsys.workflows.dataset_removal import dataset_removal

    log = logger.bind(item_id=entity_id, UserId=user_subject)
    t0 = time.time()
    log.info("update_metadata_background_started")
    try:
        was_removed = await dataset_removal(
            entity_id=entity_id,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )
        if not was_removed:
            _finish_job(entity_id, "failed", error="DatasetNotFound")
            log.warning("update_metadata_background_not_found")
            return
        was_added = await run_in_threadpool(
            process_incremental_update,
            profile,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )
        if not was_added:
            _finish_job(entity_id, "failed", error="ReAddFailed")
            log.error("update_metadata_background_readd_failed")
            return
        _finish_job(entity_id, "succeeded")
        log.info("update_metadata_background_finished", seconds=round(time.time() - t0, 2))
        accounting_logger.info(
            "Dataset Metadata Update Processed",
            UserId=user_subject,
            Action="update_dataset_metadata",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as e:
        _finish_job(entity_id, "failed", error=type(e).__name__)
        log.error("update_metadata_background_failed", seconds=round(time.time() - t0, 2), exc_info=True)


@router.post(
    "/dataset/status",
    summary="Check the status of a dataset addition",
    description="""
Reports the state of a dataset addition started with `/dataset/add`.

States: `running`, `succeeded`, `already_indexed`, `failed`, `indexed` (present in the recommender, no recent job known to this instance), `not_found`.

Job history is kept in memory per service instance and is lost on restart. When no job is known, the endpoint falls back to checking whether the dataset exists in the index.
    """,
    responses={
        200: {
            "description": "Current status",
            "content": {
                "application/json": {
                    "examples": {
                        "Running": {"value": {"entity_id": "ds_123", "state": "running", "indexed": True, "started_at": "2026-12-04T12:47:51+00:00"}},
                        "Succeeded": {"value": {"entity_id": "ds_123", "state": "succeeded", "indexed": True, "seconds": 94.2}},
                        "Failed": {"value": {"entity_id": "ds_123", "state": "failed", "indexed": False, "error": "UpstreamServiceError"}},
                        "Indexed": {"value": {"entity_id": "ds_123", "state": "indexed", "indexed": True}},
                        "Not Found": {"value": {"entity_id": "ds_123", "state": "not_found", "indexed": False}},
                    }
                }
            },
        },
        401: {"description": "Unauthorized", "content": {"application/json": {"examples": {"Invalid Token": errors_data.get("401")}}}},
        403: {"description": "Forbidden", "content": {"application/json": {"examples": {"Access Denied": errors_data.get("403")}}}},
        422: {"description": "Validation Error", "content": {"application/json": {"examples": {"Missing Entity ID": errors_data.get("422_missing_entity_id")}}}},
        500: {"description": "Internal Server Error", "content": {"application/json": {"examples": {"System Failure": errors_data.get("500")}}}},
    },
)
async def dataset_status(
    entity_id: str = Query(..., description="The dataset identifier to check."),
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
):
    with logged_request("dataset_status", claims.get("sub"), entity_id.strip()):
        log = logger.bind(item_id=entity_id, UserId=claims.get("sub"))
        entity_id = entity_id.strip()
        if not entity_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Dataset ID is required.",
            )

        try:
            with _JOBS_LOCK:
                job = _JOBS.get(entity_id)
                job = {k: v for k, v in job.items() if not k.startswith("_")} if job else None

            indexed = bool(await run_in_threadpool(qdrant_client.exists, entity_id))

            if job:
                # "indexed" can be true while the job is still running: the embedding is
                # stored first and the recommendation updates follow.
                return {"entity_id": entity_id, **job, "indexed": indexed}

            return {
                "entity_id": entity_id,
                "state": "indexed" if indexed else "not_found",
                "indexed": indexed,
            }

        except (HTTPException, ServiceError):
            raise
        except Exception as e:
            log.error(f"Error checking status for {entity_id}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Internal Server Error")

@router.post(
    "/dataset/add",
    summary="Add a dataset",
    description="""
Adds a dataset to the DataGEMS recommender.

The service retrieves the dataset metadata, builds its embedding, stores it in the vector database, and updates the recommendation index. If the dataset already exists, the request is ignored to avoid duplicate entries.
    """,
    responses={
        200: {
            "description": "Dataset processed successfully",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "message": "Dataset ds_123 successfully added and recommendations updated."
                    }
                }
            },
        },
        401: {
            "description": "Unauthorized - Invalid or missing token",
            "content": {
                "application/json": {
                    "examples": {"Invalid Token": errors_data.get("401")}
                }
            },
        },
        403: {
            "description": "Forbidden - Insufficient permissions",
            "content": {
                "application/json": {
                    "examples": {"Access Denied": errors_data.get("403")}
                }
            },
        },
        422: {
            "description": "Validation Error",
            "content": {
                "application/json": {
                    "examples": {
                        "Missing Entity ID": errors_data.get("422_missing_entity_id")
                    }
                }
            },
        },
        404: {
            "description": "Not Found - Dataset not found in external source",
            "content": {
                "application/json": {
                    "examples": {"Dataset Not Found": errors_data.get("404_not_found")}
                }
            },
        },
        424: {
            "description": "Failed Dependency - MoMa or the SCAYLE model service failed",
            "content": {
                "application/json": {
                    "examples": {"Called Service Failed": errors_data.get("424_upstream")}
                }
            },
        },
        500: {
            "description": "Internal Server Error",
            "content": {
                "application/json": {
                    "examples": {"System Failure": errors_data.get("500")}
                }
            },
        },
    },
)
async def add_dataset(
    background_tasks: BackgroundTasks,
    entity_id: str = Query(..., description="The dataset identifier to add."),
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
    token: str = Depends(security.oauth2_scheme),
):
    with logged_request("add_dataset", claims.get("sub"), entity_id.strip()):
        user_subject = claims.get("sub")
        log = logger.bind(item_id=entity_id, UserId=user_subject)

        accounting_logger.info(
            "Dataset Addition Request Received",
            UserId=user_subject,
            Action="add_dataset",
            Resource="dataset2dataset_recommender",
            Domain="datagems",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )

        entity_id = entity_id.strip()
        if not entity_id:
            log.warning("Missing entity_id.")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Dataset ID is required.",
            )

        claimed = False
        try:
            # Claim first so a repeat request while the add is running reports
            # "in_progress" rather than "already in the system".
            if not _claim_job(entity_id):
                return {
                    "status": "in_progress",
                    "message": f"Dataset {entity_id} is already being added.",
                }
            claimed = True

            if await run_in_threadpool(qdrant_client.exists, entity_id):
                return {
                    "status": "ignored",
                    "message": f"Dataset {entity_id} is already in the system.",
                }

            # Fast MoMa fetch stays synchronous so 404/424 still reach the caller.
            moma = await run_in_threadpool(MomaDataset, user_token=token)
            await run_in_threadpool(moma.get_from_external, entity_id)
            profile = await run_in_threadpool(moma.to_dataset_profile)

            background_tasks.add_task(_run_add, profile, entity_id, user_subject)
            claimed = False   # ownership of the in-flight marker passes to _run_add
            return {
                "status": "accepted",
                "message": f"Dataset {entity_id} is being added.",
            }

        except (HTTPException, ServiceError):
            raise
        except Exception as e:
            log.error(f"Error adding dataset {entity_id}: {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while adding the dataset.",
            )
        finally:
            if claimed:
                _drop_job(entity_id)  # remove the in-flight marker if we never started the background task
    
@router.post(
    "/dataset/update_metadata",
    summary="Update dataset metadata",
    description="""
Refreshes a dataset's metadata in the DataGEMS recommender.

The service retrieves the latest dataset metadata from MoMa,
removes the existing dataset entry and its recommendation references,
and re-adds it using the updated metadata.

The MoMa lookup runs during the request, so 404 and 424 errors are returned directly.
The removal and re-add run in the background: poll `/dataset/status` until the state is
`succeeded` or `failed`.
    """,
    responses={
        200: {
            "description": "Update accepted; poll /dataset/status for the result",
            "content": {
                "application/json": {
                    "examples": {
                        "Accepted": {"value": {"status": "accepted", "message": "Dataset ds_123 metadata is being updated."}},
                        "In Progress": {"value": {"status": "in_progress", "message": "Dataset ds_123 is already being processed."}},
                    }
                }
            },
        },
        404: {
            "description": "Dataset not found in the recommendation engine",
            "content": {
                "application/json": {
                    "examples": {"Dataset Not Found": errors_data.get("404_not_found")}
                }
            },
        },
        424: {
            "description": "Failed Dependency - MoMa or the SCAYLE model service failed",
            "content": {
                "application/json": {
                    "examples": {"Called Service Failed": errors_data.get("424_upstream")}
                }
            },
        },
        500: {"description": "Internal Server Error"},
    },
)
async def update_dataset_metadata(
    background_tasks: BackgroundTasks,
    entity_id: str = Query(
        ...,
        description="The unique identifier of the dataset to update."
    ),
    claims: dict = Depends(
        security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])
    ),
    token: str = Depends(security.oauth2_scheme),
):
    with logged_request("update_dataset_metadata", claims.get("sub"), entity_id.strip()):
        user_subject = claims.get("sub")
        log = logger.bind(item_id=entity_id, UserId=user_subject)

        accounting_logger.info(
            "Dataset Metadata Update Request Received",
            UserId=user_subject,
            Action="update_dataset_metadata",
            Resource="dataset2dataset_recommender",
            Domain="datagems",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )

        entity_id = entity_id.strip()
        if not entity_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Entity ID is required."
            )

        claimed = False
        try:
            # Shares the job registry with /dataset/add, so an add and an update
            # of the same dataset never run at the same time.
            if not _claim_job(entity_id):
                return {
                    "status": "in_progress",
                    "message": f"Dataset {entity_id} is already being processed.",
                }
            claimed = True

            # 1. Verify that the dataset is already registered.
            existence = await run_in_threadpool(
                qdrant_client.check_existence_batch,
                DEFAULT_APPLICATION,
                [entity_id],
            )

            if not existence.get(entity_id, False):
                raise dataset_not_found(entity_id)

            # 2. Retrieve the latest metadata from MoMa before removing the
            # existing entry. Kept synchronous so 404/424 still reach the caller.
            moma = await run_in_threadpool(MomaDataset, user_token=token)
            await run_in_threadpool(moma.get_from_external, entity_id)
            profile = await run_in_threadpool(moma.to_dataset_profile)

            # 3-4. Remove and re-add in the background; progress via /dataset/status.
            background_tasks.add_task(_run_update, profile, entity_id, user_subject)
            claimed = False   # the background task now owns the job entry
            return {
                "status": "accepted",
                "message": f"Dataset {entity_id} metadata is being updated.",
            }

        except (HTTPException, ServiceError):
            raise
        except Exception as e:
            log.error(
                f"Error updating metadata for dataset {entity_id}: {e}",
                exc_info=True,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while updating dataset metadata."
            )
        finally:
            if claimed:
                _drop_job(entity_id)

@router.post(
    "/dataset/remove",
    summary="Remove a dataset",
    description="""
Removes a dataset from the DataGEMS recommender.

The service deletes the dataset embedding, removes its recommendation list, removes the dataset from the recommendation index, and cleans references to it from other recommendation lists.
    """,
    responses={
        200: {
            "description": "Dataset removed successfully",
            "content": {
                "application/json": {
                    "example": {"status": "success", "message": "Dataset ds_123 removed."}
                }
            },
        },
        404: {
            "description": "Not Found",
            "content": {
                "application/json": {
                    "examples": {"Dataset Not Found": errors_data.get("404_not_found")}
                }
            },
        },
        500: {"description": "Internal Server Error"}
    }
)
async def remove_dataset(
    entity_id: str = Query(..., description="The unique identifier of the dataset to be removed."),
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
):
    with logged_request("remove_dataset", claims.get("sub"), entity_id.strip()):
        user_subject = claims.get("sub")
        log = logger.bind(item_id=entity_id, UserId=user_subject)

        accounting_logger.info(
            "Dataset Removal Request Received",
            UserId=user_subject,
            Action="remove_dataset",
            Resource="dataset2dataset_recommender",
            Domain="datagems",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )

        entity_id = entity_id.strip()
        if not entity_id:
            raise HTTPException(status_code=422, detail="Entity ID is required.")

        try:
            from dataset_recsys.workflows.dataset_removal import dataset_removal

            was_removed = await dataset_removal(
                entity_id=entity_id, 
                application=DEFAULT_APPLICATION,
                qdrant_client=qdrant_client
            )

            if not was_removed:
                log.warning("Removal failed: dataset does not exist.")
                raise dataset_not_found(entity_id)

            accounting_logger.info(
                "Dataset Removal Processed",
                UserId=user_subject,
                Action="remove_dataset",
                DatasetId=entity_id,
                Timestamp=datetime.now(timezone.utc).isoformat(),
            )

            return {
                "status": "success",
                "message": f"Dataset {entity_id} removed from the system.",
            }

        except (HTTPException, ServiceError):
            raise
        except Exception as e:
            log.error(f"Error during removal of {entity_id}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="An unexpected error occurred during removal.")

@router.post(
    "/dataset/exist",
    summary="Check dataset existence",
    description="""
Checks whether one or more datasets are currently registered in the DataGEMS recommendation index.

The endpoint receives a list of dataset IDs and returns a mapping from each ID to a boolean value indicating whether it exists in the recommender.

Any user with the `dg_user` role may call it. Admin, curator and system callers see every dataset. For other users, a dataset is reported as existing only if they hold a `dg_ds-browse` grant on it; IDs without that grant are reported as `false`, so the response never reveals datasets the caller cannot browse.
    """,
    responses={
        200: {
            "description": "Existence check successful",
            "content": {
                "application/json": {
                    "example": {"ds_123": True, "ds_456": False}
                }
            },
        },
        401: {
            "description": "Unauthorized - Invalid or missing token",
            "content": {"application/json": {"examples": {"Invalid Token": errors_data.get("401")}}},
        },
        403: {
            "description": "Forbidden - Insufficient permissions",
            "content": {"application/json": {"examples": {"Access Denied": errors_data.get("403")}}},
        },
        422: {
            "description": "Validation Error - Missing or empty list",
            "content": {"application/json": {"examples": {"Invalid Request": errors_data.get("422_invalid_request")}}},
        },
        500: {
            "description": "Internal Server Error",
            "content": {"application/json": {"examples": {"System Failure": errors_data.get("500")}}},
        },
    },
)
async def check_existence(
    entity_ids: List[str] = Body(
        ..., 
        description="A list of dataset IDs to verify.",
        example=["ds_123", "ds_456"]
    ),
    claims: dict = Depends(security.require_role(["dg_user"])),
    token: str = Depends(security.oauth2_scheme)
):
    with logged_request("check_existence", claims.get("sub"), requested_n=len(entity_ids)):
        start_time = time.time()
        user_subject = claims.get("sub")
        log = logger.bind(UserId=user_subject)
        accounting_logger.info(
            "Existence Check Request Received",
            UserId=user_subject,
            Action="check_existence",
            Resource="dataset2dataset_recommender",
            Domain="datagems",
            DatasetCount=len(entity_ids),
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )

        if not entity_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="List of entity_ids cannot be empty."
            )

        try:
            authorized_entities = await security.get_authorized_entity_ids(claims, token)

            # None => privileged role, bypasses per-dataset checks
            if authorized_entities is None:
                log.info(f"User {user_subject} authorized via privileged role; skipping entity-grant check")
                allowed_ids = entity_ids
            else:
                allowed_ids = [
                    e for e in entity_ids
                    if authorized_entities.get(e) == "dg_ds-browse"
                ]
                denied_count = len(entity_ids) - len(allowed_ids)
                if denied_count > 0:
                    log.info(
                        "Filter applied: unauthorized entity_ids will be reported as non-existent",
                        unauthorized_count=denied_count,
                        authorized_count=len(allowed_ids),
                    )

            # Only query Qdrant for IDs the user is allowed to see
            existence_map = (
                qdrant_client.check_existence_batch(DEFAULT_APPLICATION, allowed_ids)
                if allowed_ids else {}
            )

            # Unauthorized IDs are reported as False so existence isn't leaked
            result = {e: bool(existence_map.get(e, False)) for e in entity_ids}

            log.info(f"Existence check for {len(entity_ids)} ids done in {time.time() - start_time:.3f}s")
            return result

        except (HTTPException, ServiceError):
            raise
        except Exception as e:
            log.error("Unexpected error", error=str(e), exc_info=True)
            raise HTTPException(status_code=500, detail="Internal Server Error")