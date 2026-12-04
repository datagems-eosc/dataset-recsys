import time
from datetime import datetime, timezone
from typing import List

import structlog
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status

from dataset_recsys.api.api_docs_loader import DOCS_ERROR_EXAMPLES_PATH, load_json_file
from dataset_recsys.api.security import security
from dataset_recsys.ingestion.moma_dataset import MomaDataset
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.workflows.incremental_update import process_incremental_update
from dataset_recsys.errors import ServiceError, dataset_not_found
from starlette.concurrency import run_in_threadpool

logger = structlog.get_logger(__name__)
accounting_logger = structlog.get_logger("accounting")
router = APIRouter(prefix="/dataset-recsys", tags=["DataGEMS Dataset Management"])
qdrant_client = QdrantStorageClient()

DEFAULT_APPLICATION = "ds2ds"

errors_data = load_json_file(DOCS_ERROR_EXAMPLES_PATH)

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
    entity_id: str = Query(..., description="The dataset identifier to add."),
    claims: dict = Depends(security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])),
    token: str = Depends(security.oauth2_scheme),
):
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

    try:
        # Execute blocking MoMa operations outside the event loop.
        moma = await run_in_threadpool(
            MomaDataset,
            user_token=token,
        )

        await run_in_threadpool(
            moma.get_from_external,
            entity_id,
        )

        profile = await run_in_threadpool(
            moma.to_dataset_profile,
        )

        was_added = await run_in_threadpool(
            process_incremental_update,
            profile,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )

        if not was_added:
            return {
                "status": "ignored",
                "message": f"Dataset {entity_id} is already in the system.",
            }

        return {
            "status": "success",
            "message": f"Dataset {entity_id} successfully added and recommendations updated.",
        }
    except (HTTPException, ServiceError):
        raise
    except Exception as e:
        log.error(f"Error adding dataset {entity_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while adding the dataset."
        )

@router.post(
    "/dataset/update_metadata",
    summary="Update dataset metadata",
    description="""
Refreshes a dataset's metadata in the DataGEMS recommender.

The service retrieves the latest dataset metadata from MoMa,
removes the existing dataset entry and its recommendation references,
and re-adds it using the updated metadata.
    """,
    responses={
        200: {
            "description": "Dataset metadata updated successfully",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "message": "Dataset ds_123 metadata successfully updated."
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
    entity_id: str = Query(
        ...,
        description="The unique identifier of the dataset to update."
    ),
    claims: dict = Depends(
        security.require_role(["dg_admin", "dg_dataset-curator", "dg_system"])
    ),
    token: str = Depends(security.oauth2_scheme),
):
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

    try:
        # 1. Verify that the dataset is already registered.
        existence = qdrant_client.check_existence_batch(
            DEFAULT_APPLICATION,
            [entity_id],
        )

        if not existence.get(entity_id, False):
            raise dataset_not_found(entity_id)

        # 2. Retrieve the latest metadata from MoMa before removing
        # the existing entry.
        moma = await run_in_threadpool(MomaDataset, user_token=token)
        await run_in_threadpool(moma.get_from_external, entity_id)
        profile = await run_in_threadpool(moma.to_dataset_profile)

        # 3. Remove the existing dataset and its recommendation references.
        from dataset_recsys.workflows.dataset_removal import dataset_removal

        was_removed = await dataset_removal(
            entity_id=entity_id,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )

        if not was_removed:
            raise dataset_not_found(entity_id)

        # 4. Re-add the dataset using its updated metadata.
        was_added = run_in_threadpool(
            process_incremental_update,
            profile,
            application=DEFAULT_APPLICATION,
            qdrant_client=qdrant_client,
        )

        if not was_added:
            raise RuntimeError(
                f"Dataset {entity_id} could not be re-added after metadata update."
            )

        accounting_logger.info(
            "Dataset Metadata Update Processed",
            UserId=user_subject,
            Action="update_dataset_metadata",
            DatasetId=entity_id,
            Timestamp=datetime.now(timezone.utc).isoformat(),
        )

        return {
            "status": "success",
            "message": f"Dataset {entity_id} metadata successfully updated.",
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