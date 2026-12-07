# API Reference

All endpoints are served under the `/dataset-recsys` prefix. Interactive OpenAPI/Swagger documentation is available at `/dataset-recsys/docs` on a running instance.

## Authentication & Authorization

* **Bearer Token:** All recommendation, management, and MathE endpoints require an OAuth2 Bearer token.

* **Role-Based Access Control (RBAC):** Endpoints enforce role requirements via token claims (`dg_user`, `dg_admin`, `dg_dataset-curator`, `dg_system`).

* **Dataset-Level Grants:** Standard users (`dg_user`) must hold the `dg_ds-browse` grant on the source dataset (and any returned recommended datasets) for DataGEMS recommendations. MathE read endpoints check the grants on their registered sources as described below. `dg_admin` and `dg_system` bypass per-entity grant checks. Curator reads also require the applicable browse grants.

## DataGEMS Dataset Recommendation

Endpoints for retrieving dataset-to-dataset recommendations (`application="ds2ds"`).

| Method | Path | Role Required | Summary |
| --- | --- | --- | --- |
| `POST` | `/dataset-recsys/recommend` | `dg_user` | Retrieve top-`n` related datasets for a seed dataset ID. |
| `POST` | `/dataset-recsys/recommend/ap` | `dg_user` | Enrich an Analytical Pattern (AP) JSON graph with top-`n` recommended `sc:Dataset` nodes and ranked output edges.|

### `POST /dataset-recsys/recommend`

* **Query Parameters:**
    * `entity_id` (`string`, required): The seed dataset identifier.
    * `n` (`integer`, optional, default `10`, must be greater than `0`): Maximum number of recommended datasets to return.

* **Responses:**
    * `200 OK`: Returns `{"entity_id": "...", "recommendations": [{"entity_id": "..."}]}`.
    * `201 Created`: The dataset exists in the catalog, but has no precomputed recommendations (`recommendations: []`).
    * `401 Unauthorized` / `403 Forbidden`: Missing/invalid token, missing `dg_user` role, or missing `dg_ds-browse` permission on `entity_id`.
    * `404 Not Found`: `entity_id` does not exist in Qdrant.
    * `422 Unprocessable Entity`: Blank or missing `entity_id`.

### `POST /dataset-recsys/recommend/ap`

* **Request Body:** Analytical Pattern (AP) JSON graph containing an operator node and an incoming `input` edge pointing to the seed dataset.

* **Behavior:** Extracts `entity_id` and `n` from the AP operator, runs dataset recommendation, injects recommended `sc:Dataset` nodes, and links them via ranked output edges.

* **Responses:**
    * `200 OK`: Enriched Analytical Pattern JSON graph.
    * `403 Forbidden`: Insufficient permissions.
    * `422 Unprocessable Entity`: Malformed AP graph (e.g., missing operator or missing input edge).

## DataGEMS Dataset Management

Administrative endpoints for synchronizing dataset embeddings and recommendation indices from MoMa (`application="ds2ds"`). All endpoints require one of: `dg_admin`, `dg_dataset-curator`, or `dg_system`, except `/dataset/exist` (see below).

| Method | Path | Parameters / Body | Summary |
| --- | --- | --- | --- |
| `POST` | `/dataset-recsys/dataset/add` | Query: `entity_id` (`string`, required) | Fetches metadata from MoMa, builds embeddings, stores in Qdrant, and updates recommendations. Returns `"status": "ignored"` if already present. |
| `POST` | `/dataset-recsys/dataset/update_metadata` | Query: `entity_id` (`string`, required) | Fetches latest MoMa metadata, removes existing entry/references, and re-indexes the dataset in the background (poll `/dataset/status`). Returns `404` if not currently registered, `in_progress` if an add or update for it is already running. |
| `POST` | `/dataset-recsys/dataset/remove` | Query: `entity_id` (`string`, required) | Deletes the dataset embedding, its recommendation list, and references to it in other recommendation lists. Returns `404` if not found. |
| `POST` | `/dataset-recsys/dataset/exist` | JSON Body: `list[str]` (e.g., `["ds_123", "ds_456"]`) | Batch check returning a `{ "<entity_id>": <bool> }` map indicating presence in Qdrant. **Exception to the roles above:** any `dg_user` may call it; for non-privileged users, IDs without a `dg_ds-browse` grant are reported as `false`. |

## MathE Recommendation Service

Endpoints for the Higher Education use case (UC1T2), recommending documents and videos for MathE questions and managing the MathE catalog sync. Video recommendations require browse access to the registered relational dataset. Document recommendations and status require browse access to both registered datasets because they use relational records and document data. Normal reads require `dg_user` or curator access in addition to the grants. Admin and system clients bypass the grant check. `/sync` and `/sync/rebuild` require `dg_admin`, `dg_dataset-curator` or `dg_system`. Initial source registration requires `dg_admin` or `dg_system`.

| Method | Path | Summary |
| --- | --- | --- |
| `POST` | `/dataset-recsys/mathe/recommend/documents` | Recommend document teaching materials from the question's curricular pool. |
| `POST` | `/dataset-recsys/mathe/recommend/videos` | Recommend video lessons and reviews from the question's curricular pool. |
| `POST` | `/dataset-recsys/mathe/sync` | Trigger background incremental sync, OCR, and embedding for new/removed MathE materials. |
| `POST` | `/dataset-recsys/mathe/sync/rebuild` | Trigger background full rebuild (re-OCR all documents, transcribe pending videos, re-embed all materials). |
| `GET` | `/dataset-recsys/mathe/status` | Inspect sync state (`never_run`, `running`, `stale`, `completed`, `failed`), timestamps, OCR counts, and registry gaps.|

### Recommendation Endpoints (`/recommend/documents` & `/recommend/videos`)

* **Request Body (`MatheRecsRequest`):**
    * `question_id` (`string`, required, must parse as integer): The MathE question ID.
    * `question` (`string`, required): The question text.
    * `n` (`integer`, optional): Number of recommendations to return.

* **Behavior & Responses:**
    * Uses precomputed rankings when enabled and valid, falling back to live curricular/video pool ranking.

    * `200 OK`: Returns `{"question_id": "...", "recommendations": [{"material_id": "..."}]}`. Returns an empty `recommendations` list if the question ID is unknown or no eligible materials have a ranking signal.

    * `403 Forbidden`: The caller lacks one or more required browse grants.
    * `503 Service Unavailable`: A caller with at least one dataset browse grant reached the binding check, but the catalog has no valid binding. Callers with no browse grants receive `403`. Admin and system clients bypass the binding and grant checks for reads.

    * `422 Unprocessable Entity`: Missing `question`, missing `question_id`, or non-integer `question_id`.

### Sync & Status Endpoints (`/sync`, `/sync/rebuild`, `/status`)

* **`POST /sync` & `POST /sync/rebuild`:** Execute asynchronously via FastAPI `BackgroundTasks` and immediately return `200 OK` with `"status": "Accepted"`.
* **Initial registration:** An admin or system client sends a JSON body to `POST /sync/rebuild` with the UUID fields `document_dataset_id` and `relational_dataset_id`. These IDs come from the trusted onboarding request. The service validates the MoMa sources and saves the binding after a successful full rebuild. An existing binding cannot be reassigned to different datasets on the same index. Subsequent sync and rebuild requests may omit the body.

* **`GET /status`:** Returns `sync_status` (marked `"stale"` if `"running"` with a heartbeat older than 30 minutes), `last_sync_started_at`, `last_sync_heartbeat_at`, `last_sync_completed_at`, `ranking_refresh`, material counts (`total_materials`, `ocr_completed_materials`, `ocr_pending_materials`), `ocr_failed_material_ids`, `video_registry_gaps`, `document_registry_gaps`, and `embeddings_created`.

## Service Health & Diagnostics

Liveness and readiness endpoints are public. `/debug/schema` requires a token with `dg_admin` or `dg_system`.

| Method | Path | Summary |
| --- | --- | --- |
| `GET` | `/dataset-recsys/` | Basic liveness check (`{"status": "ok", "message": "Dataset Recommendation Service is running."}`). |
| `GET` | `/dataset-recsys/health` | Readiness check verifying Qdrant connectivity (`200 OK` with `{"status": "ok", "version": "v1.0.0", "qdrant": "connected"}`, where `version` is the image's git tag, or `503 Service Unavailable`). |
| `GET` | `/dataset-recsys/debug/schema` | Returns an overview of the Qdrant vector storage collections and schema.|

## Error Responses

Every `4XX` and `5XX` response uses the common DataGEMS error format:

```json
{
  "source": "dataset-recsys",
  "code": "DATASET_NOT_FOUND",
  "visibility": "user",
  "message": "The dataset does not exist or is not accessible.",
  "context": {"datasetId": "<dataset id>"},
  "correlationId": "<correlation id>"
}
```

* `visibility: user` messages are written for end users and can be shown as they are. `system` messages are for the calling service.
* `correlationId` is taken from the `x-tracking-correlation` request header (or generated) and returned in the same response header. Internal details are logged under it and never returned.
* When a service we call fails, the response is `424` (or `502`/`503`/`504`), and `causes` lists that service's error object with its `statusCode`, followed by its own `causes`. The last entry is the initial cause. Bodies that are not valid error objects are not copied.

| Code | HTTP status | Visibility | Meaning | What the caller can do |
| --- | --- | --- | --- | --- |
| `VALIDATION_ERROR` | 422 | user | A query parameter or body field is missing or invalid. `context.errors` lists each `field` and `message`. | Fix the listed fields and retry. |
| `INVALID_REQUEST` | 422 | user | The request is well-formed but its content is invalid (e.g. empty ID, malformed AP graph). | Fix the request as the message describes. |
| `BAD_REQUEST` | 400 | user | The request cannot be processed. | Fix the request. |
| `AUTHENTICATION_REQUIRED` | 401 | user | The access token is missing, invalid or expired. | Obtain a new token and retry. |
| `FORBIDDEN` | 403 | user | The caller lacks the required role or `dg_ds-browse` grant. | Request access to the dataset. |
| `DATASET_NOT_FOUND` | 404 | user | The dataset is not in the recommender (or MoMa), or the caller cannot see it. `context.datasetId` names it. | Check the ID; add the dataset first if it is new. |
| `NOT_FOUND` | 404 | user | Another requested resource does not exist. | Check the request. |
| `ROUTE_NOT_FOUND` | 404 | system | No endpoint exists at this path. | Check the URL and API version. |
| `METHOD_NOT_ALLOWED` | 405 | system | The endpoint does not accept this HTTP method. | Use the documented method. |
| `MATHE_CATALOG_UNBOUND` | 409 | user | No MathE source binding is registered. | Register the source datasets with a full rebuild. |
| `MATHE_CATALOG_SOURCE_CONFLICT` | 409 | user | The MathE index is already bound to different datasets. | Use the bound source datasets or provision a separate index. |
| `MOMA_ERROR` | 424 | system | MoMa returned an error. `causes` holds MoMa's error. | Retry later; if it persists, check MoMa. |
| `MOMA_UNAVAILABLE` | 503 / 504 | system | MoMa could not be reached or timed out. | Retry later. |
| `MOMA_INVALID_RESPONSE` | 502 | system | MoMa answered with an unreadable response. | Report it with the `correlationId`. |
| `SCAYLE_AUTH_FAILED` | 424 | system | The service could not log in to the SCAYLE model service. | Operators: check the SCAYLE credentials and restart the pod. |
| `SCAYLE_ERROR` | 424 | system | SCAYLE returned an error for a summary or OCR request. | Retry later. |
| `SCAYLE_UNAVAILABLE` | 503 / 504 | system | SCAYLE could not be reached or timed out. | Retry later. |
| `GATEWAY_ERROR` | 424 | system | The DataGEMS Gateway failed while checking the caller's dataset grants. `causes` holds its error. No access is granted. | Retry later. |
| `GATEWAY_UNAVAILABLE` | 503 / 504 | system | The Gateway could not be reached or timed out during the grant check. | Retry later. |
| `GATEWAY_INVALID_RESPONSE` | 502 | system | The Gateway answered the grant check with an unreadable response. | Report it with the `correlationId`. |
| `AUTH_PROVIDER_ERROR` | 424 / 503 | system | The identity provider failed while validating the token. | Retry later. |
| `SERVICE_UNAVAILABLE` | 503 | system | The service or its vector store is not ready (`/health`). | Retry later. |
| `INTERNAL_ERROR` | 500 | system | An unexpected error occurred. | Retry; if it persists, report the `correlationId`. |

## OpenAPI Specification

Generated from the FastAPI application at the `v1.0.0` release tag. The [OpenAPI JSON](openapi-v1.0.0.json) is also available for download.

[OAD(openapi-v1.0.0.json)]
