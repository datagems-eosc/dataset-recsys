# DataGEMS Dataset Recommendation Service

## 1. Overview

The **Dataset-to-Dataset Recommendation Service** (Task T4.3, led by ARC) identifies and ranks relevant datasets given a query dataset, reducing manual effort in dataset discovery across the DataGEMS platform. Given query dataset metadata—such as title, description, and thematic domain—the engine produces a ranked list of related datasets displayed in the DataGEMS platform and available for consumption by other services.

### Role in DataGEMS and Use Cases

Beyond general dataset discovery across the DataGEMS platform, recommendation services are instantiated and demonstrated across DataGEMS use cases (higher education, lifelong learning, language, and weather), adapting inputs, retrieval strategies, and recommendation targets to each domain:

* **Higher Education (MathE — UC1T2):** Student-level adaptive quiz recommendation, recommending multiple-choice questions (MCQs) adapted to a student's performance history and target subtopics using MathE educational materials (PDFs and OCR-extracted text)
* **Dataset Profiles & Benchmarks:** Uses platform dataset profiles (`data/gems_datasets_metadata/`, containing title, description, thematic domain, publisher/source, and license) as well as utilities for the DataFinder benchmark (`data/datafinder/`) and MathE (`data/mathe/`)

---

## 2. Configuration & Deployment

### Configuration

* **Catalog & Model Service Settings:** Set `DMM_BASE_URL` to the target catalog (for example, the dev catalog prior to running dataset ingestion) and configure `SCAYLE_*` variables so dataset summaries and MathE document OCR run on the SCAYLE model service.

* **Legacy Backend Note:** Images up to `v0.4.47` used Amazon Bedrock for dataset summaries (and for OCR when `MATHE_OCR_BACKEND=bedrock`); later images do not read `MATHE_OCR_BACKEND` or `AWS_*` settings.

### Dev Deployment

1. Tag the verified source commit to build an API image via the [Docker publish workflow](https://github.com/datagems-eosc/dataset-recsys/actions/workflows/docker-publish.yml).


2. Update the image reference in the [dev deployment repository](https://github.com/datagems-eosc/dataset-recsys-deployment-dev) and roll it out to the dev API deployment while preserving existing cluster configuration and storage mounts.


3. Set `DMM_BASE_URL` and `SCAYLE_*` before running dataset ingestion.


4. Verify the deployment by checking `/dataset-recsys/health` for Qdrant connectivity and `/dataset-recsys/docs` for the served API reference, and test recommendation requests using the [MathE testing guide](mathe_recsys_testing.md).



### Production Deployment

1. **Prepare Code:** Clone [`datagems-eosc/dataset-recsys`](https://github.com/datagems-eosc/dataset-recsys/tree/main) and [`datagems-eosc/dataset-recsys-deployment-prod`](https://github.com/datagems-eosc/dataset-recsys-deployment-prod), then commit and push your tag:


```bash
git add .
git commit -m "your commit message"
git push
git tag vx.y.z
git push origin vx.y.z

```


2. **Build Image:** Track the image build in the [GitHub Actions tab](https://github.com/datagems-eosc/dataset-recsys/actions) until complete.


3. **Update Deployment Repo:** Switch to `main` and pull the latest changes in your local deployment checkout:


```bash
git checkout main
git pull

```


4. **Update API Image Tag:** In `deployment_api/dataset-recsys-api.deployment.yaml` (around line 31), update the image tag to match your release:


```yaml
image: ghcr.io/datagems-eosc/dataset-recsys-api:{tag}

```


5. **Apply to Cluster:** Point `KUBECONFIG` to your kubeconfig file and apply the manifest:


```bash
export KUBECONFIG=~/path/to/.kubeconfig
kubectl apply -f dataset-recsys-api.deployment.yaml

```


6. **Monitor Rollout:** Watch the pods until the new pod is running and the previous one terminates:


```bash
kubectl get pods -n athenarc -l app=dataset-recsys-api -o wide

```

---

## 3. API Reference

All endpoints are served under the `/dataset-recsys` prefix. Interactive OpenAPI/Swagger documentation is available at `/dataset-recsys/docs` on a running instance.

### Authentication & Authorization

* **Bearer Token:** All recommendation, management, and MathE endpoints require an OAuth2 Bearer token.

* **Role-Based Access Control (RBAC):** Endpoints enforce role requirements via token claims (`dg_user`, `dg_admin`, `dg_dataset-curator`, `dg_system`, `user`).

* **Dataset-Level Grants:** Standard users (`dg_user`) must hold the `dg_ds-browse` grant on the source dataset (and any returned recommended datasets) for DataGEMS recommendations, or entity-level authorization for the MathE dataset (`9b25bc46-8bd3-4f7f-94b4-52dbc38c130f`). Privileged roles bypass per-entity grant checks.

### DataGEMS Dataset Recommendation

Endpoints for retrieving dataset-to-dataset recommendations (`application="ds2ds"`).

| Method | Path | Role Required | Summary |
| --- | --- | --- | --- |
| `POST` | `/dataset-recsys/recommend` | `dg_user` | Retrieve top-`n` related datasets for a seed dataset ID. |
| `POST` | `/dataset-recsys/recommend/ap` | `dg_user` | Enrich an Analytical Pattern (AP) JSON graph with top-`n` recommended `sc:Dataset` nodes and ranked output edges.|

#### `POST /dataset-recsys/recommend`

* **Query Parameters:**
    * `entity_id` (`string`, required): The seed dataset identifier.
    * `n` (`integer`, optional, default `10`, must be greater than `0`): Maximum number of recommended datasets to return.

* **Responses:**
    * `200 OK`: Returns `{"entity_id": "...", "recommendations": [{"entity_id": "..."}]}`.
    * `201 Created`: The dataset exists in the catalog, but has no precomputed recommendations (`recommendations: []`).
    * `401 Unauthorized` / `403 Forbidden`: Missing/invalid token, missing `dg_user` role, or missing `dg_ds-browse` permission on `entity_id`.
    * `404 Not Found`: `entity_id` does not exist in Qdrant.
    * `422 Unprocessable Entity`: Blank or missing `entity_id`.

#### `POST /dataset-recsys/recommend/ap`

* **Request Body:** Analytical Pattern (AP) JSON graph containing an operator node and an incoming `input` edge pointing to the seed dataset.

* **Behavior:** Extracts `entity_id` and `n` from the AP operator, runs dataset recommendation, injects recommended `sc:Dataset` nodes, and links them via ranked output edges.

* **Responses:**
    * `200 OK`: Enriched Analytical Pattern JSON graph.
    * `403 Forbidden`: Insufficient permissions.
    * `422 Unprocessable Entity`: Malformed AP graph (e.g., missing operator or missing input edge).

### DataGEMS Dataset Management

Administrative endpoints for synchronizing dataset embeddings and recommendation indices from MoMa (`application="ds2ds"`). All endpoints require one of: `dg_admin`, `dg_dataset-curator`, or `dg_system`, except `/dataset/exist` (see below).

| Method | Path | Parameters / Body | Summary |
| --- | --- | --- | --- |
| `POST` | `/dataset-recsys/dataset/add` | Query: `entity_id` (`string`, required) | Fetches metadata from MoMa, builds embeddings, stores in Qdrant, and updates recommendations. Returns `"status": "ignored"` if already present. |
| `POST` | `/dataset-recsys/dataset/update_metadata` | Query: `entity_id` (`string`, required) | Fetches latest MoMa metadata, removes existing entry/references, and re-indexes the dataset. Returns `404` if not currently registered. |
| `POST` | `/dataset-recsys/dataset/remove` | Query: `entity_id` (`string`, required) | Deletes the dataset embedding, its recommendation list, and references to it in other recommendation lists. Returns `404` if not found. |
| `POST` | `/dataset-recsys/dataset/exist` | JSON Body: `list[str]` (e.g., `["ds_123", "ds_456"]`) | Batch check returning a `{ "<entity_id>": <bool> }` map indicating presence in Qdrant. **Exception to the roles above:** any `dg_user` may call it; for non-privileged users, IDs without a `dg_ds-browse` grant are reported as `false`. |

### MathE Recommendation Service

Endpoints for the Higher Education use case (UC1T2), recommending documents and videos for MathE questions and managing the MathE catalog sync. All endpoints require one of: `user`, `dg_user`, or `dg_system`.

| Method | Path | Summary |
| --- | --- | --- |
| `POST` | `/dataset-recsys/mathe/recommend/documents` | Recommend document teaching materials from the question's curricular pool. |
| `POST` | `/dataset-recsys/mathe/recommend/videos` | Recommend video lessons and reviews from the question's curricular pool. |
| `POST` | `/dataset-recsys/mathe/sync` | Trigger background incremental sync, OCR, and embedding for new/removed MathE materials. |
| `POST` | `/dataset-recsys/mathe/sync/rebuild` | Trigger background full rebuild (re-OCR all documents, transcribe pending videos, re-embed all materials). |
| `GET` | `/dataset-recsys/mathe/status` | Inspect sync state (`never_run`, `running`, `stale`, `completed`, `failed`), timestamps, OCR counts, and registry gaps.|

#### Recommendation Endpoints (`/recommend/documents` & `/recommend/videos`)

* **Request Body (`MatheRecsRequest`):**
    * `question_id` (`string`, required, must parse as integer): The MathE question ID.
    * `question` (`string`, required): The question text.
    * `n` (`integer`, optional): Number of recommendations to return.

* **Behavior & Responses:**
    * Uses precomputed rankings when enabled and valid, falling back to live curricular/video pool ranking.

    * `200 OK`: Returns `{"question_id": "...", "recommendations": [{"material_id": "..."}]}`. Returns an empty `recommendations` list if the question ID is unknown or no eligible materials have a ranking signal.

    * `403 Forbidden`: User lacks authorization for the MathE dataset.

    * `422 Unprocessable Entity`: Missing `question`, missing `question_id`, or non-integer `question_id`.

#### Sync & Status Endpoints (`/sync`, `/sync/rebuild`, `/status`)

* **`POST /sync` & `POST /sync/rebuild`:** Execute asynchronously via FastAPI `BackgroundTasks` and immediately return `200 OK` with `"status": "Accepted"`.

* **`GET /status`:** Returns `sync_status` (marked `"stale"` if `"running"` with a heartbeat older than 30 minutes), `last_sync_started_at`, `last_sync_heartbeat_at`, `last_sync_completed_at`, `ranking_refresh`, material counts (`total_materials`, `ocr_completed_materials`, `ocr_pending_materials`), `ocr_failed_material_ids`, `video_registry_gaps`, `document_registry_gaps`, and `embeddings_created`.

### Service Health & Diagnostics

Unauthenticated endpoints for liveness, readiness, and Qdrant inspection.

| Method | Path | Summary |
| --- | --- | --- |
| `GET` | `/dataset-recsys/` | Basic liveness check (`{"status": "ok", "message": "Dataset Recommendation Service is running."}`). |
| `GET` | `/dataset-recsys/health` | Readiness check verifying Qdrant connectivity (`200 OK` with `{"status": "ok", "qdrant": "connected"}`, or `503 Service Unavailable`). |
| `GET` | `/dataset-recsys/debug/schema` | Returns an overview of the Qdrant vector storage collections and schema.|

### OpenAPI Specification

Generated from the running service:

[OAD(https://app.datagems.eu/dataset-recsys/openapi.json)]

## 4. Contact

Task T4.3 (Dataset Recommendation) is led by **Athena Research Center (ARC)** within the **DataGEMS** project.

Emails:
- seleftheraki@athenarc.gr
- k.mparmparousis@athenarc.gr
