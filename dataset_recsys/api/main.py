import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.logging.logging_config import (
    correlation_id_middleware,
    request_response_logging_middleware,
    setup_logging,
)
from dataset_recsys.api.routes.datagems import router as datagems_router
from dataset_recsys.api.routes.health import router as health_router
from dataset_recsys.api.routes.mathe import router as mathe_router
from dataset_recsys.api.routes.datagems_admin import router as datagems_admin_router

setup_logging()
logger = structlog.get_logger(__name__)

app = FastAPI(
    openapi_url="/dataset-recsys/openapi.json",
    docs_url="/dataset-recsys/docs",
    redoc_url="/dataset-recsys/redoc",
)

# --- Middleware ---
app.middleware("http")(request_response_logging_middleware)
app.middleware("http")(correlation_id_middleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routers ---
app.include_router(datagems_router)
app.include_router(mathe_router)
app.include_router(datagems_admin_router)
app.include_router(health_router)


# --- Exception Handlers ---
# Every 4XX/5XX is returned in the common DataGEMS error format.
register_error_handlers(app)


# ===========================
# LOCAL DEVELOPMENT GUIDE
# ===========================

# 1. Ensure Kubernetes access is configured
# If you previously set a wrong KUBECONFIG, unset it:
# unset KUBECONFIG
#
# Check available contexts:
# kubectl config get-contexts
# kubectl config current-context

# 2. Make sure you are connected to the required VPN/network
# (cluster is on private IP, e.g., 172.x.x.x)

# 3. Find the current Redis pod
# kubectl get pods -n athenarc | grep dataset-recsys-redis
#
# Example output:
# dataset-recsys-redis-66d8f4c4b4-p9bc2

# 4. Port-forward Redis (use CURRENT pod name)
# kubectl port-forward pod/<REDIS_POD_NAME> -n athenarc 6380:6379
#
# Example:
# kubectl port-forward pod/dataset-recsys-redis-66d8f4c4b4-p9bc2 -n athenarc 6380:6379

# (Optional) Prefer service if available (more stable than pod names):
# kubectl get svc -n athenarc | grep redis
# kubectl port-forward svc/dataset-recsys-redis -n athenarc 6380:6379

# 5. Test Redis connection
# redis-cli -p 6380
# PING  -> should return PONG

# ===========================
# RUN THE API
# ===========================

# Activate environment
# conda activate <env_name>

# Run the API
# OIDC_AUDIENCE=dataset-recsys-api REDIS_HOST=localhost REDIS_PORT=6380 uvicorn dataset_recsys.api.main:app --reload

# Open docs:
# http://127.0.0.1:8000/dataset-recsys/docs
# http://127.0.0.1:8000/dataset-recsys/redoc

# ===========================
# TEST ENDPOINTS
# ===========================

# Health check
# curl -X GET "http://127.0.0.1:8000/dataset-recsys/health" -v

#
# Set DATASET_ID to the ID of any dataset onboarded in your environment:
# DATASET_ID=<dataset id>
#
# To obtain a Bearer token (valid for a few minutes), run:
# TOKEN=$(curl --location "$DATAGEMS_AUTH_URL" \
#   --header 'Content-Type: application/x-www-form-urlencoded' \
#   --data-urlencode "grant_type=password" \
#   --data-urlencode "client_id=$DATAGEMS_CLIENT_ID" \
#   --data-urlencode "username=$DATAGEMS_USER" \
#   --data-urlencode "password=$DATAGEMS_PASSWORD" \
#   --data-urlencode "scope=$DATAGEMS_SCOPE" | jq -r '.access_token')
#
# Then call the API with:
# curl -X POST "http://127.0.0.1:8000/dataset-recsys/recommend?entity_id=$DATASET_ID&n=5" \
#      -H "Authorization: Bearer $TOKEN"

# curl -X POST "http://127.0.0.1:8000/dataset-recsys/recommend/ap" \
#   -H "Authorization: Bearer $TOKEN" \
#   -H "Content-Type: application/json" \
#   -d @dataset_recsys/api/api_docs/ap_request_example.json

# MathE recommendations
# curl -X POST "http://127.0.0.1:8000/dataset-recsys/mathe/recommend/documents" \
#   -H "Authorization: Bearer $TOKEN" \
#   -H "Content-Type: application/json" \
#   -d '{"question_id":"82","question":"Differentiate y = (2x^3 - 5x)^5.","n":5}'
