"""Exception handlers that return every 4XX/5XX in the common DataGEMS format.

Body: ``source``, ``code``, ``visibility``, ``message``, optional ``context``
and ``causes``, and ``correlationId``. Internal details (exception text,
hosts, paths) are logged under the correlation ID, never returned.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from dataset_recsys.api.logging.exceptions import FailedDependencyException
from dataset_recsys.api.logging.logging_config import (
    CORRELATION_HEADER,
    get_correlation_id,
)
from dataset_recsys.errors import (
    SOURCE,
    ServiceError,
    UpstreamServiceError,
    causes_from_upstream,
)

logger = structlog.get_logger(__name__)

GENERIC_SERVER_MESSAGE = "An unexpected error occurred. Please try again later."

# Status codes raised as plain HTTPException, mapped to stable codes.
# (code, visibility, default message used when no detail is given or for 5XX)
HTTP_STATUS_CODES: dict[int, tuple[str, str, str]] = {
    400: ("BAD_REQUEST", "user", "The request is invalid."),
    401: ("AUTHENTICATION_REQUIRED", "user", "Authentication is required or the access token is invalid."),
    403: ("FORBIDDEN", "user", "You do not have permission to perform this action."),
    404: ("NOT_FOUND", "user", "The requested resource was not found."),
    405: ("METHOD_NOT_ALLOWED", "system", "The HTTP method is not allowed for this endpoint."),
    422: ("INVALID_REQUEST", "user", "The request is invalid."),
    503: ("SERVICE_UNAVAILABLE", "system", "The service is temporarily unavailable."),
}


def correlation_id_for(request: Request) -> str:
    """The request's correlation ID, from the middleware, the header, or a new one."""
    state_id = getattr(request.state, "correlation_id", None)
    return state_id or get_correlation_id() or request.headers.get(CORRELATION_HEADER) or str(uuid.uuid4())


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    visibility: str,
    context: Optional[dict[str, Any]] = None,
    causes: Optional[list[dict[str, Any]]] = None,
    headers: Optional[dict[str, str]] = None,
) -> JSONResponse:
    correlation_id = correlation_id_for(request)
    body: dict[str, Any] = {
        "source": SOURCE,
        "code": code,
        "visibility": visibility,
        "message": message,
    }
    if context:
        body["context"] = context
    if causes:
        body["causes"] = causes
    body["correlationId"] = correlation_id
    response_headers = dict(headers or {})
    response_headers[CORRELATION_HEADER] = correlation_id
    return JSONResponse(status_code=status_code, content=body, headers=response_headers)


async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    log = logger.warning if exc.status_code < 500 and not isinstance(exc, UpstreamServiceError) else logger.error
    log(
        "service_error",
        ErrorCode=exc.code,
        StatusCode=exc.status_code,
        UpstreamService=getattr(exc, "service", None),
        UpstreamStatus=getattr(exc, "upstream_status", None),
        exc_info=exc.__cause__ or exc.__context__,
    )
    return error_response(
        request, exc.status_code, exc.code, exc.message, exc.visibility, exc.context, exc.causes
    )


async def failed_dependency_handler(request: Request, exc: FailedDependencyException) -> JSONResponse:
    """The OIDC provider (token validation) failed."""
    logger.error(
        "upstream_error",
        UpstreamService=exc.source,
        UpstreamStatus=exc.downstream_status_code,
        Detail=exc.detail,
    )
    unreachable = exc.downstream_status_code == 503 and not exc.downstream_payload
    return error_response(
        request,
        status_code=503 if unreachable else 424,
        code="AUTH_PROVIDER_ERROR",
        message="The authentication service failed.",
        visibility="system",
        context={"service": exc.source, "statusCode": exc.downstream_status_code},
        causes=causes_from_upstream(exc.downstream_status_code, exc.downstream_payload),
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    status_code = exc.status_code
    headers = getattr(exc, "headers", None)

    # 404 raised by the router itself: no endpoint matched the path.
    if status_code == 404 and request.scope.get("route") is None:
        return error_response(
            request, 404, "ROUTE_NOT_FOUND", "The requested endpoint does not exist.", "system", headers=headers
        )

    code, visibility, default_message = HTTP_STATUS_CODES.get(
        status_code,
        (f"HTTP_{status_code}", "system", GENERIC_SERVER_MESSAGE if status_code >= 500 else "The request failed."),
    )

    if status_code >= 500:
        # Server-side details may be internal: log them, return a generic message.
        logger.error("http_error", StatusCode=status_code, Detail=str(exc.detail))
        message = default_message if status_code in HTTP_STATUS_CODES else GENERIC_SERVER_MESSAGE
        if status_code not in HTTP_STATUS_CODES:
            code = "INTERNAL_ERROR"
    else:
        message = exc.detail if isinstance(exc.detail, str) and exc.detail else default_message

    return error_response(request, status_code, code, message, visibility, headers=headers)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Field locations and messages only; the submitted values are not echoed back.
    errors = [
        {
            "field": ".".join(str(part) for part in err.get("loc", [])),
            "message": err.get("msg", ""),
        }
        for err in exc.errors()
    ]
    return error_response(
        request,
        422,
        "VALIDATION_ERROR",
        "The request is invalid. See context.errors for the fields to fix.",
        "user",
        context={"errors": errors},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_exception",
        RequestMethod=request.method,
        RequestPath=request.url.path,
        exc_info=exc,
    )
    return error_response(request, 500, "INTERNAL_ERROR", GENERIC_SERVER_MESSAGE, "system")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, service_error_handler)
    app.add_exception_handler(FailedDependencyException, failed_dependency_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
