import logging
import sys
import time
import uuid
from contextvars import ContextVar

import structlog
from fastapi import Request, Response
from structlog.types import EventDict, Processor

correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default=None)

# Header that carries the correlation ID in requests and responses.
CORRELATION_HEADER = "x-tracking-correlation"


async def request_response_logging_middleware(request: Request, call_next):
    """
    FastAPI middleware to log the details of every incoming request and its response.
    """
    health_check_paths = ["/", "/health"]
    if request.url.path in health_check_paths:
        return await call_next(request)

    log = structlog.get_logger(__name__)
    start_time = time.time()

    try:
        response: Response = await call_next(request)
        process_time = (time.time() - start_time) * 1000
        status_code = response.status_code
        response_size = 0
        if "content-length" in response.headers:
            response_size = int(response.headers["content-length"])

        log_level = "info"
        if status_code >= 500:
            log_level = "error"
        elif status_code >= 400:
            log_level = "warning"

        log.log(
            getattr(logging, log_level.upper()),
            "http_request_finished",
            RequestMethod=request.method,
            RequestPath=str(request.url),
            StatusCode=status_code,
            ProcessTimeMS=round(process_time, 2),
            ResponseSize=response_size,
        )

    except Exception as e:
        process_time = (time.time() - start_time) * 1000
        log.error(
            "http_request_unhandled_exception",
            RequestMethod=request.method,
            RequestPath=str(request.url),
            ProcessTimeMS=round(process_time, 2),
            exc_info=e,
        )
        raise

    return response


def get_correlation_id() -> str | None:
    """Returns the current correlation ID."""
    return correlation_id_var.get()


def correlation_headers() -> dict[str, str]:
    """Header that passes the current correlation ID on to another service.

    Add it to every call to another platform service, so the services called
    log the same ID as this one. Empty outside a request (for example in a
    command-line batch job), where there is no ID to pass on.
    """
    correlation_id = get_correlation_id()
    return {CORRELATION_HEADER: correlation_id} if correlation_id else {}


async def correlation_id_middleware(request: Request, call_next):
    """
    FastAPI middleware to extract or generate a correlation ID
    and store it in a context variable for the request's lifetime.
    """
    correlation_id = request.headers.get(CORRELATION_HEADER)
    if not correlation_id:
        correlation_id = str(uuid.uuid4())

    # Also kept on the request so exception handlers that run outside this
    # middleware can put the same ID in the error body.
    request.state.correlation_id = correlation_id
    token = correlation_id_var.set(correlation_id)
    try:
        response: Response = await call_next(request)
        response.headers[CORRELATION_HEADER] = correlation_id
        return response
    finally:
        correlation_id_var.reset(token)


def datagems_log_formatter(_, __, event_dict: EventDict) -> EventDict:
    formatted_event = {}
    formatted_event["@t"] = event_dict.pop("timestamp", None)
    formatted_event["@mt"] = event_dict.pop("event", None)
    # structlog.stdlib.add_log_level stores the level under "level".
    level = event_dict.pop("log_level", None) or event_dict.pop("level", "info")
    formatted_event["@l"] = level.capitalize()
    correlation_id_obj = event_dict.pop("correlation_id", None)
    if callable(correlation_id_obj):
        formatted_event["DGCorrelationId"] = correlation_id_obj()
    else:
        formatted_event["DGCorrelationId"] = correlation_id_obj
    formatted_event["SourceContext"] = event_dict.pop("logger", None)
    formatted_event.update(event_dict)
    return formatted_event


def datagems_log_formatter_cf2(_, __, event_dict: EventDict) -> EventDict:
    """
    A structlog processor to format log entries into the json-cf-2 format.
    """
    logger_name = event_dict.get("logger")
    if logger_name == "accounting":
        event_dict["SourceContext"] = "accounting"
    else:
        event_dict["SourceContext"] = logger_name

    event_dict["Timestamp"] = event_dict.pop("timestamp", None)
    event_dict["Message"] = event_dict.pop("event", None)
    # structlog.stdlib.add_log_level stores the level under "level".
    level = event_dict.pop("log_level", None) or event_dict.pop("level", "info")
    event_dict["LogLevel"] = level.capitalize()

    correlation_id_obj = event_dict.pop("correlation_id", None)
    if callable(correlation_id_obj):
        event_dict["DGCorrelationId"] = correlation_id_obj()
    else:
        event_dict["DGCorrelationId"] = correlation_id_obj

    event_dict.pop("logger", None)

    return event_dict


def setup_logging():
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        # Render exc_info as a traceback string; without it JSON logs lose tracebacks.
        structlog.processors.format_exc_info,
        datagems_log_formatter_cf2,
    ]
    structlog.configure(
        processors=shared_processors
        + [
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    structlog.contextvars.bind_contextvars(
        correlation_id=get_correlation_id,
        Application="dataset-recommendation-api",
    )