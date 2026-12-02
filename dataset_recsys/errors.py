"""Service errors in the common DataGEMS error format.

Raise ``ServiceError`` (or ``UpstreamServiceError`` for failures of a service
we call) anywhere in the code base. The API turns them into the common error
response in ``dataset_recsys.api.error_handlers``. This module has no FastAPI
dependency so ingestion and workflow code can use it too.

Never put raw exception text, hosts, URLs, file paths, SQL or credentials in
``message`` or ``context``: error bodies are forwarded outside the platform.
Log such details instead.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

SOURCE = "dataset-recsys"

Visibility = Literal["user", "system"]


class ServiceError(Exception):
    """An error with a stable code that the API returns in the common format."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        visibility: Visibility = "system",
        context: Optional[dict[str, Any]] = None,
        causes: Optional[list[dict[str, Any]]] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.visibility = visibility
        self.context = context
        self.causes = causes


def dataset_not_found(dataset_id: str) -> ServiceError:
    """The dataset is unknown to the recommender, or the caller cannot see it."""
    return ServiceError(
        status_code=404,
        code="DATASET_NOT_FOUND",
        message="The dataset does not exist or is not accessible.",
        visibility="user",
        context={"datasetId": dataset_id},
    )


def is_error_object(body: Any) -> bool:
    """True if ``body`` is an error object in the common DataGEMS format."""
    return (
        isinstance(body, dict)
        and isinstance(body.get("source"), str)
        and isinstance(body.get("code"), (str, int))
        and isinstance(body.get("message"), str)
    )


def causes_from_upstream(status_code: int, body: Any) -> list[dict[str, Any]]:
    """Build ``causes`` from a called service's error response.

    The called service's own error object comes first (with its ``statusCode``),
    followed by the entries of its ``causes`` unchanged, so the last entry is
    the initial cause. A body that is not a valid error object is not copied.
    """
    if not is_error_object(body):
        return []
    own = {key: value for key, value in body.items() if key != "causes"}
    own["statusCode"] = status_code
    nested = body.get("causes") or []
    return [own] + [cause for cause in nested if isinstance(cause, dict)]


class UpstreamServiceError(ServiceError):
    """A service we call failed. Returned as 424 (or 503/504 for network errors)."""

    def __init__(
        self,
        service: str,
        code: str,
        message: str,
        status_code: int = 424,
        upstream_status: Optional[int] = None,
        causes: Optional[list[dict[str, Any]]] = None,
    ):
        context: dict[str, Any] = {"service": service}
        if upstream_status is not None:
            context["statusCode"] = upstream_status
        super().__init__(
            status_code=status_code,
            code=code,
            message=message,
            visibility="system",
            context=context,
            causes=causes or None,
        )
        self.service = service
        self.upstream_status = upstream_status

    @classmethod
    def from_response(
        cls, service: str, code: str, upstream_status: int, body: Any, message: Optional[str] = None
    ) -> "UpstreamServiceError":
        """The service answered with an error status (4XX/5XX)."""
        return cls(
            service=service,
            code=code,
            message=message or f"{service} returned an error.",
            status_code=424,
            upstream_status=upstream_status,
            causes=causes_from_upstream(upstream_status, body),
        )

    @classmethod
    def unreachable(
        cls, service: str, code: str, timeout: bool = False, message: Optional[str] = None
    ) -> "UpstreamServiceError":
        """The service could not be reached or did not answer in time."""
        return cls(
            service=service,
            code=code,
            message=message or f"{service} is not reachable.",
            status_code=504 if timeout else 503,
        )

    @classmethod
    def invalid_response(cls, service: str, code: str, message: Optional[str] = None) -> "UpstreamServiceError":
        """The service answered, but not with what we expected."""
        return cls(
            service=service,
            code=code,
            message=message or f"{service} returned an invalid response.",
            status_code=502,
        )


def response_body(response: Any) -> Any:
    """Parse a ``requests``/``httpx`` response body as JSON, or return its text."""
    try:
        return response.json()
    except Exception:
        try:
            return response.text
        except Exception:
            return None
