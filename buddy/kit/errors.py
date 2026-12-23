"""The error envelope and its HTTP mapping. Never HTTP 200 with an error inside."""

from __future__ import annotations

HTTP_STATUS: dict[str, int] = {
    "INVALID_INPUT": 400,
    "UNSUPPORTED_OPERATION": 400,
    "UNAUTHENTICATED": 401,
    "ACCESS_DENIED": 403,
    "CONSENT_REQUIRED": 403,
    "NOT_FOUND": 404,
    "CONFLICT": 409,
    "RATE_LIMITED": 429,
    "QUOTA_EXCEEDED": 429,
    "UPSTREAM_INVALID": 502,
    "UNAVAILABLE": 503,
    "NOT_CONFIGURED": 503,
    "TIMEOUT": 504,
    "INTERNAL_ERROR": 500,
}


class BuddyError(Exception):
    """Raise this anywhere; the app turns it into `{error_code, message, request_id}`.

    The message must be safe to show a person (no stack traces, no secrets).
    """

    def __init__(self, code: str, message: str) -> None:
        if code not in HTTP_STATUS:
            raise ValueError(f"unknown error code {code}")
        super().__init__(message)
        self.code = code
        self.message = message

    @property
    def status(self) -> int:
        return HTTP_STATUS[self.code]


def error_body(code: str, message: str, request_id: str | None) -> dict:
    return {"error_code": code, "message": message, "request_id": request_id}
