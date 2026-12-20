"""Small set of errors the backend raises on purpose.

The API layer turns each of them into the right HTTP status code with the
message in FastAPI's `{"detail": "..."}` format.
"""

from __future__ import annotations


class BackendError(Exception):
    """Base class. `message` is always safe to show to the user."""

    status_code = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidPdfError(BackendError):
    """Not a PDF, corrupt, empty or encrypted (HTTP 400)."""

    status_code = 400


class FileTooLargeError(BackendError):
    """Upload bigger than MAX_UPLOAD_MB (HTTP 413)."""

    status_code = 413


class NotFoundError(BackendError):
    """Unknown document or file (HTTP 404)."""

    status_code = 404


class ProviderError(BackendError):
    """An external model service failed (not running, bad key, quota, timeout).

    Reported as HTTP 500 because the contract has no other server-side code.
    """

    status_code = 500
