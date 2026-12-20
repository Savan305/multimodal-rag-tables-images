"""One shared helper for calling model services over REST.

Every external call goes through `post_json`, so every call has a timeout and
every failure becomes a short, human-readable `ProviderError`.
"""

from __future__ import annotations

from typing import Any, Optional

import requests

from backend.errors import ProviderError


def _error_text(response: requests.Response) -> str:
    """Pull the message out of an error body ({"error": "..."} or {"error": {"message": ...}})."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:200].strip()
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message", ""))[:300]
    if isinstance(error, str):
        return error[:300]
    return ""


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    service: str,
    timeout: float,
    headers: Optional[dict[str, str]] = None,
    connect_hint: str = "",
) -> dict[str, Any]:
    """POST JSON and return the JSON answer, or raise ProviderError with a clear message.

    `service` is only used in messages (for example "Ollama" or "Gemini").
    The URL is never put into messages for services that carry keys in headers.
    """
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise ProviderError(f"Could not connect to {service}. {connect_hint}".strip()) from exc
    except requests.exceptions.Timeout as exc:
        raise ProviderError(
            f"{service} did not answer within {timeout:.0f} seconds. "
            "It may be busy or the model may still be loading; try again."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ProviderError(f"Request to {service} failed: {type(exc).__name__}.") from exc

    if response.status_code >= 400:
        detail = _error_text(response)
        code = response.status_code
        if code == 429:
            raise ProviderError(
                f"{service} quota or rate limit reached (HTTP 429). Wait a bit or use another provider. {detail}".strip()
            )
        if code in (401, 403) or "api key" in detail.lower():
            raise ProviderError(
                f"{service} rejected the API key (HTTP {code}). Check the key in your .env file. {detail}".strip()
            )
        if code == 404:
            raise ProviderError(f"{service} could not find the model or endpoint (HTTP 404). {detail}".strip())
        raise ProviderError(f"{service} returned an error (HTTP {code}). {detail}".strip())

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(f"{service} returned an answer that is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise ProviderError(f"{service} returned an unexpected answer.")
    return data
