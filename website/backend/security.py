"""Security controls: constant-time API key/bearer auth and sliding-window rate limiting."""

import hmac
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict, Optional

from fastapi import Header, HTTPException, Request

from website.backend.config import API_TOKEN

_rate_lock = Lock()
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def require_control_auth(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Enforce API token on mutating endpoints when FL_LAB_API_TOKEN is configured."""
    if not API_TOKEN:
        return
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, API_TOKEN):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: invalid or missing X-API-Key / Bearer token.",
        )


def check_rate_limit(request: Request, max_requests: int = 30, window_sec: float = 60.0) -> None:
    """Simple sliding-window rate limiter for simulation/control endpoints."""
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > window_sec:
            bucket.popleft()
        if len(bucket) >= max_requests:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait.")
        bucket.append(now)
