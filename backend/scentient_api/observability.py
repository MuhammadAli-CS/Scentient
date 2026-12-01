"""Structured JSON logs, request IDs and simple request/error counters."""

import json
import logging
import threading
import time
import uuid
from collections import Counter
from datetime import UTC, datetime

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

REQUEST_ID_HEADER = "X-Request-ID"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    logging.getLogger("uvicorn.access").disabled = True  # replaced by the request log below


class RequestStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_status: Counter[int] = Counter()
        self.started = time.time()

    def record(self, status: int) -> None:
        with self._lock:
            self.by_status[status // 100 * 100] += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            total = sum(self.by_status.values())
            errors = self.by_status.get(500, 0)
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests_total": total,
                "responses_by_class": {f"{k // 100}xx": v for k, v in sorted(self.by_status.items())},
                "error_rate_5xx": round(errors / total, 4) if total else 0.0,
            }


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Tag each request with an ID, log one JSON line per request, and count status classes."""

    def __init__(self, app: object, stats: RequestStats) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.stats = stats
        self.log = logging.getLogger("scentient.request")

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            self.stats.record(status)
            route = request.scope.get("route")
            self.log.info(
                "request",
                extra={
                    "fields": {
                        "request_id": request_id,
                        "method": request.method,
                        "path": getattr(route, "path", request.url.path),
                        "status": status,
                        "duration_ms": round(duration_ms, 2),
                    }
                },
            )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
