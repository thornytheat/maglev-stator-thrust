"""Stdlib ThreadingHTTPServer API for stator thrust alignment and checkpoint control."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .eddy_drift_fence.contracts import VersionFenceViolation
from .levitation_ckpt.contracts import IdempotencyDigestMismatch, OptimisticLockConflict
from .pipeline import StatorPropulsionPipeline
from .thrust_step_acc.contracts import StaleControlVersionError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active control version"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/stator/commit", "description": "Commit causal micro-batch stator telemetry"},
    {"method": "GET", "path": "/api/v1/stator/versions", "description": "Inspect checkpoint ledger, segments, and eddy holds"},
    {"method": "POST", "path": "/api/v1/stator/rollback", "description": "Roll back control version and fence stale tips"},
    {"method": "POST", "path": "/api/v1/stator/retract", "description": "Retract a late or faulty sector batch"},
)


class StatorApiRouter:
    """Framework-free JSON request dispatcher backed by StatorPropulsionPipeline."""

    def __init__(self, pipeline: StatorPropulsionPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> StatorPropulsionPipeline:
        return self._pipeline

    def _decode_json(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            return {}
        decoded = json.loads(raw_body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON request payload must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_dict)."""
        verb = method.upper()
        path = urlparse(raw_path).path.rstrip("/") or "/"

        try:
            if verb == "GET" and path == "/healthz":
                tip = self._pipeline.store.get_active_checkpoint()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "maglev-stator-thrust",
                    "active_version": tip.version,
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {
                    "service": "maglev-stator-thrust",
                    "routes": list(ROUTE_TABLE),
                }

            if verb == "GET" and path == "/api/v1/stator/versions":
                return int(HTTPStatus.OK), self._pipeline.get_versions_state()

            if verb == "POST" and path == "/api/v1/stator/commit":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"}
                if "expected_version" not in payload or "cutoff_ts_ms" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "expected_version and cutoff_ts_ms are required"
                    }
                readings = payload.get("readings")
                if not isinstance(readings, list):
                    return int(HTTPStatus.BAD_REQUEST), {"error": "readings must be a list"}
                result = self._pipeline.commit_batch(
                    batch_key=batch_key,
                    expected_version=int(payload["expected_version"]),
                    cutoff_ts_ms=int(payload["cutoff_ts_ms"]),
                    raw_readings=readings,
                    window_span_ms=int(payload.get("window_span_ms", 60_000)),
                    batch_size=int(payload.get("batch_size", 4)),
                )
                status = (
                    int(HTTPStatus.OK)
                    if result["commit"]["idempotent_replay"]
                    else int(HTTPStatus.CREATED)
                )
                return status, result

            if verb == "POST" and path == "/api/v1/stator/rollback":
                payload = self._decode_json(body)
                if "target_version" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "target_version is required"}
                result = self._pipeline.rollback(int(payload["target_version"]))
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/stator/retract":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                sector_id = str(payload.get("sector_id", "")).strip()
                if not batch_key or not sector_id:
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "batch_key and sector_id are required"
                    }
                result = self._pipeline.retract_sector(batch_key=batch_key, sector_id=sector_id)
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: {verb} {path}"}

        except (OptimisticLockConflict, VersionFenceViolation, StaleControlVersionError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "kind": type(exc).__name__}
        except IdempotencyDigestMismatch as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "kind": type(exc).__name__}
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "kind": "NotFound"}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "kind": type(exc).__name__}


class StatorHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared StatorApiRouter instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        router: StatorApiRouter,
    ) -> None:
        self.router = router
        super().__init__(server_address, StatorRequestHandler)


class StatorRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 JSON handler delegating directly to StatorApiRouter."""

    server: StatorHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _handle_request(self, method: str) -> None:
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(content_len) if content_len > 0 else b""
        status_code, payload = self.server.router.dispatch(method, self.path, raw_body)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        self._handle_request("GET")

    def do_POST(self) -> None:
        self._handle_request("POST")


def create_http_server(
    pipeline: StatorPropulsionPipeline,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> StatorHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    router = StatorApiRouter(pipeline)
    return StatorHTTPServer((host, port), router)
