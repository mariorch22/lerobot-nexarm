"""HTTP transport to the inference server: health checks and a keep-alive ``/predict`` client."""

import http.client
import io
import json
import math
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request

from .payload import encode_request_body


def parse_server_seconds(answer: dict) -> float | None:
    value = answer.get("seconds") if isinstance(answer, dict) else None
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def auth_headers(auth_token: str | None) -> dict[str, str]:
    token = (auth_token or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def require_ready(url: str, timeout: float, *, auth_token: str | None = None) -> dict:
    request = urllib.request.Request(f"{url}/health", headers=auth_headers(auth_token))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        health = json.load(response)
    if not isinstance(health, dict) or health.get("status") != "ready":
        raise ValueError(f"{url}/health did not report ready")
    return health


def probe_health(url: str, timeout: float, *, auth_token: str | None = None) -> dict | None:
    """Query ``GET /health`` without failing if the server is offline or still loading."""
    try:
        return require_ready(url, timeout, auth_token=auth_token)
    except (OSError, ValueError):
        return None


_RECONNECT_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)


class PersistentHTTPClient:
    """Thread-safe HTTP/1.1 keep-alive JSON client built on stdlib ``http.client``."""

    def __init__(self, url: str, timeout: float):
        parsed = urllib.parse.urlsplit(url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"unsupported server URL: {url!r}")
        self.url = url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self._ssl_context = ssl.create_default_context() if self.scheme == "https" else None
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _new_connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout, context=self._ssl_context
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def post_json(self, path: str, body: bytes, headers: dict[str, str]) -> dict:
        target = f"{self.base_path}{path}"
        req_headers = {"Connection": "keep-alive", **headers}
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if not reused:
                    self._conn = self._new_connection()
                conn = self._conn
                try:
                    conn.request("POST", target, body=body, headers=req_headers)
                    response = conn.getresponse()
                    raw = response.read()  # drain completely so the socket can be reused
                except TimeoutError:
                    self._close_locked()
                    raise
                except _RECONNECT_ERRORS:
                    self._close_locked()
                    if attempt == 0 and reused:
                        continue
                    raise
                except OSError:
                    self._close_locked()
                    raise

                conn_header = (response.getheader("Connection") or "").lower()
                if response.will_close or "close" in conn_header:
                    self._close_locked()
                if not (200 <= response.status < 300):
                    raise urllib.error.HTTPError(
                        f"{self.url}{path}",
                        response.status,
                        response.reason,
                        response.headers,
                        io.BytesIO(raw),
                    )
                return json.loads(raw)
        raise RuntimeError("unreachable")


def http_predict(url: str, timeout: float, *, auth_token: str | None = None):
    """Return predict(task, frames) -> response dict using a persistent HTTP/1.1 connection."""
    conn = PersistentHTTPClient(url, timeout)
    headers = {"Content-Type": "application/json", **auth_headers(auth_token)}

    def predict(task: str, frames: list[dict]) -> dict:
        body = encode_request_body(task, frames)
        return conn.post_json("/predict", body, headers)

    predict.close = conn.close  # type: ignore[attr-defined]
    return predict


def sanitize_url(url: str) -> str:
    """Strip userinfo, query string, and fragment from a URL so tokens never reach logs."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
