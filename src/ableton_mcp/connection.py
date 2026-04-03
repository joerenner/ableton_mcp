"""TCP client for communicating with the AbletonMCP Remote Script."""

import json
import socket
import threading
import uuid


class AbletonConnection:
    """Thread-safe TCP client that sends JSON commands to the Ableton Remote Script."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9877, timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._buf = ""

    def connect(self) -> None:
        if self._sock is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(self.timeout)
        self._sock.connect((self.host, self.port))
        self._buf = ""

    def disconnect(self) -> None:
        with self._lock:
            if self._sock:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                self._buf = ""

    def _ensure_connected(self) -> None:
        if self._sock is None:
            self.connect()

    def send_command(self, command: str, params: dict | None = None) -> dict:
        """Send a command and return the result. Raises on error."""
        with self._lock:
            self._ensure_connected()
            req_id = str(uuid.uuid4())[:8]
            msg = {"id": req_id, "type": command, "params": params or {}}
            payload = json.dumps(msg) + "\n"

            try:
                self._sock.sendall(payload.encode("utf-8"))
                response = self._read_response()
            except (socket.error, ConnectionError, OSError):
                # Connection lost — close old socket, reset and retry once
                if self._sock:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                self._sock = None
                self._buf = ""
                self._ensure_connected()
                self._sock.sendall(payload.encode("utf-8"))
                response = self._read_response()

            if "error" in response:
                raise RuntimeError(f"Ableton error: {response['error']}")
            return response.get("result", {})

    def _read_response(self) -> dict:
        while "\n" not in self._buf:
            data = self._sock.recv(65536)
            if not data:
                raise ConnectionError("Connection closed by Ableton")
            self._buf += data.decode("utf-8", errors="replace")
        line, self._buf = self._buf.split("\n", 1)
        return json.loads(line)


# Singleton connection
_connection: AbletonConnection | None = None


def get_connection() -> AbletonConnection:
    global _connection
    if _connection is None:
        _connection = AbletonConnection()
    return _connection
