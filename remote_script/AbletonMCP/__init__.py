"""
AbletonMCP Remote Script — ControlSurface that exposes a TCP socket for MCP control.

Runs inside Ableton Live's embedded Python (3.11). Uses only stdlib.

Architecture:
  - TCP socket server on 127.0.0.1:9877 in a daemon thread
  - Newline-delimited JSON protocol
  - Thread-safe queue: socket thread enqueues commands, update_display() processes on main thread
  - Per-request response queues (support concurrent requests)
"""

import json
import socket
import threading
import traceback
from queue import Queue, Empty

from _Framework.ControlSurface import ControlSurface

from .handlers import CommandHandlers

HOST = "127.0.0.1"
PORT = 9877
MAX_COMMANDS_PER_TICK = 5  # Higher values risk blocking Ableton's UI thread


def create_instance(c_instance):
    return AbletonMCP(c_instance)


class AbletonMCP(ControlSurface):

    def __init__(self, c_instance):
        super(AbletonMCP, self).__init__(c_instance)
        self._command_queue = Queue()
        self._response_queues = {}  # id -> Queue
        self._response_lock = threading.Lock()
        self._handlers = CommandHandlers(self)
        self._clients = []
        self._clients_lock = threading.Lock()
        self._running = True

        self._start_server()
        self.log_message("AbletonMCP: initialized on port %d" % PORT)

    def disconnect(self):
        self._running = False
        with self._clients_lock:
            for conn in self._clients:
                try:
                    conn.close()
                except Exception:
                    pass
            self._clients = []
        try:
            self._server_socket.close()
        except Exception:
            pass
        super(AbletonMCP, self).disconnect()

    def _start_server(self):
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.bind((HOST, PORT))
        self._server_socket.listen(4)
        self._server_socket.settimeout(1.0)

        thread = threading.Thread(target=self._accept_loop)
        thread.daemon = True
        thread.start()

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._server_socket.accept()
                self.log_message("AbletonMCP: client connected from %s" % str(addr))
                with self._clients_lock:
                    self._clients.append(conn)
                t = threading.Thread(target=self._client_loop, args=(conn,))
                t.daemon = True
                t.start()
            except socket.timeout:
                continue
            except Exception:
                if self._running:
                    self.log_message("AbletonMCP: accept error: %s" % traceback.format_exc())
                break

    def _client_loop(self, conn):
        buf = ""
        try:
            while self._running:
                try:
                    data = conn.recv(4096)
                except socket.error:
                    break
                if not data:
                    break
                buf += data.decode("utf-8", errors="replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except (ValueError, TypeError):
                        self._send_error(conn, "unknown", "Invalid JSON")
                        continue
                    req_id = msg.get("id", "unknown")
                    cmd_type = msg.get("type", "")
                    params = msg.get("params", {})

                    resp_queue = Queue()
                    with self._response_lock:
                        self._response_queues[req_id] = resp_queue

                    self._command_queue.put((req_id, cmd_type, params))

                    try:
                        response = resp_queue.get(timeout=30)
                        conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                    except Empty:
                        self._send_error(conn, req_id, "Timeout waiting for response")
                    finally:
                        with self._response_lock:
                            self._response_queues.pop(req_id, None)
        except Exception:
            self.log_message("AbletonMCP: client error: %s" % traceback.format_exc())
        finally:
            with self._clients_lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            try:
                conn.close()
            except Exception:
                pass
            self.log_message("AbletonMCP: client disconnected")

    def _send_error(self, conn, req_id, error):
        try:
            resp = json.dumps({"id": req_id, "error": error})
            conn.sendall((resp + "\n").encode("utf-8"))
        except Exception:
            pass

    def update_display(self):
        """Called by Ableton on the main thread. Process queued commands here."""
        processed = 0
        while processed < MAX_COMMANDS_PER_TICK:
            try:
                req_id, cmd_type, params = self._command_queue.get_nowait()
            except Empty:
                break
            processed += 1

            try:
                result = self._handlers.dispatch(cmd_type, params)
                response = {"id": req_id, "result": result}
            except Exception as e:
                self.log_message("AbletonMCP: handler error for %s: %s" % (cmd_type, traceback.format_exc()))
                response = {"id": req_id, "error": str(e)}

            with self._response_lock:
                resp_queue = self._response_queues.get(req_id)
                if resp_queue:
                    resp_queue.put(response)
