import base64
import json
import os
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import msgpack
import websocket
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


class VirtualNetworkError(Exception): pass
class ConnectionError(VirtualNetworkError): pass
class RequestTimeout(VirtualNetworkError): pass
class RemoteError(VirtualNetworkError): pass


class VirtualNetwork:
    """Synchronous thread-safe RPC facade. Network I/O runs in a background thread."""

    def __init__(self, server: str, role: str, device_id: str, private_key: str,
                 request_timeout: float = 10.0, heartbeat_interval: float = 15.0,
                 workers: int = 16):
        self.server = server.rstrip("/")
        self.ws_url = self.server.replace("https://", "wss://").replace("http://", "ws://") + "/ws"
        self.role, self.device_id = role, device_id
        self.request_timeout = request_timeout
        self.heartbeat_interval = heartbeat_interval
        with open(private_key, "rb") as f:
            self._key = serialization.load_pem_private_key(f.read(), password=None)
        if not isinstance(self._key, Ed25519PrivateKey):
            raise ValueError("private_key must be an Ed25519 PEM private key")

        self._ws = None
        self._thread = None
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._send_lock = threading.Lock()
        self._pending = {}
        self._pending_lock = threading.Lock()
        self._devices = {}
        self._devices_lock = threading.Lock()
        self._handler = None
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vn-handler")
        self._connect_error = None

    def connect(self, timeout: float = 15.0):
        if self._connected.is_set():
            return
        self._stop.clear()
        self._connect_error = None
        self._thread = threading.Thread(target=self._run, name="vn-network", daemon=True)
        self._thread.start()
        if not self._connected.wait(timeout):
            self._stop.set()
            raise RequestTimeout("Timed out connecting to coordinator")
        if self._connect_error:
            raise ConnectionError(str(self._connect_error))

    def disconnect(self):
        self._stop.set()
        if self._ws:
            try: self._ws.close()
            except Exception: pass
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self._connected.clear()
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for item in pending:
            item["event"].set()

    def request(self, role: str, data: Any, timeout: float | None = None):
        if role == self.role:
            raise ValueError("A device cannot RPC to its own role")
        if not self._connected.is_set():
            raise ConnectionError("Not connected")
        request_id = uuid.uuid4().hex
        event = threading.Event()
        slot = {"event": event, "result": None, "error": None}
        with self._pending_lock:
            self._pending[request_id] = slot
        try:
            self._send({"type": "rpc", "request_id": request_id, "to": role, "data": data})
            wait_for = self.request_timeout if timeout is None else timeout
            if not event.wait(wait_for):
                raise RequestTimeout(f"Request to role {role!r} timed out")
            if slot["error"]:
                raise slot["error"]
            return slot["result"]
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def get_devices(self):
        if not self._connected.is_set():
            raise ConnectionError("Not connected")
        req_id = "list-" + uuid.uuid4().hex
        event = threading.Event()
        with self._pending_lock:
            self._pending[req_id] = {"event": event, "result": None, "error": None}
        try:
            self._send({"type": "list", "request_id": req_id})
            if not event.wait(5):
                raise RequestTimeout("Device list request timed out")
            with self._devices_lock:
                return {k: dict(v) for k, v in self._devices.items()}
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def is_available(self, role: str) -> bool:
        with self._devices_lock:
            item = self._devices.get(role)
            return bool(item and item.get("available"))

    def get_device(self, role: str):
        with self._devices_lock:
            item = self._devices.get(role)
            return dict(item) if item else None

    def get_my_role(self):
        return self.role

    def on_request(self, callback: Callable | None = None):
        def register(fn):
            self._handler = fn
            return fn
        return register(callback) if callback else register

    def _send(self, payload):
        if not self._ws:
            raise ConnectionError("WebSocket is not connected")
        packed = msgpack.packb(payload, use_bin_type=True)
        with self._send_lock:
            self._ws.send_binary(packed)

    def _run(self):
        try:
            self._ws = websocket.create_connection(self.ws_url, timeout=10, enable_multithread=True)
            challenge = json.loads(self._ws.recv())
            if challenge.get("type") != "challenge":
                raise RuntimeError("Coordinator did not send authentication challenge")
            nonce = base64.b64decode(challenge["nonce"])
            signature = self._key.sign(nonce + b":" + self.role.encode() + b":" + self.device_id.encode())
            self._ws.send(json.dumps({
                "type": "authenticate", "role": self.role, "device_id": self.device_id,
                "signature": base64.b64encode(signature).decode()
            }))
            auth_raw = self._ws.recv()
            auth = msgpack.unpackb(auth_raw, raw=False, strict_map_key=False) if isinstance(auth_raw, bytes) else json.loads(auth_raw)
            if auth.get("type") != "authenticated":
                raise RuntimeError("Authentication rejected")
            self._connected.set()
            last_heartbeat = 0.0

            while not self._stop.is_set():
                if time.monotonic() - last_heartbeat >= self.heartbeat_interval:
                    self._send({"type": "heartbeat"})
                    last_heartbeat = time.monotonic()
                self._ws.settimeout(1.0)
                try:
                    raw = self._ws.recv()
                    if not raw:
                        continue
                    if isinstance(raw, str):
                        # Server control messages may be JSON.
                        msg = json.loads(raw)
                    else:
                        msg = msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    self._dispatch(msg)
                except websocket.WebSocketTimeoutException:
                    continue
        except Exception as exc:
            self._connect_error = exc
            self._connected.clear()
            with self._pending_lock:
                pending = list(self._pending.values())
            for slot in pending:
                slot["error"] = ConnectionError(str(exc))
                slot["event"].set()
        finally:
            self._connected.clear()
            try:
                if self._ws: self._ws.close()
            except Exception: pass
            self._ws = None

    def _dispatch(self, msg):
        kind = msg.get("type")
        if kind == "devices":
            with self._devices_lock:
                self._devices = {x["role"]: x for x in msg.get("devices", [])}
            req_id = msg.get("request_id")
            if req_id:
                with self._pending_lock:
                    slot = self._pending.get(req_id)
                if slot: slot["event"].set()

        elif kind in ("rpc_result", "rpc_error"):
            req_id = msg.get("request_id")
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot:
                if kind == "rpc_error" or not msg.get("ok", True):
                    slot["error"] = RemoteError(msg.get("error", "Remote request failed"))
                else:
                    slot["result"] = msg.get("data")
                slot["event"].set()

        elif kind == "rpc_request":
            self._executor.submit(self._handle_request, msg)

    def _handle_request(self, msg):
        request_id, source = msg["request_id"], msg["from"]
        try:
            if self._handler is None:
                raise RuntimeError("No @on_request handler registered")
            result = self._handler(source, msg.get("data"))
            self._send({"type": "rpc_response", "request_id": request_id,
                        "to": source, "ok": True, "data": result})
        except Exception as exc:
            self._send({"type": "rpc_response", "request_id": request_id,
                        "to": source, "ok": False, "error": f"{type(exc).__name__}: {exc}"})


_default = None


def configure(server: str, role: str, device_id: str, private_key: str, **kwargs):
    global _default
    _default = VirtualNetwork(server, role, device_id, private_key, **kwargs)
    return _default


def _instance():
    if _default is None:
        raise RuntimeError("Call configure(...) before using virtual_network")
    return _default


def connect(*args, **kwargs): return _instance().connect(*args, **kwargs)
def disconnect(): return _instance().disconnect()
def request(*args, **kwargs): return _instance().request(*args, **kwargs)
def get_devices(): return _instance().get_devices()
def is_available(*args, **kwargs): return _instance().is_available(*args, **kwargs)
def get_device(*args, **kwargs): return _instance().get_device(*args, **kwargs)
def get_my_role(): return _instance().get_my_role()
def on_request(*args, **kwargs): return _instance().on_request(*args, **kwargs)
