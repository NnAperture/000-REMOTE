import base64
import json
import socket
import struct
import threading
import time
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import msgpack
import websocket
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


class VirtualNetworkError(Exception):
    pass


class ConnectionError(VirtualNetworkError):
    pass


class RequestTimeout(VirtualNetworkError):
    pass


class RemoteError(VirtualNetworkError):
    pass


def load_private_key(value):
    """Load a 32-byte Base64 Ed25519 seed, PEM string, or legacy key file."""
    if isinstance(value, bytes):
        raw = value
    else:
        text = str(value).strip()
        if text.startswith("-----BEGIN"):
            key = serialization.load_pem_private_key(text.encode(), password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise ValueError("Ожидался Ed25519 private key")
            return key
        path = Path(text)
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text.startswith("-----BEGIN"):
                key = serialization.load_pem_private_key(text.encode(), password=None)
                if not isinstance(key, Ed25519PrivateKey):
                    raise ValueError("Ожидался Ed25519 private key")
                return key
        try:
            raw = base64.b64decode(text, validate=True)
        except Exception as exc:
            raise ValueError("private_key должен быть Base64-ключом Ed25519") from exc
    if len(raw) != 32:
        raise ValueError("Ed25519 private key должен содержать 32 байта")
    return Ed25519PrivateKey.from_private_bytes(raw)


def _recv_exact(sock, size):
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise OSError("Соединение закрыто")
        chunks.extend(part)
    return bytes(chunks)


def _send_frame(sock, payload, lock=None):
    packed = msgpack.packb(payload, use_bin_type=True)
    frame = struct.pack("!I", len(packed)) + packed
    if lock:
        with lock:
            sock.sendall(frame)
    else:
        sock.sendall(frame)


def _recv_frame(sock):
    size = struct.unpack("!I", _recv_exact(sock, 4))[0]
    if size > 8 * 1024 * 1024:
        raise ValueError("Слишком большой LAN-пакет")
    return msgpack.unpackb(_recv_exact(sock, size), raw=False, strict_map_key=False)


class VirtualNetwork:
    """LAN-first RPC. Direct TCP is preferred; Render WebSocket is the fallback."""

    def __init__(
        self,
        server: str,
        role: str,
        private_key: str,
        request_timeout: float = 10.0,
        heartbeat_interval: float = 15.0,
        workers: int = 16,
        device_type: str = "unknown",
        lan_port: int = 0,
        discovery_port: int = 45872,
        peer_registry: dict | None = None,
    ):
        self.server = server.rstrip("/")
        self.role = role
        if not self.role:
            raise ValueError("role не может быть пустым")
        self.device_type = device_type or "unknown"
        self._key = load_private_key(private_key)
        self.request_timeout = request_timeout
        self.heartbeat_interval = heartbeat_interval
        self.lan_port = int(lan_port)
        self.discovery_port = int(discovery_port)

        url = self.server
        if url.startswith("https://"):
            url = "wss://" + url[len("https://"):]
        elif url.startswith("http://"):
            url = "ws://" + url[len("http://"):]
        if not url.startswith(("ws://", "wss://")):
            raise ValueError("Неверный адрес сервера")
        self.ws_url = url if url.endswith("/ws") else url + "/ws"

        self._stop = threading.Event()
        self._connected = threading.Event()       # Local network runtime started
        self._server_connected = threading.Event()
        self._ws = None
        self._ws_thread = None
        self._send_lock = threading.Lock()

        self._pending = {}
        self._pending_lock = threading.Lock()
        self._devices = {}
        self._devices_lock = threading.Lock()
        self._handler = None
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vn-handler")
        self._connect_error = None

        self._peer_registry = dict(peer_registry or {})
        self._peers = {}              # role -> {socket, send_lock, address}
        self._peers_lock = threading.RLock()
        self._listener = None
        self._udp = None
        self._lan_threads = []

    # ---------- lifecycle ----------
    def connect(self, timeout: float = 15.0):
        if self._connected.is_set():
            return
        self._stop.clear()
        self._load_registry()
        self._start_lan()
        self._connected.set()
        self._ws_thread = threading.Thread(target=self._run_server, name="vn-server", daemon=True)
        self._ws_thread.start()
        # Do not block LAN startup on Render. The server connection is attempted in background.
        return

    def disconnect(self):
        self._stop.set()
        self._connected.clear()
        self._server_connected.clear()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        for sock in (self._listener, self._udp):
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass
        with self._peers_lock:
            peers = list(self._peers.values())
            self._peers.clear()
        for peer in peers:
            try:
                peer["socket"].shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                peer["socket"].close()
            except Exception:
                pass
        for thread in self._lan_threads + ([self._ws_thread] if self._ws_thread else []):
            if thread and thread is not threading.current_thread():
                thread.join(timeout=1.5)
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for slot in pending:
            slot["error"] = ConnectionError("Соединение закрыто")
            slot["event"].set()

    # ---------- registry/bootstrap ----------
    def _load_registry(self):
        if self._peer_registry:
            return
        base = self.server
        if base.startswith("wss://"):
            base = "https://" + base[len("wss://"):]
        elif base.startswith("ws://"):
            base = "http://" + base[len("ws://"):]
        base = base.removesuffix("/ws").rstrip("/")
        try:
            with urllib.request.urlopen(base + "/registry", timeout=3) as response:
                data = json.loads(response.read().decode("utf-8"))
            self._peer_registry = data.get("devices", data)
        except Exception:
            # LAN can still operate if the caller supplied peer_registry locally.
            self._peer_registry = {}

    def _known_public_key(self, role):
        entry = self._peer_registry.get(role)
        if isinstance(entry, dict):
            return entry.get("public_key")
        return entry

    # ---------- LAN discovery ----------
    def _start_lan(self):
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("0.0.0.0", self.lan_port))
        self._listener.listen(32)
        self._listener.settimeout(1.0)
        # Port 0 lets multiple independent clients run on the same computer.
        self.lan_port = self._listener.getsockname()[1]

        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self._udp.bind(("", self.discovery_port))
        self._udp.settimeout(1.0)

        for target, name in ((self._accept_loop, "vn-lan-accept"), (self._discovery_loop, "vn-lan-discovery"), (self._beacon_loop, "vn-lan-beacon")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._lan_threads.append(thread)

    def _beacon_loop(self):
        packet = json.dumps({"service": "role-virtual-network", "role": self.role,
                             "type": self.device_type, "port": self.lan_port}).encode()
        while not self._stop.is_set():
            try:
                self._udp.sendto(packet, ("255.255.255.255", self.discovery_port))
            except OSError:
                if self._stop.is_set():
                    break
            self._stop.wait(2.0)

    def _discovery_loop(self):
        while not self._stop.is_set():
            try:
                raw, address = self._udp.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                beacon = json.loads(raw.decode("utf-8"))
                role = beacon.get("role")
                port = int(beacon.get("port", self.lan_port))
                if (beacon.get("service") != "role-virtual-network" or not isinstance(role, str)
                        or not role or role == self.role):
                    continue
                with self._devices_lock:
                    self._devices[role] = {"role": role, "type": beacon.get("type", "unknown"),
                                           "available": True, "transport": "lan", "address": address[0]}
                # A deterministic dialer avoids two devices opening duplicate TCP sessions.
                if self.role < role and self._known_public_key(role):
                    threading.Thread(target=self._connect_peer, args=(role, address[0], port), daemon=True).start()
            except Exception:
                continue

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                conn, address = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._accept_peer, args=(conn, address), daemon=True).start()

    def _verify_signature(self, role, nonce, signature):
        encoded = self._known_public_key(role)
        if not encoded:
            return False
        try:
            public = Ed25519PublicKey.from_public_bytes(base64.b64decode(encoded, validate=True))
            public.verify(base64.b64decode(signature, validate=True), nonce + b":" + role.encode("utf-8"))
            return True
        except Exception:
            return False

    def _accept_peer(self, conn, address):
        try:
            conn.settimeout(8)
            hello = _recv_frame(conn)
            role = hello.get("role")
            nonce = base64.b64decode(hello.get("nonce", ""), validate=True)
            if hello.get("type") != "lan_hello" or not isinstance(role, str) or not self._verify_signature(role, nonce, hello.get("signature", "")):
                raise ValueError("LAN peer authentication failed")
            own_nonce = __import__("secrets").token_bytes(32)
            signature = self._key.sign(own_nonce + b":" + self.role.encode("utf-8"))
            _send_frame(conn, {"type": "lan_hello", "role": self.role,
                               "nonce": base64.b64encode(own_nonce).decode(),
                               "signature": base64.b64encode(signature).decode()})
            self._register_peer(role, conn, address)
        except Exception:
            try:
                conn.close()
            except Exception:
                pass

    def _connect_peer(self, role, host, port):
        with self._peers_lock:
            if role in self._peers or self._stop.is_set():
                return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(4)
            sock.connect((host, port))
            nonce = __import__("secrets").token_bytes(32)
            signature = self._key.sign(nonce + b":" + self.role.encode("utf-8"))
            _send_frame(sock, {"type": "lan_hello", "role": self.role,
                               "nonce": base64.b64encode(nonce).decode(),
                               "signature": base64.b64encode(signature).decode()})
            answer = _recv_frame(sock)
            peer_role = answer.get("role")
            peer_nonce = base64.b64decode(answer.get("nonce", ""), validate=True)
            if answer.get("type") != "lan_hello" or peer_role != role or not self._verify_signature(role, peer_nonce, answer.get("signature", "")):
                raise ValueError("LAN peer identity verification failed")
            self._register_peer(role, sock, (host, port))
        except Exception:
            try:
                sock.close()
            except Exception:
                pass

    def _register_peer(self, role, sock, address):
        sock.settimeout(None)
        peer = {"socket": sock, "send_lock": threading.Lock(), "address": address}
        with self._peers_lock:
            old = self._peers.get(role)
            if old:
                try:
                    sock.close()
                except Exception:
                    pass
                return
            self._peers[role] = peer
        with self._devices_lock:
            item = self._devices.setdefault(role, {"role": role, "type": "unknown"})
            item.update({"available": True, "transport": "lan", "address": address[0]})
        threading.Thread(target=self._peer_reader, args=(role, peer), daemon=True).start()

    def _peer_reader(self, role, peer):
        sock = peer["socket"]
        try:
            while not self._stop.is_set():
                msg = _recv_frame(sock)
                self._dispatch(msg, peer_role=role)
        except Exception:
            pass
        finally:
            with self._peers_lock:
                if self._peers.get(role) is peer:
                    self._peers.pop(role, None)
            with self._devices_lock:
                item = self._devices.get(role)
                if item and item.get("transport") == "lan":
                    item["available"] = False
            try:
                sock.close()
            except Exception:
                pass

    def _send_peer(self, role, payload):
        with self._peers_lock:
            peer = self._peers.get(role)
        if not peer:
            return False
        try:
            _send_frame(peer["socket"], payload, peer["send_lock"])
            return True
        except OSError:
            return False

    # ---------- RPC/public API ----------
    def request(self, role: str, data: Any, timeout: float | None = None):
        if role == self.role:
            raise ValueError("Нельзя отправить RPC самому себе")
        if not self._connected.is_set():
            raise ConnectionError("Нет подключения")
        request_id = uuid.uuid4().hex
        event = threading.Event()
        slot = {"event": event, "result": None, "error": None}
        with self._pending_lock:
            self._pending[request_id] = slot
        try:
            packet = {"type": "rpc", "request_id": request_id, "to": role, "data": data}
            if not self._send_peer(role, {"type": "rpc_request", "request_id": request_id,
                                          "from": self.role, "data": data}):
                if not self._server_connected.is_set():
                    raise ConnectionError(f"Роль {role!r} недоступна по LAN, а Render не подключён")
                self._send(packet)
            wait_for = self.request_timeout if timeout is None else timeout
            if not event.wait(wait_for):
                raise RequestTimeout(f"Время ожидания ответа от {role} истекло")
            if slot["error"]:
                raise slot["error"]
            return slot["result"]
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def get_devices(self):
        local = {}
        with self._devices_lock:
            local.update({k: dict(v) for k, v in self._devices.items()})
        if not self._server_connected.is_set():
            return local
        request_id = "list-" + uuid.uuid4().hex
        event = threading.Event()
        slot = {"event": event, "result": None, "error": None}
        with self._pending_lock:
            self._pending[request_id] = slot
        try:
            self._send({"type": "list", "request_id": request_id})
            if event.wait(5):
                with self._devices_lock:
                    merged = {k: dict(v) for k, v in self._devices.items()}
                for key, value in merged.items():
                    local[key] = value
            return local
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def is_available(self, role: str) -> bool:
        with self._devices_lock:
            item = self._devices.get(role)
            if item and item.get("available"):
                return True
        with self._peers_lock:
            return role in self._peers

    def get_device(self, role: str):
        with self._devices_lock:
            item = self._devices.get(role)
            return dict(item) if item else None

    def get_my_role(self):
        return self.role

    def on_request(self, callback: Callable | None = None):
        def register(function):
            self._handler = function
            return function
        return register(callback) if callback is not None else register

    # ---------- Render WebSocket fallback ----------
    def _send(self, payload):
        if not self._server_connected.is_set() or not self._ws:
            raise ConnectionError("WebSocket-сервер не подключён")
        packed = msgpack.packb(payload, use_bin_type=True)
        with self._send_lock:
            self._ws.send_binary(packed)

    def _run_server(self):
        try:
            self._ws = websocket.create_connection(self.ws_url, timeout=10, enable_multithread=True)
            challenge = json.loads(self._ws.recv())
            if challenge.get("type") != "challenge":
                raise RuntimeError("Сервер не прислал challenge")
            nonce = base64.b64decode(challenge["nonce"], validate=True)
            signature = self._key.sign(nonce + b":" + self.role.encode("utf-8"))
            self._ws.send(json.dumps({"type": "authenticate", "role": self.role,
                                      "signature": base64.b64encode(signature).decode("ascii")}))
            raw = self._ws.recv()
            auth = msgpack.unpackb(raw, raw=False, strict_map_key=False) if isinstance(raw, bytes) else json.loads(raw)
            if auth.get("type") != "authenticated":
                raise RuntimeError("Сервер отклонил аутентификацию")
            self._server_connected.set()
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
                    msg = json.loads(raw) if isinstance(raw, str) else msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    self._dispatch(msg)
                except websocket.WebSocketTimeoutException:
                    continue
        except Exception as exc:
            self._connect_error = exc
        finally:
            self._server_connected.clear()
            try:
                if self._ws:
                    self._ws.close()
            except Exception:
                pass
            self._ws = None

    # ---------- shared message dispatch ----------
    def _dispatch(self, msg, peer_role=None):
        kind = msg.get("type")
        if kind == "devices":
            for item in msg.get("devices", []):
                role = item["role"]
                with self._peers_lock:
                    lan_peer = role in self._peers
                with self._devices_lock:
                    if lan_peer:
                        current = self._devices.get(role, {})
                        current.update(item)
                        current.update({"available": True, "transport": "lan"})
                        self._devices[role] = current
                    else:
                        self._devices[role] = item
            req_id = msg.get("request_id")
            if req_id:
                with self._pending_lock:
                    slot = self._pending.get(req_id)
                if slot:
                    slot["event"].set()
        elif kind in ("rpc_result", "rpc_error"):
            req_id = msg.get("request_id")
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot:
                if kind == "rpc_error" or not msg.get("ok", True):
                    slot["error"] = RemoteError(msg.get("error", "Удалённый запрос завершился ошибкой"))
                else:
                    slot["result"] = msg.get("data")
                slot["event"].set()
        elif kind == "rpc_request":
            self._executor.submit(self._handle_request, msg, peer_role)

    def _handle_request(self, msg, peer_role=None):
        request_id, source = msg["request_id"], msg["from"]
        try:
            if self._handler is None:
                raise RuntimeError("Обработчик @on_request не зарегистрирован")
            result = self._handler(source, msg.get("data"))
            response = {"type": "rpc_result", "request_id": request_id,
                        "from": self.role, "ok": True, "data": result}
        except Exception as exc:
            response = {"type": "rpc_error", "request_id": request_id,
                        "from": self.role, "ok": False,
                        "error": f"{type(exc).__name__}: {exc}"}
        if peer_role:
            self._send_peer(peer_role, response)
        elif self._server_connected.is_set():
            try:
                self._send({"type": "rpc_response", "request_id": request_id,
                            "to": source, "ok": response.get("ok", False),
                            "data": response.get("data"), "error": response.get("error")})
            except Exception:
                pass


_default = None


def configure(server: str, role: str, private_key: str, **kwargs):
    global _default
    _default = VirtualNetwork(server=server, role=role, private_key=private_key, **kwargs)
    return _default


def _instance():
    if _default is None:
        raise RuntimeError("Сначала вызови configure(...)")
    return _default


def connect(*args, **kwargs): return _instance().connect(*args, **kwargs)
def disconnect(): return _instance().disconnect()
def request(*args, **kwargs): return _instance().request(*args, **kwargs)
def get_devices(): return _instance().get_devices()
def is_available(*args, **kwargs): return _instance().is_available(*args, **kwargs)
def get_device(*args, **kwargs): return _instance().get_device(*args, **kwargs)
def get_my_role(): return _instance().get_my_role()
def on_request(*args, **kwargs): return _instance().on_request(*args, **kwargs)
