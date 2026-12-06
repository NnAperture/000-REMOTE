import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel
import msgpack

# DEVICE_REGISTRY is a JSON object:
# {"database":{"device_id":"db-1","public_key":"BASE64_RAW_ED25519"},
#  "application":{"device_id":"app-1","public_key":"BASE64_RAW_ED25519"}}
REGISTRY = json.loads(os.environ.get("DEVICE_REGISTRY", "{}"))
HEARTBEAT_TTL = int(os.environ.get("HEARTBEAT_TTL", "45"))
online: Dict[str, Dict[str, Any]] = {}
lock = asyncio.Lock()


class DeviceView(BaseModel):
    role: str
    device_id: str
    available: bool
    last_seen: float | None = None


async def send_json(ws: WebSocket, payload: dict):
    # JSON is used only for the initial challenge/auth handshake.
    await ws.send_text(json.dumps(payload, separators=(",", ":")))


async def send_packet(ws: WebSocket, payload: dict):
    await ws.send_bytes(msgpack.packb(payload, use_bin_type=True))


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    async with lock:
        sockets = [v["ws"] for v in online.values()]
        online.clear()
    for ws in sockets:
        try:
            await ws.close()
        except Exception:
            pass


app = FastAPI(title="Role Virtual Network Coordinator", lifespan=lifespan)


@app.get("/")
async def root():
    return {"service": "role-virtual-network", "status": "ok"}


@app.get("/health")
async def health():
    return {"status": "ok", "registered_roles": len(REGISTRY)}


@app.get("/devices")
async def devices():
    now = time.time()
    async with lock:
        result = []
        for role, entry in REGISTRY.items():
            current = online.get(role)
            last_seen = current["last_seen"] if current else None
            result.append({
                "role": role,
                "device_id": entry["device_id"],
                "available": bool(current and now - last_seen <= HEARTBEAT_TTL),
                "last_seen": last_seen,
            })
    return result


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    role = None
    try:
        # Server sends a fresh challenge. Client proves possession of its private key.
        import secrets, base64
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        nonce = secrets.token_bytes(32)
        await send_json(ws, {"type": "challenge", "nonce": base64.b64encode(nonce).decode()})
        auth = json.loads(await ws.receive_text())
        if auth.get("type") != "authenticate":
            await ws.close(code=4401, reason="authentication required")
            return

        role = auth.get("role")
        device_id = auth.get("device_id")
        registered = REGISTRY.get(role)
        if not registered or registered.get("device_id") != device_id:
            await ws.close(code=4403, reason="unknown device")
            return

        signature = base64.b64decode(auth.get("signature", ""), validate=True)
        public_bytes = base64.b64decode(registered["public_key"], validate=True)
        Ed25519PublicKey.from_public_bytes(public_bytes).verify(
            signature, nonce + b":" + role.encode() + b":" + device_id.encode()
        )

        async with lock:
            previous = online.get(role)
            online[role] = {"ws": ws, "device_id": device_id, "last_seen": time.time()}
        if previous and previous["ws"] is not ws:
            try:
                await previous["ws"].close(code=4001, reason="replaced by newer session")
            except Exception:
                pass

        await send_packet(ws, {"type": "authenticated", "role": role, "device_id": device_id})
        await send_packet(ws, {"type": "devices", "devices": await _device_snapshot()})

        while True:
            incoming = await ws.receive()
            if incoming.get("type") == "websocket.disconnect":
                break
            raw = incoming.get("bytes")
            if raw is None:
                raw = incoming.get("text")
                if raw is None:
                    continue
                msg = json.loads(raw)
            else:
                msg = msgpack.unpackb(raw, raw=False, strict_map_key=False)
            kind = msg.get("type")

            if kind == "heartbeat":
                async with lock:
                    current = online.get(role)
                    if current and current["ws"] is ws:
                        current["last_seen"] = time.time()
                await send_packet(ws, {"type": "heartbeat_ack", "ts": time.time()})

            elif kind == "list":
                await send_packet(ws, {"type": "devices", "request_id": msg.get("request_id"),
                                       "devices": await _device_snapshot()})

            elif kind == "rpc":
                target = msg.get("to")
                async with lock:
                    peer = online.get(target)
                    target_ws = peer["ws"] if peer else None
                if not target_ws:
                    await send_packet(ws, {"type": "rpc_error", "request_id": msg.get("request_id"),
                                           "error": f"role {target!r} is offline"})
                    continue
                try:
                    await send_packet(target_ws, {
                        "type": "rpc_request",
                        "request_id": msg["request_id"],
                        "from": role,
                        "data": msg.get("data"),
                    })
                except Exception:
                    await send_packet(ws, {"type": "rpc_error", "request_id": msg.get("request_id"),
                                           "error": "peer connection failed"})

            elif kind == "rpc_response":
                target = msg.get("to")
                async with lock:
                    peer = online.get(target)
                    target_ws = peer["ws"] if peer else None
                if target_ws:
                    await send_packet(target_ws, {
                        "type": "rpc_result",
                        "request_id": msg["request_id"],
                        "from": role,
                        "ok": msg.get("ok", True),
                        "data": msg.get("data"),
                        "error": msg.get("error"),
                    })

    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await ws.close(code=4400, reason="invalid protocol or authentication failed")
        except Exception:
            pass
    finally:
        if role:
            async with lock:
                current = online.get(role)
                if current and current["ws"] is ws:
                    online.pop(role, None)


async def _device_snapshot():
    now = time.time()
    async with lock:
        return [
            {
                "role": role,
                "device_id": cfg["device_id"],
                "available": bool(role in online and now - online[role]["last_seen"] <= HEARTBEAT_TTL),
                "last_seen": online[role]["last_seen"] if role in online else None,
            }
            for role, cfg in REGISTRY.items()
        ]
