
import asyncio
import base64
import json
import os
import secrets
import time

from contextlib import asynccontextmanager
from typing import Dict, Any

import msgpack

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


# ==========================================
# CONFIGURATION
# ==========================================

REGISTRY = json.loads(
    os.environ.get("DEVICE_REGISTRY", "{}")
)

HEARTBEAT_TTL = int(
    os.environ.get("HEARTBEAT_TTL", "45")
)

online: Dict[str, Dict[str, Any]] = {}
lock = asyncio.Lock()


# Проверяем реестр при запуске
for role, entry in REGISTRY.items():
    if not isinstance(role, str) or not role:
        raise ValueError("Invalid role in DEVICE_REGISTRY")

    if not isinstance(entry, dict):
        raise ValueError(f"Invalid registry entry: {role}")

    if not entry.get("public_key"):
        raise ValueError(f"Missing public_key for {role}")

    if not entry.get("type"):
        entry["type"] = "unknown"


# ==========================================
# MESSAGE HELPERS
# ==========================================

async def send_json(ws, payload):
    await ws.send_text(
        json.dumps(payload, separators=(",", ":"))
    )


async def send_packet(ws, payload):
    await ws.send_bytes(
        msgpack.packb(payload, use_bin_type=True)
    )


# ==========================================
# DEVICE LIST
# ==========================================

async def device_snapshot():
    now = time.time()

    async with lock:
        result = []

        for role, config in REGISTRY.items():
            current = online.get(role)

            last_seen = (
                current["last_seen"]
                if current else None
            )

            available = bool(
                current
                and now - last_seen <= HEARTBEAT_TTL
            )

            result.append({
                "role": role,
                "type": config["type"],
                "available": available,
                "last_seen": last_seen
            })

        return result


# ==========================================
# AUTHENTICATION
# ==========================================

def verify_client(role, signature, nonce):

    registered = REGISTRY.get(role)

    if not registered:
        return False

    try:
        public_bytes = base64.b64decode(
            registered["public_key"],
            validate=True
        )

        signature_bytes = base64.b64decode(
            signature,
            validate=True
        )

        public_key = Ed25519PublicKey.from_public_bytes(
            public_bytes
        )

        # Новый формат подписи: nonce + role
        message = nonce + b":" + role.encode("utf-8")

        public_key.verify(
            signature_bytes,
            message
        )

        return True

    except Exception:
        return False


# ==========================================
# LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app):

    yield

    async with lock:
        sockets = [
            item["ws"]
            for item in online.values()
        ]
        online.clear()

    for ws in sockets:
        try:
            await ws.close()
        except Exception:
            pass


app = FastAPI(
    title="Role Virtual Network",
    lifespan=lifespan
)


# ==========================================
# HTTP
# ==========================================

@app.get("/")
async def root():
    return {
        "service": "role-virtual-network",
        "status": "ok"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "registered_roles": len(REGISTRY)
    }


@app.get("/devices")
async def devices():
    return await device_snapshot()


# ==========================================
# WEBSOCKET
# ==========================================

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):

    await ws.accept()

    role = None

    try:

        # 1. Generate a fresh challenge
        nonce = secrets.token_bytes(32)

        await send_json(ws, {
            "type": "challenge",
            "nonce": base64.b64encode(nonce).decode()
        })

        # 2. Receive authentication
        auth = json.loads(
            await ws.receive_text()
        )

        if auth.get("type") != "authenticate":
            await ws.close(
                code=4401,
                reason="authentication required"
            )
            return

        role = auth.get("role")
        signature = auth.get("signature")

        if not isinstance(role, str) or not role:
            await ws.close(
                code=4403,
                reason="invalid role"
            )
            return

        if not isinstance(signature, str):
            await ws.close(
                code=4403,
                reason="invalid signature"
            )
            return

        # 3. Verify identity
        if not verify_client(role, signature, nonce):
            await ws.close(
                code=4403,
                reason="authentication failed"
            )
            return

        device_type = REGISTRY[role]["type"]

        # 4. Register connection
        async with lock:
            previous = online.get(role)

            online[role] = {
                "ws": ws,
                "last_seen": time.time()
            }

        if previous:
            try:
                await previous["ws"].close(
                    code=4001,
                    reason="replaced by newer session"
                )
            except Exception:
                pass

        # 5. Confirm authentication
        await send_packet(ws, {
            "type": "authenticated",
            "role": role,
            "device_type": device_type
        })

        await send_packet(ws, {
            "type": "devices",
            "devices": await device_snapshot()
        })

        # ==================================
        # MESSAGE LOOP
        # ==================================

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
                msg = msgpack.unpackb(
                    raw,
                    raw=False,
                    strict_map_key=False
                )

            if not isinstance(msg, dict):
                continue

            kind = msg.get("type")

            # HEARTBEAT
            if kind == "heartbeat":

                async with lock:
                    current = online.get(role)

                    if current and current["ws"] is ws:
                        current["last_seen"] = time.time()

                await send_packet(ws, {
                    "type": "heartbeat_ack",
                    "ts": time.time()
                })

            # LIST DEVICES
            elif kind == "list":

                await send_packet(ws, {
                    "type": "devices",
                    "request_id": msg.get("request_id"),
                    "devices": await device_snapshot()
                })

            # RPC REQUEST
            elif kind == "rpc":

                target = msg.get("to")

                async with lock:
                    peer = online.get(target)
                    target_ws = peer["ws"] if peer else None

                if not target_ws:
                    await send_packet(ws, {
                        "type": "rpc_error",
                        "request_id": msg.get("request_id"),
                        "error": f"role {target!r} is offline"
                    })
                    continue

                try:
                    await send_packet(target_ws, {
                        "type": "rpc_request",
                        "request_id": msg["request_id"],
                        "from": role,
                        "data": msg.get("data")
                    })

                except Exception:
                    await send_packet(ws, {
                        "type": "rpc_error",
                        "request_id": msg.get("request_id"),
                        "error": "peer connection failed"
                    })

            # RPC RESPONSE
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
                        "error": msg.get("error")
                    })

    except WebSocketDisconnect:
        pass

    except Exception:
        try:
            await ws.close(
                code=4400,
                reason="invalid protocol"
            )
        except Exception:
            pass

    finally:

        if role:
            async with lock:
                current = online.get(role)

                if current and current["ws"] is ws:
                    online.pop(role, None)
