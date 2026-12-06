# Role Virtual Network — MVP

Синхронный RPC по ролям с серверной ретрансляцией через Render.

> Важно: это первая рабочая основа control-plane + relay. В этой версии прямой LAN-транспорт ещё не реализован: весь RPC-трафик идёт через Render. Это намеренно обозначено, чтобы не выдавать обнаружение устройств за готовую локальную маршрутизацию. Следующий этап — UDP multicast discovery + взаимно аутентифицированный TLS TCP transport, с автоматическим fallback на relay.

## Архитектура

- Один `role` соответствует одному `device_id`.
- Клиент доказывает владение Ed25519 private key при подключении.
- Render хранит только публичные ключи в `DEVICE_REGISTRY`.
- RPC синхронный для пользовательского кода.
- Сетевой цикл работает в отдельном потоке.
- Входящие обработчики выполняются в пуле потоков.
- Формат сообщений — MessagePack; поддерживаются типы MessagePack (`dict`, `list`, `str`, `bytes`, числа, bool, None).
- Не используйте `pickle` для сетевых данных.

## 1. Создать ключи устройств

Для каждого устройства создайте отдельную пару Ed25519:

```bash
python - <<'PY'
import base64
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

key = Ed25519PrivateKey.generate()
private_pem = key.private_bytes(
    serialization.Encoding.PEM,
    serialization.PrivateFormat.PKCS8,
    serialization.NoEncryption()
)
public_raw = key.public_key().public_bytes(
    serialization.Encoding.Raw,
    serialization.PublicFormat.Raw
)
open("device.key", "wb").write(private_pem)
print("PUBLIC_KEY_BASE64=" + base64.b64encode(public_raw).decode())
PY
```

Приватный файл `device.key` храните только на соответствующем устройстве. Не коммитьте его в Git.

## 2. Настроить Render

Создайте Python Web Service:
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn server.main:app --host 0.0.0.0 --port $PORT`

Переменная окружения `DEVICE_REGISTRY` — JSON, например:

```json
{
  "database": {
    "device_id": "db-01",
    "public_key": "BASE64_PUBLIC_KEY_DATABASE"
  },
  "application": {
    "device_id": "app-01",
    "public_key": "BASE64_PUBLIC_KEY_APPLICATION"
  }
}
```

Каждая роль должна встречаться ровно один раз. Для production перенесите реестр в PostgreSQL и добавьте процедуру ротации/отзыва ключей. Не храните приватные ключи в Render.

## 3. Установить клиент

Из каталога проекта:

```bash
pip install -r requirements.txt
pip install ./client
```

Для локальной установки добавьте в `client/pyproject.toml` (или используйте `pip install -e ./client` после добавления файла `pyproject.toml`).

## 4. Пример устройства database

```python
import virtual_network as net

net.configure(
    server="https://YOUR-SERVICE.onrender.com",
    role="database",
    device_id="db-01",
    private_key="device.key",
)
@net.on_request
def handle(source_role, data):
    if data["action"] == "get":
        return {"value": 42, "requested_by": source_role}
    return {"error": "unknown action"}

net.connect()
try:
    while True:
        import time
        time.sleep(1)
finally:
    net.disconnect()
```

## 5. Пример устройства application

```python
import virtual_network as net

net.configure(
    server="https://YOUR-SERVICE.onrender.com",
    role="application",
    device_id="app-01",
    private_key="device.key",
)
net.connect()
try:
    print(net.get_devices())
    print(net.is_available("database"))
    answer = net.request("database", {"action": "get"}, timeout=10)
    print(answer)
finally:
    net.disconnect()
```

## API

- `configure(server, role, device_id, private_key, **options)`
- `connect(timeout=15)`
- `disconnect()`
- `request(role, data, timeout=None)`
- `get_devices()`
- `is_available(role)`
- `get_device(role)`
- `get_my_role()`
- `@on_request` — callback `(source_role, data) -> result`

## Ограничения этой версии

1. LAN direct path ещё не включён, поэтому экономии трафика Render пока нет.
2. Онлайн-реестр хранится в памяти процесса. Для одного Render instance это подходит для MVP, но перезапуск очищает presence; для нескольких инстансов нужен Redis/PostgreSQL и общий pub/sub.
3. В текущем протоколе сервер видит содержимое RPC. TLS защищает транспорт до Render, но не обеспечивает end-to-end шифрование payload между клиентами. Для production добавьте E2E шифрование на ключах устройств.
4. Проверка доступности основана на heartbeat и отражает состояние на момент последнего обновления.
5. Если соединение оборвалось во время запроса, результат операции может быть неизвестен; автоматического повтора нет.

Не используйте этот MVP для недоверенных сетей или критичных данных без реализации LAN TLS, E2E encryption, ограничения размера сообщений, rate limiting, постоянного реестра и тестов отказоустойчивости.
