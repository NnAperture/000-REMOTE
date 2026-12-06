
import json
import base64
import re

from pathlib import Path
from nacl.signing import SigningKey
from virtual_network import VirtualNetwork


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CONFIG_FILE = BASE_DIR / "config.json"
KEYS_DIR = BASE_DIR / "peer_keys"


# ==========================================
# CONFIG
# ==========================================

def save_config(config):
    temp_file = CONFIG_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    temp_file.replace(CONFIG_FILE)


def load_config():

    if not CONFIG_FILE.exists():
        config = {
            "server": "",
            "active_client": None,
            "clients": {},
            "DEVICE_REGISTRY": {}
        }

        save_config(config)

        return config

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    config.setdefault("server", config.get("server_url", ""))
    config.setdefault("active_client", None)
    config.setdefault("clients", {})
    config.setdefault("DEVICE_REGISTRY", {})

    return normalize_config(config)


# ==========================================
# KEY MANAGEMENT
# ==========================================

def save_private_key(device_id, private_key):

    KEYS_DIR.mkdir(exist_ok=True)

    key_path = KEYS_DIR / f"{device_id}.key"

    key_path.write_text(
        private_key,
        encoding="utf-8"
    )

    return str(key_path)


def normalize_private_key(device_id, value):

    if not value:
        raise ValueError(
            f"У клиента {device_id} отсутствует private_key"
        )

    value = str(value)

    # Если это существующий файл — оставляем его
    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    if path.is_file():
        return str(path)

    # Иначе пробуем распознать Base64
    try:
        raw = base64.b64decode(value, validate=True)

        if len(raw) != 32:
            raise ValueError()

        encoded = base64.b64encode(raw).decode("ascii")

        return save_private_key(device_id, encoded)

    except Exception:
        raise ValueError(
            f"Не удалось прочитать приватный ключ клиента {device_id}. "
            "Проверь private_key в config.json"
        )


# ==========================================
# CONFIG NORMALIZATION
# ==========================================

def normalize_config(config):

    config.setdefault("clients", {})

    normalized_clients = {}

    for old_id, old_peer in config["clients"].items():

        peer = dict(old_peer)

        device_id = str(
            peer.get("device_id") or old_id
        )

        if not re.fullmatch(r"[a-zA-Z0-9_-]+", device_id):
            raise ValueError(
                f"Недопустимый device_id: {device_id}"
            )

        name = peer.get("name", peer.get("role", device_id))
        role = peer.get("role", name)
        device_type = peer.get("type", "unknown")

        private_key = normalize_private_key(
            device_id,
            peer.get("private_key")
        )

        public_key = peer.get("public_key")

        if not public_key:
            raise ValueError(
                f"У клиента {device_id} отсутствует public_key"
            )

        if role in [
            item["role"]
            for item in normalized_clients.values()
        ]:
            raise ValueError(
                f"Роль {role} назначена нескольким устройствам"
            )

        normalized_clients[device_id] = {
            "name": name,
            "role": role,
            "device_id": device_id,
            "type": device_type,
            "private_key": private_key,
            "public_key": public_key
        }

    config["clients"] = normalized_clients

    # Проверяем активного клиента
    active = config.get("active_client")

    if active not in normalized_clients:
        config["active_client"] = (
            next(iter(normalized_clients), None)
        )

    # Полностью пересобираем серверный реестр
    registry = {}

    for device_id, peer in normalized_clients.items():

        registry[peer["role"]] = {
            "device_id": device_id,
            "type": peer["type"],
            "public_key": peer["public_key"]
        }

    config["DEVICE_REGISTRY"] = registry

    save_config(config)

    return config


# ==========================================
# CREATE PEER
# ==========================================

def create_peer(name, device_id, device_type="unknown"):

    config = load_config()

    if device_id in config["clients"]:
        print("Такой ID уже существует")
        return

    if any(
        peer["role"] == name
        for peer in config["clients"].values()
    ):
        print("Такая роль уже существует")
        return

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", device_id):
        print("ID может содержать только буквы, цифры, _ и -")
        return

    # Генерируем Ed25519
    key = SigningKey.generate()

    private_key = base64.b64encode(
        bytes(key)
    ).decode("ascii")

    public_key = base64.b64encode(
        bytes(key.verify_key)
    ).decode("ascii")

    private_key_path = save_private_key(
        device_id,
        private_key
    )

    # Добавляем клиента
    config["clients"][device_id] = {
        "name": name,
        "role": name,
        "device_id": device_id,
        "type": device_type,
        "private_key": private_key_path,
        "public_key": public_key
    }

    if config["active_client"] is None:
        config["active_client"] = device_id

    normalize_config(config)

    print(f"Клиент {name} создан!")
    print(f"ID: {device_id}")
    print(f"Тип: {device_type}")


# ==========================================
# SWITCH PEER
# ==========================================

def switch_peer(device_id):

    config = load_config()

    if device_id not in config["clients"]:
        print("Клиент не найден")
        return False

    config["active_client"] = device_id

    save_config(config)

    print(
        "Активный клиент:",
        config["clients"][device_id]["name"]
    )

    return True


# ==========================================
# SHOW PEERS
# ==========================================

def show_peers():

    config = load_config()

    for device_id, peer in config["clients"].items():

        active = (
            " [ACTIVE]"
            if device_id == config["active_client"]
            else ""
        )

        print(
            f"{peer['name']} | "
            f"{device_id} | "
            f"{peer['type']}"
            f"{active}"
        )


# ==========================================
# SERVER CONFIG
# ==========================================

def show_server_config():

    config = load_config()

    print(
        json.dumps(
            config["DEVICE_REGISTRY"],
            indent=4,
            ensure_ascii=False
        )
    )


# ==========================================
# CONNECT
# ==========================================

def connect_peer():

    config = load_config()

    device_id = config["active_client"]

    if not device_id:
        print("Сначала создай клиента")
        return None

    peer = config["clients"][device_id]

    if not config["server"]:
        print("Не указан адрес сервера в config.json")
        return None

    network = VirtualNetwork(
        server=config["server"],
        role=peer["role"],
        device_id=peer["device_id"],
        private_key=peer["private_key"]
    )

    network.connect()

    print("Подключено:", peer["name"])

    return network


# ==========================================
# MAIN
# ==========================================

network = None

# Исправляем конфиг при запуске
config = load_config()

print("Конфигурация проверена.")
print()
print("Команды:")
print("  create_peer NAME ID TYPE")
print("  peers")
print("  switch ID")
print("  connect")
print("  disconnect")
print("  devices")
print("  request ROLE MESSAGE")
print("  server_config")
print("  exit")


while True:

    try:

        command = input("\n> ").strip()

        if not command:
            continue

        parts = command.split(maxsplit=2)

        action = parts[0].lower()

        # CREATE
        if action == "create_peer":

            if len(parts) < 3:
                print("Использование: create_peer NAME ID TYPE")
                continue

            arguments = command.split()

            name = arguments[1]
            device_id = arguments[2]

            device_type = (
                arguments[3]
                if len(arguments) > 3
                else "unknown"
            )

            create_peer(name, device_id, device_type)

        # PEERS
        elif action == "peers":

            show_peers()

        # SWITCH
        elif action == "switch" and len(parts) == 2:

            if network is not None:
                network.disconnect()
                network = None

            switch_peer(parts[1])

        # CONNECT
        elif action == "connect":

            if network is not None:
                print("Уже подключено")
            else:
                network = connect_peer()

        # DISCONNECT
        elif action == "disconnect":

            if network is not None:
                network.disconnect()
                network = None

                print("Отключено")
            else:
                print("Нет активного подключения")

        # DEVICES
        elif action == "devices":

            if network:
                print(network.get_devices())
            else:
                print("Сначала подключись")

        # REQUEST
        elif action == "request" and len(parts) == 3:

            if network:
                role = parts[1]
                message = parts[2]

                print(
                    network.request(role, message)
                )
            else:
                print("Сначала подключись")

        # SERVER CONFIG
        elif action == "server_config":

            show_server_config()

        # EXIT
        elif action == "exit":

            if network:
                network.disconnect()

            break

        else:
            print("Неизвестная команда")

    except KeyboardInterrupt:
        if network:
            network.disconnect()
        break

    except Exception as error:
        print("Ошибка:", error)
