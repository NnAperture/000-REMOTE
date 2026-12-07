
import json
import base64
from pathlib import Path

from nacl.signing import SigningKey
from virtual_network import VirtualNetwork


BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"

network = None
connected_role = None

def handle_request(sender, message):
    print(f"\nПолучено сообщение от {sender}: {message}")
    return f"Сообщение получено клиентом {connected_role}"

def save_config(config):
    temp = CONFIG_FILE.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4, ensure_ascii=False)
    temp.replace(CONFIG_FILE)


def read_private_key(value):
    value = str(value).strip()

    if len(value) < 240:
        path = Path(value)
        if not path.is_absolute():
            path = BASE_DIR / path
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()

    raw = base64.b64decode(value, validate=True)

    if len(raw) != 32:
        raise ValueError("Неверная длина Ed25519 private key")

    return raw


def encode_private_key(raw):
    return base64.b64encode(raw).decode("ascii")


def normalize_config(config):
    config.setdefault("server", config.get("server_url", ""))
    config.setdefault("clients", {})
    config.setdefault("active_client", None)

    clients = {}

    for old_key, old_peer in config["clients"].items():
        if not isinstance(old_peer, dict):
            raise ValueError(f"Некорректная запись клиента: {old_key}")

        role = old_peer.get("role", old_peer.get("name", old_key))
        device_type = old_peer.get("type", "unknown")

        raw_private = read_private_key(old_peer["private_key"])
        signing_key = SigningKey(raw_private)

        clients[role] = {
            "type": device_type,
            "private_key": encode_private_key(raw_private),
            "public_key": base64.b64encode(
                bytes(signing_key.verify_key)
            ).decode("ascii")
        }

    config["clients"] = clients

    if config["active_client"] not in clients:
        config["active_client"] = next(iter(clients), None)

    config["DEVICE_REGISTRY"] = {
        role: {
            "type": peer["type"],
            "public_key": peer["public_key"]
        }
        for role, peer in clients.items()
    }

    save_config(config)
    return config


def load_config():
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as file:
            config = json.load(file)
    else:
        config = {}

    return normalize_config(config)


def create_peer(role, device_type="unknown"):
    config = load_config()

    if not role or not role.replace("_", "").replace("-", "").isalnum():
        print("Недопустимое имя роли")
        return

    if role in config["clients"]:
        print("Такая роль уже существует")
        return

    key = SigningKey.generate()

    config["clients"][role] = {
        "type": device_type,
        "private_key": encode_private_key(bytes(key)),
        "public_key": base64.b64encode(
            bytes(key.verify_key)
        ).decode("ascii")
    }

    if config["active_client"] is None:
        config["active_client"] = role

    config["DEVICE_REGISTRY"] = {
        name: {
            "type": peer["type"],
            "public_key": peer["public_key"]
        }
        for name, peer in config["clients"].items()
    }

    save_config(config)
    print(f"Клиент создан: {role}")
    print(f"Тип: {device_type}")


def show_peers():
    config = load_config()

    if not config["clients"]:
        print("Клиентов пока нет")
        return

    for role, peer in config["clients"].items():
        marker = " [SELECTED]" if role == config["active_client"] else ""
        print(f"{role} | {peer['type']}{marker}")


def switch_peer(role):
    global network, connected_role

    config = load_config()

    if role not in config["clients"]:
        print("Клиент не найден")
        return

    if network:
        network.disconnect()
        network = None
        connected_role = None

    config["active_client"] = role
    save_config(config)

    print("Активный клиент:", role)


def show_server_config():
    config = load_config()
    print(json.dumps(
        config["DEVICE_REGISTRY"],
        indent=4,
        ensure_ascii=False
    ))


def connect_peer():
    global network, connected_role

    config = load_config()
    role = config["active_client"]

    if not role:
        print("Сначала создай клиента")
        return

    if not config["server"]:
        print("Не указан адрес сервера в config.json")
        return

    if network:
        print(f"Уже подключено: {connected_role}")
        return

    peer = config["clients"][role]

    candidate = VirtualNetwork(
        server=config["server"],
        role=role,
        private_key=peer["private_key"]
    )
    candidate.on_request(handle_request)

    try:
        candidate.connect()
    except Exception:
        candidate.disconnect()
        raise

    network = candidate
    connected_role = role

    print(f"Подключено к серверу под ролью: {connected_role}")


def disconnect_peer():
    global network, connected_role

    if not network:
        print("Нет подключения")
        return

    network.disconnect()
    network = None
    connected_role = None

    print("Отключено")


def show_devices():
    if not network:
        print("Сначала подключись")
        return

    devices = network.get_devices()

    print("Подключённые устройства:")

    if not devices:
        print("Нет других подключённых устройств")
        return

    for role, info in devices.items():
        print(f"{role} | {info}")


def send_request(role, message):
    if not network:
        print("Сначала подключись")
        return

    if role == connected_role:
        print("Нельзя отправить запрос самому себе")
        return

    print(network.request(role, message))


def main():
    global network

    load_config()

    print("Конфигурация загружена.")
    print()
    print("Команды:")
    print("  create_peer ROLE [TYPE]")
    print("  peers")
    print("  switch ROLE")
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

            if action == "create_peer" and len(parts) in (2, 3):
                create_peer(
                    parts[1],
                    parts[2] if len(parts) == 3 else "unknown"
                )

            elif action == "peers" and len(parts) == 1:
                show_peers()

            elif action == "switch" and len(parts) == 2:
                switch_peer(parts[1])

            elif action == "connect" and len(parts) == 1:
                connect_peer()

            elif action == "disconnect" and len(parts) == 1:
                disconnect_peer()

            elif action == "devices" and len(parts) == 1:
                show_devices()

            elif action == "request" and len(parts) == 3:
                send_request(parts[1], parts[2])

            elif action == "server_config" and len(parts) == 1:
                show_server_config()

            elif action == "exit":
                break

            else:
                print("Неизвестная команда")

        except KeyboardInterrupt:
            break

        except Exception as error:
            print("Ошибка:", error)

    disconnect_peer()
    print("Программа завершена.")


if __name__ == "__main__":
    main()
