"""The entities in Home Assistant, through MQTT discovery."""

import http.client
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable, Mapping

import paho.mqtt.client as mqtt

from objects import NAMES

_LOGGER = logging.getLogger(__name__)

BASE = "face_presence"
STATUS = f"{BASE}/status"
CAMERA = f"{BASE}/camera"
HAILO = f"{BASE}/hailo"
SOMEONE = f"{BASE}/someone"
PERSON = f"{BASE}/person"
PEOPLE = f"{BASE}/people"
RECOGNITION = f"{BASE}/recognition"
SET_RECOGNITION = f"{RECOGNITION}/set"
SNAPSHOT = f"{BASE}/snapshot"
TAKE_SNAPSHOT = f"{SNAPSHOT}/take"
DISCOVERY = f"homeassistant/device/{BASE}/config"
MAX_STATE = 255  # characters Home Assistant accepts
RETRY = 60  # seconds; the broker can be installed after this app

_APP = [{"topic": STATUS}]
_APP_AND_CAMERA = [{"topic": STATUS}, {"topic": CAMERA}]
DEVICE = {
    "device": {"identifiers": [BASE], "name": "Face Presence"},
    "origin": {"name": "Face Presence", "support_url": "https://github.com/Joni-Lover/ha-face-presence"},
    "components": {
        "someone": {
            "platform": "binary_sensor",
            "unique_id": f"{BASE}_someone",
            "name": "Someone",
            "device_class": "occupancy",
            "state_topic": SOMEONE,
            "availability": _APP_AND_CAMERA,
            "availability_mode": "all",
        },
        "person": {
            "platform": "sensor",
            "unique_id": f"{BASE}_person",
            "name": "Person",
            "icon": "mdi:face-recognition",
            "state_topic": PERSON,
            "availability": _APP_AND_CAMERA,
            "availability_mode": "all",
        },
        "people": {
            "platform": "sensor",
            "unique_id": f"{BASE}_people",
            "name": "People",
            "icon": "mdi:account-group",
            "state_topic": PEOPLE,
            "availability": _APP_AND_CAMERA,
            "availability_mode": "all",
        },
        "recognition": {
            "platform": "switch",
            "unique_id": f"{BASE}_recognition",
            "name": "Recognition",
            "icon": "mdi:cctv",
            "state_topic": RECOGNITION,
            "command_topic": SET_RECOGNITION,
            "availability": _APP,
        },
    },
}


def key(name: str) -> str:
    return name.replace(" ", "_")


def object_topic(name: str) -> str:
    return f"{BASE}/object/{key(name)}"


def device(objects: Iterable[str], snapshots: bool = False) -> dict:
    """The device with a sensor for each of the chosen objects, and with snapshots when they are allowed."""
    # all but the person; Home Assistant removes a component of which only the platform is left
    components = {f"object_{key(name)}": {"platform": "binary_sensor"} for name in NAMES[1:]}
    for name in objects:
        components[f"object_{key(name)}"] |= {
            "unique_id": f"{BASE}_object_{key(name)}",
            "name": name.capitalize(),
            "icon": "mdi:shape",
            "state_topic": object_topic(name),
            "availability": [*_APP_AND_CAMERA, {"topic": HAILO}],
            "availability_mode": "all",
        }
    components |= {"snapshot": {"platform": "image"}, "take_snapshot": {"platform": "button"}}
    if snapshots:
        components["snapshot"] |= {
            "unique_id": f"{BASE}_snapshot",
            "name": "Snapshot",
            "content_type": "image/jpeg",
            "image_topic": SNAPSHOT,
            "availability": _APP_AND_CAMERA,
            "availability_mode": "all",
        }
        components["take_snapshot"] |= {
            "unique_id": f"{BASE}_take_snapshot",
            "name": "Take snapshot",
            "icon": "mdi:camera",
            "command_topic": TAKE_SNAPSHOT,
            "availability": _APP_AND_CAMERA,
            "availability_mode": "all",
        }
    return DEVICE | {"components": DEVICE["components"] | components}


class UnixConnection(http.client.HTTPConnection):
    """HTTP over the Unix socket the Supervisor gives every app."""

    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=30)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def supervisor(environ: Mapping[str, str]) -> tuple[http.client.HTTPConnection, dict[str, str]] | None:
    """The connection to the Supervisor API, None outside Home Assistant."""
    if path := environ.get("SUPERVISOR_SOCKET"):
        return UnixConnection(path), {}  # the socket identifies the app, no token
    if token := environ.get("SUPERVISOR_TOKEN"):  # Supervisors without the socket
        return http.client.HTTPConnection("supervisor", timeout=30), {"Authorization": f"Bearer {token}"}
    return None


def broker() -> dict | None:
    """Address and login of the MQTT broker, None when there is none."""
    if not (target := supervisor(os.environ)):
        return None
    connection, headers = target
    try:
        connection.request("GET", "/services/mqtt", headers=headers)
        response = connection.getresponse()
        answer = json.loads(response.read())
        return answer["data"] if response.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError) as error:
        _LOGGER.error("the Supervisor does not answer: %s", error)
        return None
    finally:
        connection.close()


class Entities:
    def __init__(
        self,
        switched: Callable[[bool], None],
        objects: Iterable[str] = (),
        snapshot: Callable[[], bytes | None] | None = None,
    ) -> None:
        self.switched = switched
        self.snapshot = snapshot  # None: snapshots are not allowed
        self.device = device(objects, snapshot is not None)
        self.connected = False
        self.states: dict[str, str] = {}
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=BASE)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.will_set(STATUS, "offline", retain=True)

    def start(self) -> None:
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        if not (login := broker()):
            _LOGGER.warning("no MQTT broker: the entities appear once one is installed, for example Mosquitto")
            while not (login := broker()):
                time.sleep(RETRY)
        self.client.username_pw_set(login.get("username"), login.get("password"))
        if login.get("ssl"):
            self.client.tls_set()
        self.client.connect_async(login["host"], int(login["port"]))
        self.client.loop_forever(retry_first_connection=True)

    def publish(self, states: dict[str, str]) -> None:
        """Send what has changed."""
        for topic, payload in states.items():
            if self.states.get(topic) != payload:
                self.states[topic] = payload
                if self.connected:
                    self.client.publish(topic, payload, qos=1, retain=True)

    def _on_connect(self, client: mqtt.Client, userdata, flags, reason, properties) -> None:
        if reason.is_failure:
            _LOGGER.error("the MQTT broker refuses the connection: %s", reason)
            return
        _LOGGER.info("connected to the MQTT broker")
        client.subscribe(SET_RECOGNITION, qos=1)
        if self.snapshot:
            client.subscribe(TAKE_SNAPSHOT, qos=1)
        client.publish(DISCOVERY, json.dumps(self.device), qos=1, retain=True)
        self.connected = True
        for topic, payload in list(self.states.items()):
            client.publish(topic, payload, qos=1, retain=True)
        client.publish(STATUS, "online", qos=1, retain=True)

    def _on_disconnect(self, client: mqtt.Client, userdata, flags, reason, properties) -> None:
        self.connected = False

    def _on_message(self, client: mqtt.Client, userdata, message: mqtt.MQTTMessage) -> None:
        if message.topic == TAKE_SNAPSHOT:
            # a message the broker has kept is not somebody who presses the button
            pressed = message.payload == b"PRESS" and not message.retain
            if pressed and self.snapshot and (picture := self.snapshot()):
                client.publish(SNAPSHOT, picture, qos=1)  # not retained: the broker must not keep it
                _LOGGER.info("a snapshot was sent to Home Assistant")
        elif message.payload in (b"ON", b"OFF"):
            self.switched(message.payload == b"ON")
