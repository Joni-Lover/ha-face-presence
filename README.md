# Face Presence for Home Assistant

[![CI](https://github.com/Joni-Lover/ha-face-presence/actions/workflows/ci.yaml/badge.svg)](https://github.com/Joni-Lover/ha-face-presence/actions/workflows/ci.yaml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**English** · [Русский](README.ru.md)

A Home Assistant app (formerly "add-on") that tells Home Assistant **who sat down at the desk**. A Raspberry Pi camera sees you, the app recognizes your face on the device itself, and an ordinary automation does the rest.

> **Status: experimental.** The camera, the entities and the page run on a Raspberry Pi 5. Recognition was tested with portrait photos, not yet in daily use at a real desk.

## What you get

- Four entities through MQTT: **Someone** (occupancy), **Person** (a name, `stranger` or `nobody`), **People** (everybody in the picture) and the switch **Recognition**, which also turns the camera off.
- A page inside Home Assistant to add people with a few pictures. Only administrators can open it.
- No cloud and no accounts: pictures stay on your device.
- Little load: about 2 % of the processor and 200 MB of memory on a Raspberry Pi 5 (one sample).

**Do not use it for locks and alarms:** a photo can fool a camera.

## What you need

- Raspberry Pi 5 with Home Assistant OS. Other models are not tested.
- A Raspberry Pi camera on the CSI connector. Tested with the AI Camera (Sony IMX500), used as an ordinary camera.
- An MQTT broker, such as the **Mosquitto broker** app, and the MQTT integration.

Optional: a **Hailo-8L** accelerator. With it the app finds people even when they sit still, and tells Home Assistant about objects you choose, such as a cat or a cell phone. Without it people are noticed by movement. A presence sensor is optional too.

## Installation

1. Add this repository to your app store:

   [![Add repository to Home Assistant](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2FJoni-Lover%2Fha-face-presence)

   Or go to **Settings → Apps → Install app**, open the **⋮** menu → **Repositories** and add `https://github.com/Joni-Lover/ha-face-presence`.
2. Stop other apps that use the camera.
3. Install **Face Presence** and start it. The image is built on your device, which takes about five minutes.
4. Open its web interface and add yourself.

Everything else is in [the app documentation](face_presence/DOCS.md). The repository also has **Face Presence hardware check**, a separate app that shows what the camera, Hailo and the network inside the IMX500 can do on your device.

## Contributing

Bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems [privately](SECURITY.md). How the app works and what comes next is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License and credits

The code of this repository is licensed under [GPL-3.0](LICENSE). The main components of the app image:

| Component | License |
|---|---|
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), finds faces | MIT |
| [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), compares faces | Apache-2.0 |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), finds people and objects, compiled by [Hailo](https://github.com/hailo-ai/hailo_model_zoo) | Apache-2.0 |
| [HailoRT](https://github.com/hailo-ai/hailort) | MIT |
| [OpenCV](https://github.com/opencv/opencv) | Apache-2.0 |
| [Picamera2](https://github.com/raspberrypi/picamera2) | BSD-2-Clause |
| [libcamera](https://libcamera.org/) | LGPL-2.1-or-later |
| [Eclipse Paho MQTT](https://github.com/eclipse-paho/paho.mqtt.python) | EPL-2.0 or BSD-3-Clause |

This project is not affiliated with Home Assistant, the Open Home Foundation, Raspberry Pi, Sony or Hailo.
