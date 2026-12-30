# Architecture

Status: steps 0 and 1 [below](#steps) are implemented: everything runs on the CPU.

The app tells Home Assistant **who** is at the desk. What happens then is an ordinary automation.

```
presence sensor (optional) ──► switch "Recognition"
                                     │ on
CSI camera ──► 1. is anyone there? ──► 2. where is the face? ──► 3. whose face? ──► 4. decision ──► MQTT ──► Home Assistant
               IMX500 or CPU           Hailo or CPU              Hailo or CPU       CPU
```

## Layers

Each layer runs only when the one before it has found something, so an empty room costs almost nothing. Every layer has a CPU version: the camera network and Hailo make it cheaper or faster, but are never required.

| Layer | Accelerated | Always available | Rate |
|---|---|---|---|
| 1. Someone in the picture | SSD MobileNetV2 inside the Sony IMX500 | difference between small frames | a few times a second, all the time |
| 2. Find the face | Hailo | YuNet | only while someone is there |
| 3. Describe the face | Hailo | SFace | for every face that is large enough and looks at the camera |
| 4. Decide | – | several matching frames in a row, a delay before "gone" | with layer 3 |

The IMX500 runs one network at a time and no face network is available for it, so it gets layer 1. It delivers the picture together with the result, so layers 2 and 3 use the same frame.

With steps 2 and 3 a version of a layer will be chosen at start: accelerated if it works, otherwise the CPU, with a line in the log.

## Constraints that shaped this

| Fact | Consequence |
|---|---|
| The IMX500 driver loads `imx500_loader.fpk` and `imx500_firmware.fpk` from the **host** when a network is used. Home Assistant OS 18.5 does not have them, and an app cannot put them there | The camera layer is optional. Plain video does not need the files. See [Camera firmware](#camera-firmware) |
| Docker hides `/sys/firmware`, so libcamera names the camera differently from what picamera2 looks for | The lookup is bypassed when the network is loaded |
| The driver keeps a network that failed to start and then refuses plain video as well | The network is always cleared, also after a crash |
| HailoRT must be exactly the version of the host driver (4.21.0 in Home Assistant OS 18.5) | It is pinned. After an OS update that changes the driver, the app continues on the CPU until its own update |
| The published Python module of HailoRT 4.21.0 is built for numpy 1, which does not exist for Python 3.13 of Debian 13 | The hardware check uses `hailortcli`. For step 2: a separate process with Python 3.11, or a module built by us |
| Without the HailoRT service one process owns the chip | Another app using Hailo (Whisper, Frigate) means the CPU here. Documented, not worked around |
| The InsightFace models (SCRFD, ArcFace), also as compiled by Hailo, are for non-commercial research only | The image ships YuNet (MIT) and SFace (Apache-2.0). For Hailo: the same two compiled by us, or a file the user supplies |
| Descriptions of different models cannot be compared | Only the pictures of faces are stored. They are described again at every start |
| Camera and Hailo libraries can crash or hang | `camera.py` runs in a separate process and tells the server one JSON line per picture. The server restarts it when it ends or is silent for 30 seconds |
| The Raspberry Pi camera packages follow Debian's Python | Base image `debian:trixie-slim` with Python 3.13, not `python:*` |

## Measured

Raspberry Pi 5 (8 GB), Home Assistant OS 18.5, 2026-12-29, with the hardware check:

| What | Result |
|---|---|
| Camera, 1280x720 | 31.5 frames a second |
| Find faces on the CPU (YuNet, 640x360) | 30 ms a picture |
| Describe a face on the CPU (SFace) | not measured yet: no face was found in the picture |
| Hailo-8L, MobileNetV2 | about 418 pictures a second, 2.2 ms each |
| The whole app 0.1.0 with someone in the picture | 2.3% of the processor, 207 MB of memory (one sample) |
| Network inside the IMX500 | does not start: the kernel finds no `imx500_loader.fpk` |

At five pictures a second layer 2 is busy 30 of every 200 ms (OpenCV may use all four cores in that time), so the CPU version is not only a fallback: Hailo is an improvement for later, not a condition.

## Home Assistant side

- **Entities** through MQTT discovery (`services: mqtt:want`; the Supervisor supplies the login): occupancy "Someone", sensor "Person" (a name, `stranger` or `nobody`; Home Assistant uses `unknown` for a sensor without a value), switch "Recognition". The alternatives are worse: states written through the API disappear at a restart and have no unique ID, and a custom integration is a second thing to install.
- **Page** through Ingress: live picture, adding and deleting people. The Supervisor lets only administrators in. No port is published, and only the Ingress address of the Supervisor is served.
- **Permissions**: `video`, `udev` and the DMA heaps, with step 2 also `/dev/hailo0`. No `full_access`, no privileges, no Home Assistant API and no token. An AppArmor profile is written once the set of files is known from a real run.
- **Architecture**: `aarch64` only, tested on a Raspberry Pi 5.
- **Packaging** as in [wyoming-tinyasr](https://github.com/Joni-Lover/wyoming-tinyasr): everything pinned by digest or checksum, prebuilt signed images from the first release on, translations, tests without hardware.

## Decision

- **Someone** turns on at once when a face is seen, or after three moving pictures in a row. A change of nearly the whole picture is the light, not a person. It turns off after the delay from the options (30 seconds) without movement and faces.
- **Person** changes when three of the last five comparable faces have the same name; `stranger` needs all five. The name stays while someone is there, also when the face is turned away.
- Faces smaller than 60 pixels or turned to the side only count as someone.
- Two faces are the same person from a similarity of 0.363, the value recommended for SFace. In a test with portraits of three astronauts, the same person had 0.68 or more and different people 0.11 or less. Pictures from a real desk will be less clear.
- With several people in the picture the largest face counts.
- A portrait on the wall in view of the camera is a face too. Point the camera so that it does not see one.

## Presence sensor

Not needed: layer 1 does the same job. With one, the camera can stay off until somebody comes, which is better for privacy and heat.

The app does not read the sensor. It offers the switch "Recognition", on by default, and an automation (a blueprint will be supplied) turns it on and off. So a radar, a motion sensor, a door or a computer being unlocked all work, and the app needs no access to Home Assistant.

### Radar of the ESP32-S3-BOX-3

The dock has an AT581x radar. Without the `at581x` component it runs with the defaults of the chip, and its output switches every few seconds. This ESPHome configuration makes the hold time and the distance adjustable from Home Assistant. The radar forgets its settings without power, so they are sent at every start.

```yaml
esphome:
  on_boot:
    priority: -100
    then:
      - script.execute: radar_apply

at581x:
  id: radar
  i2c_id: bus_b # the bus of the dock: SDA GPIO41, SCL GPIO40

script:
  - id: radar_apply
    then:
      - at581x.settings:
          id: radar
          sensing_distance: !lambda "return (int) id(radar_distance).state;"
          trigger_base: 500ms
          trigger_keep: !lambda "return (int) id(radar_hold).state * 1000;"

number:
  - platform: template
    id: radar_distance
    name: Radar distance
    entity_category: config
    min_value: 0
    max_value: 1023
    step: 1
    initial_value: 823 # default of the component
    restore_value: true
    optimistic: true
    on_value:
      - script.execute: radar_apply
  - platform: template
    id: radar_hold
    name: Radar hold time
    entity_category: config
    unit_of_measurement: s
    min_value: 1
    max_value: 60
    step: 1
    initial_value: 20
    restore_value: true
    optimistic: true
    on_value:
      - script.execute: radar_apply
```

To calibrate: sit still and raise the hold time until the sensor stays on, then leave and change the distance until it no longer reacts to the rest of the room. The unit of the distance is not documented.

## Camera firmware

`/usr/lib/firmware/updates` of Home Assistant OS points to `/mnt/data/supervisor/firmware`, a folder that survives updates. The two files of the Raspberry Pi package `imx500-firmware` could go there from a host shell, once. **Not tried yet.** For a public app the right way is to ask Home Assistant OS to include them.

## Privacy

- Pictures and descriptions stay on the device. Live pictures are kept in memory, never on disk.
- Enrolment pictures are stored in `/data`. That puts them in Home Assistant backups, which the documentation has to say.
- A person is recognized only after being added by an administrator. Everybody else is `stranger` and nothing about them is stored.
- A photo can fool a plain camera. The documentation must say that the result is not for locks and alarms.

## Steps

0. **Hardware check** – picture, faces on the CPU, Hailo and the camera network, on the real device. Done, kept as the separate app `hardware_check/` for steps 2 and 3.
1. **Works on the CPU** – all four layers, enrolment page, MQTT entities. Written; the thresholds still have to be tried on a real desk.
2. **Hailo** – layers 2 and 3, if the check shows that it is worth it.
3. **Camera network** – layer 1 in the IMX500, once the firmware question is answered.
4. **Publication** – the repository, CI and the release workflow exist. Still to come: a release with signed images, an AppArmor profile, a blueprint.
