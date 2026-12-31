# Architecture

Status: steps 0 to 2 [below](#steps) are implemented. Step 2 runs on a real Hailo-8L since 30 December 2026.

The app tells Home Assistant **who** is at the desk. What happens then is an ordinary automation.

```
presence sensor (optional) ──► switch "Recognition"
                                     │ on
CSI camera ──► 1. is anyone there? ──► 2. where is the face? ──► 3. whose face? ──► 4. decision ──► MQTT ──► Home Assistant
               Hailo or CPU            CPU                       CPU                CPU
```

## Layers

Each layer runs only when the one before it has found something, so an empty room costs almost nothing. Every layer has a CPU version: the camera network and Hailo make it cheaper or faster, but are never required.

| Layer | Accelerated | Always available | Rate |
|---|---|---|---|
| 1. Someone in the picture | YOLOX on Hailo, later perhaps a network inside the Sony IMX500 | difference between small frames | five times a second, all the time |
| 2. Find the face | – | YuNet | twice a second, only while someone is there |
| 3. Describe the face | ArcFace R50 on Hailo, only when it is chosen in the options | SFace | for every face that is large enough and looks at the camera |
| 4. Decide | – | several matching frames in a row, a delay before "gone" | with layer 3 |

The IMX500 runs one network at a time and no face network is available for it, so it gets layer 1. It delivers the picture together with the result, so layers 2 and 3 use the same frame.

The version of layer 1 is chosen at start: Hailo if it works, otherwise the CPU, with a line in the log. If the chip fails later, the app goes on with the CPU until the camera process is restarted.

## Constraints that shaped this

| Fact | Consequence |
|---|---|
| The IMX500 driver loads `imx500_loader.fpk` and `imx500_firmware.fpk` from the **host** when a network is used. Home Assistant OS 18.5 does not have them, and an app cannot put them there | The camera layer is optional. Plain video does not need the files. See [Camera firmware](#camera-firmware) |
| Docker hides `/sys/firmware`, so libcamera names the camera differently from what picamera2 looks for | The lookup is bypassed when the network is loaded |
| The driver keeps a network that failed to start and then refuses plain video as well | The network is always cleared, also after a crash |
| HailoRT must be exactly the version of the host driver (4.21.0 in Home Assistant OS 18.5) | It is pinned. After an OS update that changes the driver, the app continues on the CPU until its own update |
| The published Python module of HailoRT 4.21.0 is built for numpy 1, which does not exist for Python 3.13 of Debian 13 | `detect.c`, a small library over the C interface of HailoRT, returns the best score of each class. It is compiled during the image build |
| Without the HailoRT service one process owns the chip | Another app using Hailo (Whisper, Frigate) means the CPU here. Documented, not worked around |
| The weights of InsightFace (SCRFD, ArcFace) are for non-commercial research only. The model zoo of Hailo lists them as MIT, which is the license of their code | YuNet (MIT) and SFace (Apache-2.0) on the CPU are the default. ArcFace is not part of the image: the app downloads it from Hailo when somebody chooses it and so accepts the terms |
| Descriptions of different models cannot be compared | Only the pictures of faces are stored. They are described again at every start |
| Home Assistant OS reserves only 64 MB of contiguous memory (CMA) and shares it with the display. On a Pi 5 Raspberry Pi OS takes camera buffers from normal memory through a link that Home Assistant OS does not have | `camera.py` asks for `/dev/dma_heap/system` first |
| Camera and Hailo libraries can crash or hang | `camera.py` runs in a separate process and tells the server one JSON line per picture. The server restarts it when it ends or is silent for 30 seconds |
| The Raspberry Pi camera packages follow Debian's Python | Base image `debian:trixie-slim` with Python 3.13, not `python:*` |

## Measured

Raspberry Pi 5 (8 GB), Home Assistant OS 18.5, 2026-12-29, with the hardware check:

| What | Result |
|---|---|
| Camera, 1280x720 | 31.5 frames a second |
| Find faces on the CPU (YuNet, 640x360) | 30 ms a picture |
| Describe a face on the CPU (SFace) | 180 ms |
| Describe a face on the Hailo-8L (ArcFace R50) | 29 ms, while YOLOX shares the chip |
| Hailo-8L, MobileNetV2 | about 418 pictures a second, 2.2 ms each |
| The whole app 0.1.0 with someone in the picture | 2.3% of the processor, 207 MB of memory (one sample) |
| The whole app 0.2.0 with Hailo and someone in the picture | 3.0% and 3.8% of the processor, 352 and 383 MB of memory (two samples) |
| The same while the video of the page is watched | 9.4% of the processor on average, 397 MB of memory, about 6 Mbit/s (one watch of 20 seconds) |
| Network inside the IMX500 | does not start: the kernel finds no `imx500_loader.fpk` |

Faces are searched for twice a second, 30 ms each, so moving that to the chip would save little.

## Models for Hailo

From the [model zoo](https://github.com/hailo-ai/hailo_model_zoo/tree/v2.15/docs/public_models/HAILO8L) for HailoRT 4.21. Accuracy and pictures a second on a Hailo-8L as published by Hailo:

| Task | Model | Accuracy, speed | License | Decision |
|---|---|---|---|---|
| People and objects | YOLOX-S (leaky) | 37.3 mAP, 109 | Apache-2.0 | used: the list of objects comes ready from HailoRT |
| | DAMO-YOLO T | 40.7 mAP, 124 | Apache-2.0 | better, but its raw output has to be decoded by us |
| | YOLOv8, v11 | 44.0 and 45.4 mAP (S), 109 and 91 | AGPL-3.0 | not needed with the two above |
| Faces | SCRFD 2.5G | 76.3 mAP, 200 | weights for research only | not used |
| | RetinaFace MobileNet | 81.3 mAP, 75 | MIT | possible; finds smaller faces, but those are too small to compare |
| Whose face | ArcFace R50 | 99.7 % LFW, 92 | weights for research only | an option, downloaded by the user |
| | ArcFace MobileFaceNet | 99.4 % LFW, 1666 | weights for research only | not used, no better than SFace |
| Pose | CenterPose, YOLOv8-Pose S | 53.4 and 56.4 mAP, 56 and 107 | MIT, AGPL-3.0 | no entity needs it yet |

## Home Assistant side

- **Entities** through MQTT discovery (`services: mqtt:want`; the Supervisor supplies the login): occupancy "Someone", sensor "Person" (a name, `stranger` or `nobody`; Home Assistant uses `unknown` for a sensor without a value), switch "Recognition". The alternatives are worse: states written through the API disappear at a restart and have no unique ID, and a custom integration is a second thing to install.
- **Page** through Ingress: live video, adding and deleting people. The video is a stream of JPEG pictures, because the Raspberry Pi 5 has no hardware encoder for video. Each comes after its length: Ingress removes the boundary from the content type of a usual MJPEG stream, and the browser then shows nothing. While it is watched the camera takes 20 to 30 pictures a second instead of five; people and faces are looked for as often as before, in a thread of their own. The Supervisor lets only administrators in. No port is published, and only the Ingress address of the Supervisor is served.
- **Permissions**: `video`, `udev` and the DMA heaps, `/dev/hailo0`. No `full_access`, no privileges, no Home Assistant API and no token. An AppArmor profile is written once the set of files is known from a real run.
- **Architecture**: `aarch64` only, tested on a Raspberry Pi 5.
- **Packaging** as in [wyoming-tinyasr](https://github.com/Joni-Lover/wyoming-tinyasr): everything pinned by digest or checksum, prebuilt signed images from the first release on, translations, tests without hardware.

## Decision

- **Someone** turns on at once when a face is seen, or after three moving pictures in a row. A change of nearly the whole picture is the light, not a person. It turns off after the delay from the options (30 seconds) without movement and faces.
- Each person is followed by the box YOLOX draws: boxes that overlap by 0.3 or more in two pictures are the same person, and for half a second also a box of similar size whose centre is within half a width of the old one, because people walk. YOLOX can miss them meanwhile, so for one and a half seconds a whole width is allowed; the nearest person is taken. A new box takes the place of the nearest person without a name who has just been lost; a person with a name is never replaced like that, so the name cannot pass on. A box that lies within another of similar size (head and shoulders within the whole figure) is not counted; a much smaller one is somebody behind. A new person needs a score of 0.7, one who is followed already 0.6: a thing in an empty room got up to 0.55. A box from 0.5 is still followed, but after five seconds without a better one or a face the person is gone. While somebody has 0.6 or more, **Someone** stays on and faces are searched for. Without Hailo, and when YOLOX misses somebody whose face is found, the space around the face takes the place of the box; the box replaces it as soon as there is one.
- A name belongs to one followed person: the smallest box around the face. A person has one face in a picture, the largest in the box, and a box more than six times as wide as the face is somebody else's; the other face is a person behind, whose own box is missing. It changes when three of the last five comparable faces of that person have the same name; `stranger` needs all five. It stays when the face is turned away and goes with the person. Two people who cross closely can swap names until their faces are compared again.
- With SFace, faces smaller than 60 pixels or turned to the side only count as someone. ArcFace compares them too, but they need a similarity of 0.4 and never make a `stranger`: in a real room a known person had 0.37 to 0.56 at 35 to 60 pixels or turned, somebody else 0.22 at most in 298 pictures.
- The camera gives 1280x960, the whole sensor. 16:9 cuts an eighth off the top and the bottom, and with it the head of a person who sits close.
- Two faces are the same person from a similarity of 0.363, the value recommended for SFace. In a test with portraits of three astronauts, the same person had 0.68 or more and different people 0.11 or less. Pictures from a real desk will be less clear.
- For ArcFace R50 the limit is 0.35. With the same portraits and five pictures of one person at a desk, the same person had 0.69 or more and different people 0.07 or less (SFace: 0.54 and 0.18).
- The camera process owns the chip, so it compares the faces and describes the stored pictures itself. The server only adds and deletes pictures.
- With several known people the nearest one, by the size of the box, is **Person**. Another one has to be 1.5 times larger to take over. **People** lists everybody.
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

- Pictures and descriptions stay on the device. Live pictures are kept in memory, never on disk. Only with the option "Allow snapshots", off by default, a button sends one picture through MQTT to Home Assistant; it is not retained by the broker.
- Enrolment pictures are stored in `/data`. That puts them in Home Assistant backups, which the documentation has to say.
- A person is recognized only after being added by an administrator. Everybody else is `stranger` and nothing about them is stored.
- A photo can fool a plain camera. The documentation must say that the result is not for locks and alarms.

## Steps

0. **Hardware check** – picture, faces on the CPU, Hailo and the camera network, on the real device. Done, kept as the separate app `hardware_check/` for steps 2 and 3.
1. **Works on the CPU** – all four layers, enrolment page, MQTT entities. Written; the thresholds still have to be tried on a real desk.
2. **Hailo** – layer 1 and objects. Runs on a real chip; the score threshold for objects still has to be tried over a longer time.
3. **Camera network** – layer 1 in the IMX500, once the firmware question is answered.
4. **Publication** – the repository, CI and the release workflow exist. Still to come: a release with signed images, an AppArmor profile, a blueprint.
