# Face Presence

Tells Home Assistant whether someone is at the desk and who it is. Needs a Raspberry Pi 5 with a Raspberry Pi camera, and an MQTT broker such as the *Mosquitto broker* app together with the MQTT integration.

## Adding people

Open the page of the app (administrators only), type a name and take three to five pictures: straight, slightly turned, in day and evening light. The same name adds pictures to the same person. Ask people before you add them.

## Entities

| Entity | Values |
|---|---|
| Someone | on, off |
| Person | the nearest known person: the name, `stranger`, or `nobody` when nobody is there or the face has not been compared yet |
| People | everybody in the picture, for example `Ann, Bob, stranger`: names, `stranger` for an unknown face, `someone` for a person whose face has not been compared; or `nobody` |
| an object, such as Cat | on, off; one sensor for each object chosen in the options, only with the Hailo chip |
| Snapshot, Take snapshot | the last picture taken with the button; only when snapshots are allowed in the options |
| Recognition | switch; off also turns the camera off, and stays off after a restart |

To greet somebody, trigger on *Person* changing to the name. *People* is meant for a voice assistant: one line of text says who is there, without a picture. Somebody who turns away keeps the name. With the Hailo chip the name goes five seconds after the person has left the picture, also when others stay; without it, after the delay from the options without the face. The app cannot tell which of several people is speaking. To save power or for privacy, let a motion sensor or any other automation turn *Recognition* on and off.

## Options

**Delay before "nobody"**: seconds without movement and faces after which everybody has left.

**Use the Hailo chip**: on by default. Only one app can use the chip at a time, so turn it off here if another app needs it.

**Model for faces**: `sface` (default) works everywhere, on the CPU. `arcface_r50` is more accurate in published tests and runs on the Hailo chip. It is not part of the app: when you choose it, the app downloads it once from Hailo (49 MB). Its authors, [InsightFace](https://github.com/deepinsight/insightface#license), allow non-commercial research only, and by choosing it you accept their terms. If the download or the chip fails, `sface` is used. The pictures of people stay valid for both.

**Objects**: what gets its own sensor. A sensor turns on when the object was in three pictures in a row and off after ten seconds without it.

**Allow snapshots**: off by default. On, the button *Take snapshot* sends one picture of the camera to Home Assistant, where the entity *Snapshot* shows it. A script can press the button, save the picture and let an assistant look at it. While *Recognition* is off the button does nothing.

## Hailo

With a Hailo-8L the app looks for people instead of movement: somebody who sits still stays "someone", and a cat or a curtain is nobody. The page shows what the chip sees. Faces are found on the CPU in any case, and compared there unless you choose `arcface_r50`.

The chip also follows each person from picture to picture. Without a chip, or when it cannot be used, only faces are followed, people are noticed by movement and the sensors of the objects are unavailable. The log says why. The chip works only while its driver in Home Assistant OS has the version this app was built for (4.21.0).

## Privacy and limits

- Everything stays on the device. The live video is kept in memory only.
- Snapshots are the exception, and only when you allow them: every user of Home Assistant can see the last one, and what your scripts do with it, such as sending it to a cloud model, is up to you. Everybody in the room can be in it.
- The camera and the processor work more while the page is open. Do not leave it open all day, for example on a wall display.
- The pictures of the faces you add are stored in the app and are part of its Home Assistant backups. Deleting a person deletes them from the app, not from older backups.
- **Do not use it for locks and alarms**: a photo can fool a camera.
- After removing the app, delete its device in the MQTT integration.
