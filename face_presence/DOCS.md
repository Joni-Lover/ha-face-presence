# Face Presence

Tells Home Assistant whether someone is at the desk and who it is. Needs a Raspberry Pi 5 with a Raspberry Pi camera, and an MQTT broker such as the *Mosquitto broker* app together with the MQTT integration.

## Adding people

Open the page of the app (administrators only), type a name and take three to five pictures: straight, slightly turned, in day and evening light. The same name adds pictures to the same person. Ask people before you add them.

## Entities

| Entity | Values |
|---|---|
| Someone | on, off |
| Person | the name, `stranger`, or `nobody` when nobody is there or the face has not been compared yet |
| an object, such as Cat | on, off; one sensor for each object chosen in the options, only with the Hailo chip |
| Recognition | switch; off also turns the camera off, and stays off after a restart |

To greet somebody, trigger on *Person* changing to the name. To save power or for privacy, let a motion sensor or any other automation turn *Recognition* on and off.

## Options

**Delay before "nobody"**: seconds without movement and faces after which everybody has left.

**Use the Hailo chip**: on by default. Only one app can use the chip at a time, so turn it off here if another app needs it.

**Objects**: what gets its own sensor. A sensor turns on when the object was in three pictures in a row and off after ten seconds without it.

## Hailo

With a Hailo-8L the app looks for people instead of movement: somebody who sits still stays "someone", and a cat or a curtain is nobody. The page shows what the chip sees. Faces are found and compared on the CPU in any case.

Without a chip, or when it cannot be used, people are noticed by movement and the sensors of the objects are unavailable. The log says why. The chip works only while its driver in Home Assistant OS has the version this app was built for (4.21.0).

## Privacy and limits

- Everything stays on the device. The live video is kept in memory only.
- The camera and the processor work more while the page is open. Do not leave it open all day, for example on a wall display.
- The pictures of the faces you add are stored in the app and are part of its Home Assistant backups. Deleting a person deletes them from the app, not from older backups.
- **Do not use it for locks and alarms**: a photo can fool a camera.
- After removing the app, delete its device in the MQTT integration.
