# Face Presence

Tells Home Assistant whether someone is at the desk and who it is. Needs a Raspberry Pi 5 with a Raspberry Pi camera, and an MQTT broker such as the *Mosquitto broker* app together with the MQTT integration.

## Adding people

Open the page of the app (administrators only), type a name and take three to five pictures: straight, slightly turned, in day and evening light. The same name adds pictures to the same person. Ask people before you add them.

## Entities

| Entity | Values |
|---|---|
| Someone | on, off |
| Person | the name, `stranger`, or `nobody` when nobody is there or the face has not been compared yet |
| Recognition | switch; off also turns the camera off, and stays off after a restart |

To greet somebody, trigger on *Person* changing to the name. To save power or for privacy, let a motion sensor or any other automation turn *Recognition* on and off.

## Options

**Delay before "nobody"**: seconds without movement and faces after which everybody has left.

## Privacy and limits

- Everything stays on the device. The live picture is kept in memory only.
- The pictures of the faces you add are stored in the app and are part of its Home Assistant backups. Deleting a person deletes them from the app, not from older backups.
- **Do not use it for locks and alarms**: a photo can fool a camera.
- After removing the app, delete its device in the MQTT integration.
