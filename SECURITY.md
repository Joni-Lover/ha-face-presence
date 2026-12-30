# Security policy

## Supported versions

Only the latest version receives fixes.

## Reporting a vulnerability

Please do not open a public issue. Report it privately through [GitHub security advisories](https://github.com/Joni-Lover/ha-face-presence/security/advisories/new). Include the app version, what an attacker can do and how to reproduce it. Do not attach pictures of people. You can expect an answer within two weeks.

## Scope

- The page of the app is served only to Home Assistant, which lets administrators in. No port is published on your network.
- The names of recognized people are sent to your MQTT broker, where every client that may read its topics can see them.
- A photo can fool the camera. This is a known limit and not a vulnerability: do not use the app for locks and alarms.
