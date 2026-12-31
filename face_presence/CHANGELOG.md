# Changelog

All notable changes to this app are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the app uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - unreleased

### Added

- Hailo-8L: people are found by a network instead of by movement, also when they sit still. Without the chip nothing changes.
- Sensor "People": everybody in the picture, for example `Ann, Bob, stranger`.
- Option "Model for faces": ArcFace R50 on the Hailo chip, downloaded from Hailo when it is chosen. Its authors allow non-commercial research only. SFace stays the default.
- Sensors for objects chosen in the options, such as a cat or a cell phone.
- Option "Allow snapshots", off by default: a button sends one picture to Home Assistant, for example for a voice assistant.

### Changed

- The page shows a smooth video, 20 to 30 pictures a second, instead of one picture a second. The camera takes that many pictures only while the page is open, otherwise five a second as before.
- The camera shows all its sensor sees, 4:3 instead of 16:9, so the head of a person who sits close is cut off less.

### Fixed

- The camera did not always start again ("Cannot allocate memory").
- The Hailo chip stayed in use after an error.

## [0.1.1] - 2026-12-30

First public version.

### Added

- Icon and logo.

### Fixed

- The app shuts down cleanly when Home Assistant stops it.

## [0.1.0] - 2026-12-30

Local app: recognition on the CPU, a page to add people, entities through MQTT.
