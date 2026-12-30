# Changelog

All notable changes to this app are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the app uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - unreleased

### Added

- Hailo-8L: people are found by a network instead of by movement, also when they sit still. Without the chip nothing changes.
- Sensors for objects chosen in the options, such as a cat or a cell phone.

### Changed

- The page shows a smooth video, 20 to 30 pictures a second, instead of one picture a second. The camera takes that many pictures only while the page is open, otherwise five a second as before.

### Fixed

- The camera did not always start again ("Cannot allocate memory").

## [0.1.1] - 2026-12-30

First public version.

### Added

- Icon and logo.

### Fixed

- The app shuts down cleanly when Home Assistant stops it.

## [0.1.0] - 2026-12-30

Local app: recognition on the CPU, a page to add people, entities through MQTT.
