# Contributing

Thank you for helping. Open an issue before a larger change, so that the direction can be agreed first. The planned steps are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#steps).

## Layout

| Path | Content |
|---|---|
| `repository.yaml` | what makes this repository an app repository |
| `face_presence/` | the app: camera process, server, page, image, configuration, user documentation |
| `hardware_check/` | a separate app that reports what the camera, Hailo and the IMX500 can do |
| `tests/` | tests of both apps without a camera, models or a broker |
| `docs/` | architecture |

## Tests

Python 3.13. The two apps have modules of the same name, so their tests run separately:

```sh
pip install -r face_presence/requirements.txt
python -m unittest discover -s tests -p test_app.py
python -m unittest discover -s tests -p test_hardware_check.py
```

The tests do not cover the camera and the models. Try changes to them on a Raspberry Pi and say so in the pull request.

## Trying your change on Home Assistant

1. Copy `face_presence/` to the `local_apps` folder of your Home Assistant. If `config.yaml` has an `image:` line, remove it in the copy, so that the image is built on the device.
2. Reload the app store and install the app from the local repository.

## Pull requests

- One topic per pull request.
- Describe user-visible changes in `face_presence/CHANGELOG.md`.
- Describe new options in every file of `face_presence/translations/` and in `face_presence/DOCS.md`.
- Never commit pictures of people, tokens or passwords. Models are downloaded during the image build and need a license that allows any use.

Contributions are licensed under [GPL-3.0](LICENSE).

## Releasing

1. Set `version` in `face_presence/config.yaml` and date the entry in `face_presence/CHANGELOG.md`.
2. Publish a GitHub release with the tag `v<version>`. The release workflow builds, signs and pushes the images.

For the very first release also:

- add `image: ghcr.io/joni-lover/ha-face-presence` to `face_presence/config.yaml`, so that Home Assistant downloads the image instead of building it;
- make the container packages `ha-face-presence` and `aarch64-ha-face-presence` public right after the workflow, or Home Assistant cannot download them.
