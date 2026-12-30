"""What the app can use on this host. Each check runs in a process of its own: `checks.py <name> <result file>`."""

import fcntl
import json
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

MODELS = Path(__file__).parent / "models"
SNAPSHOT = Path("/tmp/snapshot.jpg")
SIZE = (1280, 720)
VIDIOC_S_CTRL = 0xC008561C
IMX500_NETWORK = 0x00982901  # V4L2_CID_USER_IMX500_NETWORK_FW_FD
IMX500_FORGET = 0x7FFFFFFF


def read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def average_ms(action, times: int = 10) -> float:
    action()  # the first run also loads the network
    start = time.perf_counter()
    for _ in range(times):
        action()
    return round((time.perf_counter() - start) * 1000 / times, 1)


def forget_network() -> None:
    """Return the IMX500 to plain video.

    The driver keeps a network it was given, even one that failed to start, and then refuses plain video too.
    """
    for device in Path("/sys/class/video4linux").glob("v4l-subdev*"):
        if (read(f"{device}/name") or "").startswith("imx500"):
            with open(f"/dev/{device.name}", "rb+", buffering=0) as node:
                fcntl.ioctl(node, VIDIOC_S_CTRL, struct.pack("Ii", IMX500_NETWORK, IMX500_FORGET))


def camera() -> dict:
    """One picture through libcamera."""
    from picamera2 import Picamera2

    SNAPSHOT.unlink(missing_ok=True)
    forget_network()
    cameras = Picamera2.global_camera_info()
    if not cameras:
        raise RuntimeError("libcamera found no camera")
    with Picamera2() as picam:
        picam.configure(picam.create_video_configuration({"size": SIZE, "format": "RGB888"}))
        picam.start()
        time.sleep(2)  # exposure and white balance settle
        start = time.perf_counter()
        for _ in range(30):
            picam.capture_metadata()
        fps = 30 / (time.perf_counter() - start)
        picam.capture_file(str(SNAPSHOT))
    return {"cameras": [info["Model"] for info in cameras], "size": SIZE, "fps": round(fps, 1)}


def camera_network() -> dict:
    """People found by a network inside the IMX500. Needs its firmware in the host system."""
    from picamera2 import Picamera2
    from picamera2.devices import IMX500

    try:
        start = time.perf_counter()
        # Docker hides /sys/firmware, so libcamera names the camera differently from what IMX500 looks for
        cameras = [info | {"Id": ""} for info in Picamera2.global_camera_info()]
        with patch.object(Picamera2, "global_camera_info", return_value=cameras):
            sensor = IMX500(str(MODELS / "person.rpk"))
        with Picamera2(sensor.camera_num) as picam:
            picam.configure(picam.create_video_configuration({"size": SIZE, "format": "RGB888"}))
            picam.start()
            while True:  # the caller stops a check that takes too long
                outputs = sensor.get_outputs(picam.capture_metadata())
                if outputs is not None:
                    return {
                        "ready_after_s": round(time.perf_counter() - start, 1),
                        "outputs": [list(output.shape) for output in outputs],
                    }
    finally:
        forget_network()


def hailortcli(*arguments: str) -> list[str]:
    process = subprocess.run(["hailortcli", *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = [line.strip() for line in process.stdout.splitlines() if line.strip()]
    if process.returncode:
        raise RuntimeError("\n".join(lines))
    return lines


def hailo() -> dict:
    """One network on the Hailo chip."""
    return {
        "driver": read("/sys/module/hailo_pci/version"),
        "chip": hailortcli("fw-control", "identify"),
        "run": hailortcli("run", str(MODELS / "hailo.hef"), "--time-to-run", "3", "--measure-latency")[-8:],
    }


def faces_cpu() -> dict:
    """Faces in the picture, found and described on the CPU."""
    import cv2

    image = cv2.imread(str(SNAPSHOT))
    if image is None:
        raise RuntimeError("there is no picture to look at")
    size = (640, 360)
    small = cv2.resize(image, size)
    detector = cv2.FaceDetectorYN.create(str(MODELS / "yunet.onnx"), "", size)
    recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "sface.onnx"), "")
    faces = detector.detect(small)[1]
    result = {
        "brightness": round(float(image.mean())),  # of 255
        "faces": 0 if faces is None else len(faces),
        "find_ms": average_ms(lambda: detector.detect(small)),
    }
    if faces is not None:
        face = recognizer.alignCrop(small, faces[0])
        result["describe_ms"] = average_ms(lambda: recognizer.feature(face))
    return result


# in this order: the picture is used by later checks
CHECKS = {
    "camera": camera,
    "faces_cpu": faces_cpu,
    "hailo": hailo,
    "camera_network": camera_network,
}


if __name__ == "__main__":
    answer = CHECKS[sys.argv[1]]() | {"kernel": platform.release()}
    Path(sys.argv[2]).write_text(json.dumps(answer))
