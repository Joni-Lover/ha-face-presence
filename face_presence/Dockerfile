# syntax=docker/dockerfile:1
FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS hailo
# HailoRT (MIT) has to be the version of the driver in Home Assistant OS
ADD --checksum=sha256:5eeafbe5a307514bf1a5d10e1d5acd4bb9d716a39f5056abd68981c8f8b277f1 \
    https://github.com/frigate-nvr/hailort/releases/download/v4.21.0/hailort-debian13-arm64.tar.gz /tmp/hailort.tar.gz
ADD --checksum=sha256:aafe8c737d92f7b15d4a4641e152eceaf9caffc107816b0d80b6c00c9051f640 \
    https://raw.githubusercontent.com/hailo-ai/hailort/v4.21.0/hailort/libhailort/include/hailo/hailort.h /include/hailo/
ADD --checksum=sha256:263d7d6ffaf62d77a70abee608aac53afe07afb66de511b6c1a7cc6aa74c9533 \
    https://raw.githubusercontent.com/hailo-ai/hailort/v4.21.0/hailort/libhailort/include/hailo/platform.h /include/hailo/
COPY detect.c /
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev libstdc++6 \
    && mkdir /out \
    && tar -xzf /tmp/hailort.tar.gz -C /out --strip-components=4 --wildcards '*/lib/*' \
    && gcc -shared -fPIC -O2 -Wall -Werror -I/include /detect.c -L/out -lhailort -o /out/libdetect.so \
    && rm /out/libhailort.so

# Debian 13: its Python is the one the Raspberry Pi camera packages are built for
FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
ARG BUILD_ARCH=aarch64
ARG BUILD_VERSION
LABEL \
    io.hass.type="app" \
    io.hass.arch="${BUILD_ARCH}" \
    io.hass.version="${BUILD_VERSION}"
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LIBCAMERA_LOG_LEVELS="*:WARN" \
    HAILORT_LOGGER_PATH=NONE
WORKDIR /app

ADD --chmod=644 --checksum=sha256:3a29901549ae65a910de13a32551e6eea7f45ba1fd70f0cb67e5c70d98488071 \
    https://raw.githubusercontent.com/RPi-Distro/pi-gen/ac7da68984dee90bee0e581a3dd2af067ec824bd/stage0/00-configure-apt/files/raspberrypi-archive-keyring.pgp /etc/apt/keyrings/raspberrypi.pgp
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && echo "deb [signed-by=/etc/apt/keyrings/raspberrypi.pgp] https://archive.raspberrypi.com/debian trixie main" \
        > /etc/apt/sources.list.d/raspberrypi.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3-picamera2 python3-pip \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# YuNet (MIT) and SFace (Apache-2.0) find and compare faces
ADD --checksum=sha256:ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2026may.onnx models/yunet.onnx
ADD --checksum=sha256:0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/face_recognition_sface_2021dec.onnx models/sface.onnx

# YOLOX (Apache-2.0), compiled by Hailo, finds people and objects
ADD --checksum=sha256:caa7b2e45a716445c4d0f41a0fd356ca71d202b5e5a37070e3e2eff1dca9ec1a \
    https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.15.0/hailo8l/yolox_s_leaky.hef models/yolox.hef

COPY --from=hailo /out/ /usr/local/lib/
RUN ldconfig
COPY *.py page.html ./
HEALTHCHECK --start-period=30s --interval=30s --timeout=10s \
    CMD ["python3", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8099/state', timeout=5)"]
CMD ["python3", "/app/server.py"]
