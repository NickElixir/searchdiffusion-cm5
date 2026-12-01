#!/usr/bin/env bash
# Internal helper called only by approved setup_camera.sh --build-stack.
build_camera_stack() (
    [[ ! -e "$CAMERA_STACK_PREFIX" && "$CAMERA_STACK_PREFIX" = /* ]] ||
        die 'Префикс сборки должен быть новым абсолютным путём.'
    local work part
    work=$(mktemp -d)
    printf 'Логи и исходники сборки: %s\n' "$work"
    export PATH=/usr/bin:/bin
    unset PKG_CONFIG_LIBDIR LIBCAMERA_IPA_MODULE_PATH LIBCAMERA_IPA_PROXY_PATH
    export PKG_CONFIG_PATH="$CAMERA_STACK_PREFIX/lib/aarch64-linux-gnu/pkgconfig"
    export LD_LIBRARY_PATH="$CAMERA_STACK_PREFIX/lib/aarch64-linux-gnu"
    fetch_src() {
        local part=$1 rev=$2 hash=$3
        wget -q --timeout=30 --tries=2 -O "$work/$part.tar.gz" \
            "https://codeload.github.com/raspberrypi/$part/tar.gz/$rev"
        printf '%s  %s\n' "$hash" "$work/$part.tar.gz" | sha256sum --check -
        mkdir "$work/$part"
        tar -xzf "$work/$part.tar.gz" -C "$work/$part" --strip-components=1
    }
    fetch_src libpisp 07e61ad07596b4c5729289e9016ec19fea7f0d19 \
        6efdca42f658700c728eef93c3757964e255203e24bc5db8535894690a9ed9b5
    fetch_src libcamera 26bfadc66e8d7f727a993fe58174217b8a96f7f9 \
        d9e0940821833a418980e0ac56b2e461f83a508efe7f5656ab782640f55d50df
    fetch_src rpicam-apps ea1bbcbea049d4e914c6dff5897c714cb791dc6f \
        6a71a2f981e056a7f1022e226a34fb7f4776e1d65d14c15d369d56918b43f817
    build_part() {
        local part=$1
        shift
        meson setup "$work/build-$part" "$work/$part" --prefix "$CAMERA_STACK_PREFIX" \
            --libdir lib/aarch64-linux-gnu --buildtype release --wrap-mode nodownload "$@"
        meson compile -C "$work/build-$part" -j 1
        meson install -C "$work/build-$part" --no-rebuild
    }
    build_part libpisp -Dgstreamer=disabled
    build_part libcamera -Dpipelines=rpi/pisp -Dipas=rpi/pisp -Dgstreamer=disabled \
        -Dcam=disabled -Dqcam=disabled -Dpycamera=disabled -Dtest=false \
        -Dlc-compliance=disabled -Ddocumentation=disabled -Dv4l2=disabled
    build_part rpicam-apps -Denable_libav=disabled -Denable_drm=disabled \
        -Denable_egl=disabled -Denable_qt=disabled -Denable_opencv=disabled \
        -Denable_tflite=disabled -Denable_hailo=disabled
)
