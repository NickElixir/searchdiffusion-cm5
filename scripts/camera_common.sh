#!/usr/bin/env bash
# Shared helpers; source from camera scripts only.
CAMERA_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CAMERA_WS=${CAMERA_WS:-"$CAMERA_ROOT/.camera_ws"}
CAMERA_STACK_PREFIX=${CAMERA_STACK_PREFIX:-"$HOME/.local/opt/searchdiffusion-camera-stack"}

die() { printf 'Ошибка: %s\n' "$*" >&2; exit 1; }

stack_env() {
    if [[ -d "$CAMERA_STACK_PREFIX/bin" ]]; then
        export PATH="$CAMERA_STACK_PREFIX/bin:$PATH"
        export LD_LIBRARY_PATH="$CAMERA_STACK_PREFIX/lib/aarch64-linux-gnu${CAMERA_STACK_PRIVATE_LIBS:+:$CAMERA_STACK_PRIVATE_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

ros_env() {
    [[ -r /opt/ros/jazzy/setup.bash ]] || die 'Не найден ROS 2 Jazzy в /opt/ros/jazzy.'
    set +u
    source /opt/ros/jazzy/setup.bash
    if [[ ${1:-} == overlay ]]; then
        [[ -r "$CAMERA_WS/install/local_setup.bash" ]] || die 'Сначала соберите пакет: ./scripts/setup_camera.sh'
        source "$CAMERA_WS/install/local_setup.bash"
    fi
    set -u
    [[ ${ROS_DISTRO:-} == jazzy ]] || die 'Требуется ROS 2 Jazzy.'
}

camera_devices() {
    local dev media=0 video=0
    for dev in /dev/media[0-9]* /dev/video[0-9]*; do
        [[ -c "$dev" && -r "$dev" && -w "$dev" ]] || continue
        case "$dev" in /dev/media*) media=1;; /dev/video*) video=1;; esac
    done
    (( media && video ))
}

camera_list() {
    command -v rpicam-hello rpicam-vid >/dev/null || {
        printf 'Нет rpicam-hello/rpicam-vid в PATH. Проверьте CAMERA_STACK_PREFIX.\n' >&2
        return 1
    }
    local cameras
    cameras=$(timeout 8s rpicam-hello --list-cameras) || return 1
    printf '%s\n' "$cameras"
    grep -Ei '^[[:space:]]*[0-9]+[[:space:]]*:[[:space:]]*ov5647([^[:alnum:]]|$)' <<<"$cameras" >/dev/null
}

lock_camera() {
    local dir="${XDG_CACHE_HOME:-$HOME/.cache}/searchdiffusion_camera"
    mkdir -p -- "$dir"
    exec 9>>"$dir/camera.lock"
    flock -n 9 || die 'Камера занята локальным publisher/проверкой. Проверьте namespace и ROS-топики.'
}

check_idle() {
    command -v fuser >/dev/null || die 'Для проверки занятости установите psmisc через setup.'
    local devs=() dev
    for dev in /dev/media[0-9]* /dev/video[0-9]*; do
        if [[ -c "$dev" ]]; then devs+=("$dev"); fi
    done
    if ((${#devs[@]})) && fuser -s "${devs[@]}"; then
        die 'Один из media/video интерфейсов уже открыт. Не запускаю второй захват.'
    fi
}

platform_model() {
    local path=/proc/device-tree/model
    if [[ -r $path ]]; then tr -d '\000' <"$path"; else printf 'нет данных DT'; fi
}
