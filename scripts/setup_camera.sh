#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/camera_common.sh"

mode=install
build_stack=0
while (($#)); do
    case "$1" in
        --check|--dry-run)
            [[ $mode == install ]] || die 'Выберите один режим: --check или --dry-run.'
            mode=${1#--};;
        --build-stack) build_stack=1;;
        -h|--help)
            printf 'Usage: %s [--check | --dry-run] [--build-stack]\n' "$0"
            exit 0;;
        *) die "Неизвестный параметр: $1";;
    esac
    shift
done

[[ $EUID != 0 ]] || die 'Запустите setup от обычного пользователя.'
source /etc/os-release
model=$(platform_model)
printf 'Model: %s\nOS: %s\nKernel: %s\nArch: %s\n' "$model" "$PRETTY_NAME" "$(uname -r)" "$(uname -m)"
id
if [[ -r /boot/firmware/config.txt ]]; then
    grep -nE '^[[:space:]]*(camera_auto_detect|dtoverlay|include)' /boot/firmware/config.txt || true
fi

compatible=1
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(uname -m) == aarch64 && $model == *'Compute Module 5'* ]] ||
    compatible=0
ros_ready=0
[[ -r /opt/ros/jazzy/setup.bash ]] && ros_ready=1
stack_env
stack_ready=0
if command -v rpicam-hello rpicam-vid >/dev/null &&
   timeout 5s rpicam-vid --version && timeout 5s rpicam-hello --version; then
    stack_ready=1
    ldd "$(command -v rpicam-vid)" | grep -E 'lib(camera|pisp|rpicam)|not found' || true
    for module in libpisp libcamera rpicam_app; do
        PKG_CONFIG_PATH="$CAMERA_STACK_PREFIX/lib/aarch64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
            pkg-config --modversion "$module" 2>/dev/null || true
    done
fi
printf 'Compatible CM5: %s; ROS Jazzy: %s; rpicam stack: %s\n' "$compatible" "$ros_ready" "$stack_ready"

# Explicit apt mapping for this Noble/Jazzy target; package.xml remains canonical for rosdep.
deps=(python3-colcon-core python3-colcon-ros python3-colcon-python-setup-py
      python3-colcon-package-information python3-setuptools psmisc
      python3-pil python3-yaml ros-jazzy-rclpy ros-jazzy-rcl-interfaces ros-jazzy-sensor-msgs
      ros-jazzy-diagnostic-msgs ros-jazzy-ament-index-python ros-jazzy-launch
      ros-jazzy-launch-ros ros-jazzy-ros2launch)
source_deps=(build-essential meson ninja-build wget pkg-config nlohmann-json3-dev
             python3-jinja2 python3-ply python3-packaging libyaml-dev libgnutls28-dev
             liblttng-ust-dev libboost-program-options-dev libexif-dev libjpeg-dev
             libtiff-dev libpng-dev)
if (( build_stack && ! stack_ready )); then deps+=("${source_deps[@]}"); fi
missing=()
for pkg in "${deps[@]}"; do
    if [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null || true) != installed ]]; then
        missing+=("$pkg")
    fi
done
if ((${#missing[@]})); then
    printf 'Отсутствуют: %s\n' "${missing[*]}"
    apt-cache policy "${missing[@]}"
fi

if [[ $mode == check ]]; then
    dpkg-query -W 'ros-jazzy-ros-base' 'python3-pil' 'python3-yaml' '*libcamera*' '*libpisp*' '*rpicam*' 2>/dev/null || true
    ls -l /dev/media[0-9]* /dev/video[0-9]* 2>/dev/null || true
    result=0
    (( compatible && ros_ready && stack_ready && ${#missing[@]} == 0 )) || result=1
    camera_devices || { printf 'Нет доступной пары media/video nodes.\n' >&2; result=1; }
    if ((stack_ready)); then camera_list || { printf 'OV5647 не обнаружена.\n' >&2; result=1; }; fi
    exit "$result"
fi

printf 'План: workspace %s; kernel, boot config, firmware и apt sources не меняются.\n' "$CAMERA_WS"
if ((build_stack && ! stack_ready)); then
    printf 'Собрать проверенные по SHA256 исходники Raspberry Pi в %s (1 job).\n' "$CAMERA_STACK_PREFIX"
fi
printf 'Затем: colcon build --packages-select searchdiffusion_camera и диагностика камеры.\n'
((compatible)) || die 'Поддерживается Ubuntu 24.04 ARM64 на Compute Module 5.'
((ros_ready)) || die 'Сначала установите ROS 2 Jazzy согласно официальной инструкции (README).'
if ((!stack_ready)); then
    ((build_stack)) || die 'Укажите рабочий CAMERA_STACK_PREFIX или используйте --build-stack.'
    [[ ! -e "$CAMERA_STACK_PREFIX" && "$CAMERA_STACK_PREFIX" = /* ]] ||
        die 'Для --build-stack нужен новый абсолютный префикс, существующий не перезаписывается.'
fi
if ((${#missing[@]})); then
    apt_plan=$(LC_ALL=C apt-get -s --no-install-recommends --no-upgrade --no-remove install "${missing[@]}") ||
        die 'APT не может разрешить зависимости; проверьте официальные источники и индексы.'
    printf '%s\n' "$apt_plan"
    if grep -Eq '^Remv |^Inst [^ ]+ \[|^Inst (linux-|raspi-firmware|raspberrypi-|.*libcamera|.*libpisp)' <<<"$apt_plan"; then
        die 'APT запросил обновление, удаление либо изменение системного стека. Остановлено.'
    fi
fi
[[ $mode != dry-run ]] || exit 0

if ((${#missing[@]} || (build_stack && !stack_ready))); then
    [[ -t 0 ]] || die 'Системные изменения и сборка стека требуют интерактивного подтверждения.'
    read -r -p 'Выполнить показанные изменения? [yes/N] ' answer
    [[ $answer == yes ]] || die 'Изменения отменены.'
fi
if ((${#missing[@]})); then
    # No -y: apt shows its own final plan before making changes.
    sudo apt-get --no-install-recommends --no-upgrade --no-remove install "${missing[@]}"
fi
if ((!stack_ready)); then
    source "$CAMERA_ROOT/scripts/build_camera_stack.sh"
    build_camera_stack
    stack_env
fi
ros_env
if command -v rosdep >/dev/null && [[ -d "$HOME/.ros/rosdep/sources.cache" ]]; then
    rosdep check --from-paths "$CAMERA_ROOT/searchdiffusion_camera" --ignore-src \
        --rosdistro jazzy --dependency-types exec
fi
mkdir -p -- "$CAMERA_WS"
cd -- "$CAMERA_WS"
colcon build --base-paths "$CAMERA_ROOT/searchdiffusion_camera" --packages-select searchdiffusion_camera
ros_env overlay
ros2 pkg executables searchdiffusion_camera
set +e
"$CAMERA_ROOT/scripts/check_camera.sh"
check_status=$?
set -e
{
    date -Is
    printf 'Model: %s\nOS: %s\nKernel: %s\nROS: %s\nPost-check: %s\n' \
        "$model" "$PRETTY_NAME" "$(uname -r)" "$ROS_DISTRO" "$check_status"
    timeout 5s rpicam-vid --version
    for module in libpisp libcamera rpicam_app; do
        PKG_CONFIG_PATH="$CAMERA_STACK_PREFIX/lib/aarch64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
            pkg-config --modversion "$module" 2>/dev/null || true
    done
    dpkg-query -W "${deps[@]}"
    apt-cache policy "${deps[@]}"
} > "$CAMERA_WS/versions.txt"
printf 'Отчёт: %s/versions.txt\n' "$CAMERA_WS"
exit "$check_status"
