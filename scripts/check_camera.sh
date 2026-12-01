#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/camera_common.sh"

namespace=/
require_stream=0
probe=()
while (($#)); do
    case "$1" in
        --namespace) (($# >= 2)) || die 'Укажите namespace.'; namespace=$2; shift;;
        --stream) require_stream=1;;
        --width|--height|--duration|--max-gap|--min-fps|--snapshot|--image-topic|--camera-info-topic)
            (($# >= 2)) || die "Отсутствует значение $1."
            probe+=("$1" "$2"); require_stream=1; shift;;
        -h|--help)
            printf 'Usage: %s [--namespace drone1] [--stream] [--duration SEC] [--snapshot PATH]\n' "$0"
            printf 'Stream options: --width N --height N --max-gap SEC --min-fps FPS --image-topic NAME --camera-info-topic NAME\n'
            exit 0;;
        *) die "Неизвестный параметр: $1";;
    esac
    shift
done
namespace="/${namespace#/}"
namespace=${namespace%/}
stack_env
ros_env
printf 'ROS: %s; domain: %s\n' "$ROS_DISTRO" "${ROS_DOMAIN_ID:-0}"
nodes=$(timeout 8s ros2 node list --no-daemon --spin-time 1) || die 'Не удалось прочитать ROS graph.'
if grep -Fxq "$namespace/camera_node" <<<"$nodes"; then
    printf 'ROS node: %s/camera_node (физическая камера повторно не открывается)\n' "$namespace"
    ros_env overlay
    exec ros2 run searchdiffusion_camera stream_probe --namespace "${namespace:-/}" "${probe[@]}"
fi
(( !require_stream )) || die "Не найден ROS node $namespace/camera_node."
if grep -Eq '/camera_node$' <<<"$nodes"; then
    die 'Запущен camera_node в другом namespace. Повторите с --namespace.'
fi
camera_devices || die 'Нет доступной пары /dev/media* и /dev/video*. Проверьте группу video и kernel journal.'
lock_camera
check_idle
camera_list || die 'OV5647 не обнаружена. Проверьте kernel journal и подключение при отключённом питании.'
bytes=$(timeout --kill-after=2s 10s rpicam-vid --nopreview --width 640 --height 480 \
    --framerate 15 --codec yuv420 --timeout 2000 --flush --output - | wc -c) ||
    die 'Не удалось выполнить короткий захват.'
(( bytes >= 2 * 460800 && bytes % 460800 == 0 )) ||
    die "Неверный размер захвата: $bytes байт; ожидались целые YUV420 кадры по 460800 байт."
printf 'Короткий захват: %s кадров YUV420 640×480, запрос 15 FPS. ROS stream не запущен.\n' "$((bytes / 460800))"
