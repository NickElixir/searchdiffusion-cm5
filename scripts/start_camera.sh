#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/camera_common.sh"

namespace=
config=
while (($#)); do
    case "$1" in
        --namespace) (($# >= 2)) || die 'Укажите namespace.'; namespace=$2; shift;;
        --config) (($# >= 2)) || die 'Укажите путь к YAML.'; config=$2; shift;;
        -h|--help)
            printf 'Usage: %s [--namespace drone1] [--config searchdiffusion_camera/config/camera.yaml]\n' "$0"
            exit 0;;
        *) die "Неизвестный параметр: $1";;
    esac
    shift
done

[[ $EUID != 0 ]] || die 'Не запускайте камеру через sudo.'
stack_env
ros_env overlay
ros2 pkg prefix searchdiffusion_camera >/dev/null || die 'Пакет searchdiffusion_camera не собран.'
args=("namespace:=$namespace")
if [[ -n $config ]]; then
    [[ -f $config && -r $config ]] || die "Не удалось открыть YAML: $config"
    args+=("config:=$(realpath -- "$config")")
fi
camera_devices || die 'Нет доступной пары /dev/media* и /dev/video*. Проверьте драйверы и группу video.'
(
    lock_camera
    check_idle
    camera_list || die 'OV5647 не обнаружена — проверьте шлейф при отключённом питании и DT.'
)
# Jazzy launch can orphan a node if given TERM directly; the supervisor forwards INT.
exec /usr/bin/python3 "$CAMERA_ROOT/scripts/camera_launch_supervisor.py" \
    ros2 launch searchdiffusion_camera camera.launch.py "${args[@]}"
