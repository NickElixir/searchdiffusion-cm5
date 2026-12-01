#!/usr/bin/env bash
# Opt-in hardware test: run on a stationary, powered-on CM5 with OV5647 connected.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(mkdir -p -- "${1:-$root/results/camera-smoke}" && realpath -- "${1:-$root/results/camera-smoke}")
[[ ! -e "$out/frame.png" && ! -e "$out/hardware-smoke.txt" ]] ||
    { printf 'Choose a new test artifact directory.\n' >&2; exit 1; }
exec > >(tee "$out/hardware-smoke.txt") 2>&1
export ROS_DOMAIN_ID=${CAMERA_SMOKE_DOMAIN_ID:-78}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
config=()
if [[ -n ${CAMERA_SMOKE_CONFIG:-} ]]; then config=(--config "$CAMERA_SMOKE_CONFIG"); fi
min_fps=${CAMERA_SMOKE_MIN_FPS:-0}
pid=
stop_camera() {
    local signal=${1:-TERM}
    if [[ -n $pid ]]; then
        kill -s "$signal" "$pid" 2>/dev/null || true
        local status=0
        wait "$pid" || status=$?
        pid=
        return "$status"
    fi
}
trap 'stop_camera || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_camera() {
    # Give a background launch the default SIGINT disposition.
    /usr/bin/python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])' \
        "$root/scripts/start_camera.sh" --namespace camera_smoke "${config[@]}" > "$out/$1.txt" 2>&1 &
    pid=$!
}
wait_for_node() {
    for _ in {1..5}; do
        if "$root/scripts/check_camera.sh" --namespace camera_smoke --stream "$@"; then return 0; fi
        kill -0 "$pid" 2>/dev/null || return 1
    done
    return 1
}
verify_released() {
    if pgrep -a -u "$UID" -x 'rpicam-vid|camera_node'; then
        printf 'A camera process is still running after shutdown.\n' >&2; return 1
    fi
    "$root/scripts/check_camera.sh"
}
date -Is
"$root/scripts/setup_camera.sh" --check
"$root/scripts/check_camera.sh"
start_camera launch-first
# Allow discovery to start before launching the subscriber; a failed test must not be masked.
sleep 2
"$root/scripts/check_camera.sh" --namespace camera_smoke --duration 60 --min-fps "$min_fps" --snapshot "$out/frame.png"
stop_camera INT
printf 'SIGINT: launch exited; checking device release.\n'
verify_released
start_camera launch-restart
sleep 2
wait_for_node --duration 2 --min-fps "$min_fps"
stop_camera TERM
printf 'SIGTERM: launch exited; checking device release.\n'
verify_released
printf 'PASS: hardware smoke completed, including restart.\n'
