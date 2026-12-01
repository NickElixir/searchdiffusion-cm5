#!/usr/bin/env bash
# Validate B2 against the existing camera installation on the CM5.
set -eo pipefail
owner_args=()
case "${1:-short}:$#" in
  short:0) cells=(live:30:2:20 live:30:3:20) ;;
  sustained:1)
    grep -qx 'OVERALL = 360.0' safety_v5.py
    owner_args=(--sustained)
    cells=(live:30:2:300)
    ;;
  f9:1) cells=(standalone:30:2:20 replay:30:2:20 live:30:2:20 live:15:2:20 replay:15:2:20
               replay:15:2:20 live:15:2:20 live:30:2:20 replay:30:2:20 standalone:30:2:20
               live:15:2:60 live:30:2:60) ;;
  *) echo "Usage: $0 [sustained|f9]" >&2; exit 2 ;;
esac
exec 8>"$HOME/projects/.searchdiffusion-cm5-benchmark.lock"
flock -n 8
sha256sum --strict -c SHA256SUMS
cam="$HOME/searchdiffusion-camera-test.9CjLDU"
stack="$HOME/projects/ov5647-source-build-20261123-isu6P7"
source /opt/ros/jazzy/setup.bash
source "$cam/.camera_ws_flush/install/local_setup.bash"
export PATH="$stack/prefix/bin:$PATH"
export LD_LIBRARY_PATH="$stack/prefix/lib/aarch64-linux-gnu:$stack/boost-private/usr/lib/aarch64-linux-gnu:$stack/exif-private/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROS_DOMAIN_ID=81 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir -p ros-deps
[[ -L ros-deps/yaml ]] || ln -s /usr/lib/python3/dist-packages/yaml ros-deps/yaml
export PYTHONPATH="$PWD/ros-deps${PYTHONPATH:+:$PYTHONPATH}"
py="$HOME/projects/searchdiffusion-cm5/.venv/bin/python"
exe="$cam/.camera_ws_flush/install/searchdiffusion_camera/lib/searchdiffusion_camera/camera_node"
"$py" -B -c 'import rclpy, yaml, ncnn; from sensor_msgs.msg import Image; from diagnostic_msgs.msg import DiagnosticArray'
lock="${XDG_CACHE_HOME:-$HOME/.cache}/searchdiffusion_camera/camera.lock"
mkdir -p "$(dirname "$lock")"
exec 9>>"$lock"
flock -n 9
timeout 8 rpicam-hello --list-cameras | tee detected-camera.txt
grep -qi ov5647 detected-camera.txt
flock -u 9
exec 9>&-

index=0
for cell in "${cells[@]}"; do
  IFS=: read -r mode fps t seconds <<< "$cell"
  index=$((index+1))
  tag="${fps}fps-t$t"
  profile=camera_30fps.yaml
  if ((fps == 15)); then profile=camera.yaml; fi
  input=(--camera "$exe" --profile "$profile")
  if [[ ${1:-} == f9* ]]; then
    printf -v tag '%02d-%s-%sfps-t%s' "$index" "$mode" "$fps" "$t"
    if [[ $mode != live ]]; then
      input=(--manifest "$HOME/projects/fast-detector-cm5-ncnn320-20261201-01/data/manifest.json")
    fi
    for ((attempt=0; attempt<60; attempt++)); do
      read -r temp < /sys/class/thermal/thermal_zone0/temp
      [[ $temp =~ ^[0-9]+$ ]] || exit 2
      ((temp < 75000)) || exit 2
      if ((temp <= 60000)); then break; fi
      sleep 1
    done
    if ((temp > 60000)); then
      echo "STOP: $tag did not cool to 60°C; last sample $temp m°C" >&2
      exit 2
    fi
    printf 'Starting %s at %s m°C\n' "$tag" "$temp"
  fi
  if pgrep -af '[p]ython[^ ]* .*([y]oloe|[b]enchmark|[c]m5_ncnn_pilot|[s]afety_v5)' ; then
    exit 3
  fi
  if fuser -s /dev/media[0-9]* /dev/video[0-9]*; then echo 'STOP camera device already open'; exit 2; fi
  rc=0
  OMP_NUM_THREADS=$t "$py" -B own_ros_processes.py "${owner_args[@]}" "$py" -B safety_v5.py --mode model --output "$tag-guard" -- \
    "$py" -B ros_b0_pilot.py --mode "$mode" "${input[@]}" --model B2 \
    --b2-mapping class_mapping.json \
    --sha256 5bc43ac93aa501b78a22c5092d1f804d8ed7f1f374fb8b2abd1fe44d0ba3997b \
    --out "$tag-result" --fps "$fps" --threads "$t" --seconds "$seconds" || rc=$?
  if fuser -s /dev/media[0-9]* /dev/video[0-9]*; then
    echo 'STOP device not released'
    if ((rc == 0)); then rc=2; fi
  fi
  if ((rc != 0)); then exit "$rc"; fi
  echo "Completed $tag; device released"
done
