#!/usr/bin/env bash
# Short resolution sweep using the existing dataset, guard and NCNN pilot.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
py="$HOME/projects/searchdiffusion-cm5/.venv/bin/python"
exec 9>"$HOME/projects/.searchdiffusion-cm5-benchmark.lock"
flock -n 9
sha256sum --strict -c SHA256SUMS

for cell in 320:2:jpeg 256:3:jpeg 288:2:jpeg 416:3:jpeg 640:2:jpeg \
            640:3:jpeg 416:2:jpeg 288:3:jpeg 256:2:jpeg 320:3:jpeg \
            320:2:bgr 320:3:bgr; do
  IFS=: read -r size threads mode <<< "$cell"
  root="s$size-t$threads-$mode"
  mkdir "$root"
  ln -s "$HOME/projects/fast-detector-cm5-ncnn320-20261201-01/data" "$root/data"
  ln -s "../model-$size" "$root/B2"
  for ((attempt=0; attempt<60; attempt++)); do
    read -r temp < /sys/class/thermal/thermal_zone0/temp
    [[ $temp =~ ^[0-9]+$ ]] || exit 2
    ((temp < 75000)) || exit 2
    if ((temp <= 52000)); then break; fi
    sleep 1
  done
  ((temp <= 52000)) || exit 2
  if pgrep -af '[p]ython[^ ]* .*([y]oloe|[b]enchmark|[c]m5_ncnn_pilot|[s]afety_v5)' ; then
    exit 3
  fi
  printf 'Starting %s, temperature %s m°C\n' "$cell" "$temp"
  OMP_NUM_THREADS="$threads" "$py" -B safety_v5.py --mode model \
    --output "$root/B2-guard" -- "$py" -B cm5_ncnn_pilot.py \
    --root "$root" --variant B2 --size "$size" --threads "$threads" --backend ncnn \
    --input-mode "$mode" --samples 24
  printf 'Completed %s\n' "$cell"
done
