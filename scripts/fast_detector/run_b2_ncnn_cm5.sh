#!/usr/bin/env bash
# Run from a fresh staged experiment directory on CM5.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="$HOME/projects/searchdiffusion-cm5/.venv/bin/python"
baseline="$HOME/projects/fast-detector-cm5-ncnn320-20261201-01"
sha256sum --strict -c SHA256SUMS
ln -s "$baseline/data" data
for cell in r1:B0 r1:B2 r2:B2 r2:B0; do
  round=${cell%:*}
  variant=${cell#*:}
  if [[ ! -d "$round" ]]; then
    mkdir "$round"
    ln -s ../data ../B0 ../B2 "$round/"
  fi
  # Put each pair in a comparable thermal band before the watchdog preflight.
  # The guard still owns all authoritative runtime safety checks.
  for ((attempt=0; attempt<60; attempt++)); do
    read -r temp < /sys/class/thermal/thermal_zone0/temp
    [[ $temp =~ ^[0-9]+$ ]] || exit 2
    ((temp < 75000)) || exit 2
    if ((temp <= 52000)); then break; fi
    sleep 1
  done
  ((temp <= 52000)) || exit 2
  printf 'Starting %s, temperature %s m°C\n' "$cell" "$temp"
  "$py" -B safety_v5.py --mode model --output "$round/$variant-guard" -- \
    "$py" -B cm5_ncnn_pilot.py --root "$round" --variant "$variant" --size 320 --threads 2 --backend ncnn
  printf 'Completed %s\n' "$cell"
done
