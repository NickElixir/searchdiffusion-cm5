#!/usr/bin/env bash
# Run in a freshly staged CM5 directory; use the existing FP32 pilot and guard.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
py="$HOME/projects/searchdiffusion-cm5/.venv/bin/python"
exec 9>"$HOME/projects/.searchdiffusion-cm5-benchmark.lock"
flock -n 9
sha256sum --strict -c SHA256SUMS
ln -s "$HOME/projects/fast-detector-cm5-ncnn320-20261201-01/data" data
"$py" -B -c 'import ncnn, numpy, PIL; print(ncnn.__version__, numpy.__version__, PIL.__version__)'
uname -a
free -m
df -h .
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor

# Reverse the order in round 2 to balance drift across models and thread counts.
for cell in r1:1:A0 r1:1:B2 r1:4:B2 r1:4:A0 r1:2:A0 r1:2:B2 r1:3:B2 r1:3:A0 \
            r2:3:A0 r2:3:B2 r2:2:B2 r2:2:A0 r2:4:A0 r2:4:B2 r2:1:B2 r2:1:A0; do
  IFS=: read -r round threads variant <<< "$cell"
  root="$round-t$threads"
  if [[ ! -d "$root" ]]; then
    mkdir "$root"
    ln -s ../data ../A0 ../B2 "$root/"
  fi
  for ((attempt=0; attempt<60; attempt++)); do
    read -r temp < /sys/class/thermal/thermal_zone0/temp
    [[ $temp =~ ^[0-9]+$ ]] || exit 2
    ((temp < 75000)) || exit 2
    if ((temp <= 52000)); then break; fi
    sleep 1
  done
  ((temp <= 52000)) || exit 2
  # Also check for older bench entry points that don't yet take the shared lock.
  if pgrep -af '[p]ython[^ ]* .*([y]oloe|[b]enchmark|[c]m5_ncnn_pilot|[s]afety_v5)' ; then
    exit 3
  fi
  printf 'Starting %s, temperature %s m°C\n' "$cell" "$temp"
  OMP_NUM_THREADS="$threads" "$py" -B safety_v5.py --mode model \
    --output "$root/$variant-guard" -- "$py" -B cm5_ncnn_pilot.py \
    --root "$root" --variant "$variant" --size 320 --threads "$threads" --backend ncnn
  printf 'Completed %s\n' "$cell"
done
