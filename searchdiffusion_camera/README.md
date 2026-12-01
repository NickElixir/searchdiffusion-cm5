# searchdiffusion_camera

Публикует изображения с CSI-камеры OV5647 в ROS 2. Рассчитан на Raspberry Pi
**Compute Module 5**, Ubuntu Server 24.04 ARM64 и ROS 2 Jazzy. Не предназначен
для обычной Raspberry Pi 5 или USB-камер. ML-зависимостей нет.

## Быстрая установка

Все команды выполняйте **на CM5 по SSH**, от обычного пользователя.
**Камеру подключайте только при полностью отключённом питании.**

### 1. Откройте репозиторий на CM5

Если он уже скопирован на CM5, перейдите в каталог, где лежит
`scripts/setup_camera.sh`. Для новой копии:

```bash
git clone --branch feature/searchdiffusion-camera \
  git@github.com:NickElixir/searchdiffusion-cm5.git
cd searchdiffusion-cm5
```

Репозиторий закрытый: для клонирования CM5 нужен доступ к нему через GitHub SSH.
Если доступа с CM5 нет, клонируйте на рабочей станции и скопируйте каталог на CM5.

### 2. Выберите один вариант установки

**А. На CM5 уже есть рабочий стек камеры.** Если `rpicam-vid` и `rpicam-hello`
доступны в `PATH`, просто выполните:

```bash
./scripts/setup_camera.sh --check
./scripts/setup_camera.sh
```

На проверенном дроне программы находятся **в отдельном каталоге**, не в
стандартном `PATH`. Если `--check` на нём пишет, что `rpicam` не найден,
сначала задайте окружение существующей сборки:

```bash
camera_builds=("$HOME"/projects/ov5647-source-build-*/prefix/bin/rpicam-vid)
printf '%s\n' "${camera_builds[@]}"
```

Если команда показала ровно один существующий файл, выполните в том же терминале:

```bash
build=${camera_builds[0]%/prefix/bin/rpicam-vid}
export CAMERA_STACK_PREFIX="$build/prefix"
export CAMERA_STACK_PRIVATE_LIBS="$build/boost-private/usr/lib/aarch64-linux-gnu:$build/exif-private/usr/lib/aarch64-linux-gnu"
./scripts/setup_camera.sh --check
./scripts/setup_camera.sh
```

Если сборок несколько, укажите путь к нужной вручную. Не запускайте сборку нового
стека только потому, что рабочий стек не добавлен в `PATH`.

**Б. Новый идентичный CM5 без стека камеры.** Сначала установите
[ROS 2 Jazzy (`ros-jazzy-ros-base`)](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html).
Проверьте порт CSI и конфигурацию носителя по его документации; подготовка
не меняет boot-конфигурацию или права пользователя. На проверенном устройстве
нужен доступ к `/dev/media*` и `/dev/video*` через группу `video`.

```bash
./scripts/setup_camera.sh --dry-run --build-stack
./scripts/setup_camera.sh --build-stack
```

Первая команда только показывает план. Вторая запросит подтверждение перед
установкой зависимостей и сборкой стека. Этот путь **ещё не проверен на чистом устройстве**.

### 3. Убедитесь, что установка завершилась

Успешный setup покажет `Короткий захват` с ненулевым числом кадров и путь к
отчёту `.camera_ws/versions.txt` (при стандартном `CAMERA_WS`).
Если `--check` сообщает **только** о недостающих зависимостях, обычный setup
предложит их установить. Если появляется `No cameras available!` или
`OV5647 не обнаружена`, проверьте шлейф при отключённом питании и конфигурацию
CSI, а не переустанавливайте библиотеки.

**На этом установка закончена.** Если нужно сразу убедиться, что кадры идут
через ROS, запустите в одном терминале:

```bash
./scripts/start_camera.sh --namespace drone1
```

Во втором терминале на том же CM5, из каталога репозитория:

```bash
./scripts/check_camera.sh --namespace drone1 --stream --duration 3 \
  --snapshot results/camera-check/frame.png
```

Ожидаемый результат: число полученных кадров, фактическая частота и PNG по
указанному пути. Остановите поток через `Ctrl+C` в первом терминале. Если
используется нестандартный стек, задайте его переменные окружения и в новых
терминалах, из которых запускаете камеру.

### Профиль 30 FPS

Обычный запуск по-прежнему запрашивает 15 FPS. Для 640×480 при 30 FPS
остановите прежний поток и запустите:

```bash
./scripts/start_camera.sh --namespace drone1 \
  --config searchdiffusion_camera/config/camera_30fps.yaml
```

Проверка фактической частоты во втором терминале на CM5:

```bash
./scripts/check_camera.sh --namespace drone1 --duration 10 --min-fps 29.5
```

Проверка завершится с ошибкой, если подписчик получит в среднем меньше 29,5 FPS.
На проверенном CM5 подписчик получил **29,98 FPS за 60 секунд**.
Это локальная проверка; она не гарантирует 30 FPS по Wi-Fi.

**Задержки и предел.** На 30 FPS медиана I420 → BGR составила **4,55 мс**,
вызова `publish(Image)` — **1,34 мс**. Это замеры отдельных этапов, а не
задержка от экспозиции до подписчика. Максимальный интервал между полученными
кадрами за минуту составил **120 мс**. Для 640×480 сенсор объявляет режим до
**62,5 FPS**, но **60 FPS в ROS пока не проверены**. См.
[подробные замеры и варианты дальнейшего улучшения](../docs/camera-30fps/README.md#latency-and-headroom).

## Техническая справка

[Аудит текущего CM5](../docs/camera-audit.md) ·
[Логи проверки и пример кадра](../docs/camera-smoke/README.md) ·
[Профилирование и проверка 30 FPS](../docs/camera-30fps/README.md)

To pass a different YAML file, add `--config searchdiffusion_camera/config/camera.yaml`
to `start_camera.sh`. `CAMERA_WS` overrides the default workspace `.camera_ws`
(use an absolute path). Each CM5 should have its own namespace, config and
calibration. This package does not configure DDS networking, compression,
viewing/GUI, rosbag, or inference.

### Camera stack and dependencies

Do not install Ubuntu's generic libcamera packages on the assumption they
support this PiSP pipeline. Configure the correct carrier port first. On the
validated unit `/boot/firmware/config.txt` contained `camera_auto_detect=0`
and `dtoverlay=ov5647,cam0` in the applicable `[all]` sections. Do not copy
these blindly; confirm the physical port and any included boot config. If DT
needs changing, save a dated copy, edit a separate copy, review `diff -u`,
then apply the reviewed change with explicit approval and reboot manually.
Power the device down and disconnect power before attaching/reseating CSI.

For a user-installed source stack outside the default prefix, set these in
each terminal that runs the scripts (private libs are optional):

```bash
export CAMERA_STACK_PREFIX=/absolute/path/to/prefix
export CAMERA_STACK_PRIVATE_LIBS=/absolute/path/to/private/lib:/another/private/lib
```

The opt-in `--build-stack` option builds pinned
[Raspberry Pi source archives](https://github.com/raspberrypi) with SHA-256
checks in a separate prefix. For this route unset `CAMERA_STACK_PRIVATE_LIBS`
and leave `CAMERA_STACK_PREFIX` unset or point it at a new absolute location.

Default prefix: `$HOME/.local/opt/searchdiffusion-camera-stack`. The builds
are sequential (`-j 1`); only libpisp 1.5.0, libcamera 0.7.1
(`rpi/pisp` pipeline and IPA), and rpicam-apps 1.12.0 (headless; no ML) are
built. Commit IDs and archive hashes are in [`build_camera_stack.sh`](../scripts/build_camera_stack.sh).
The prefix is not relocatable: libcamera can embed IPA and tuning paths.
A usable existing stack is reused, not overwritten, even if OV5647 cannot be
enumerated; debug hardware/DT first. A failed partial source build is not
overwritten: inspect the printed build directory and choose a new prefix.

The dependency list is in [`package.xml`](package.xml) and the explicit
Noble/Jazzy APT mapping is in [`setup_camera.sh`](../scripts/setup_camera.sh).
Use only official signed Ubuntu and ROS apt repositories. The node uses
system Python 3, Pillow (`python3-pil`) and PyYAML (`python3-yaml`) from Ubuntu;
Jazzy supplies `rclpy`, ROS messages, ament and launch. Build tools are system
colcon/setuptools; `fuser` is supplied by `psmisc`. If rosdep was already
initialized, setup runs `rosdep check` for package runtime dependencies.
Source-build-only dependencies are separate in the script (Ubuntu Meson,
Ninja, compiler, headers and related tools). No pip, third-party apt repo,
automatic apt index changes, upgrade, firmware change, or reboot. When packages
are missing, review the printed APT plan before authorizing. The report
`.camera_ws/versions.txt` records installed versions, APT policies and post-check status.

## Interfaces and implementation

| Relative topic | ROS type | QoS |
|---|---|---|
| `camera/image_raw` | `sensor_msgs/msg/Image` | Best effort, volatile, keep last, depth `queue_size` |
| `camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Same as Image |
| `diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Reliable, volatile, keep last 1; optional |

One `rpicam-vid` subprocess captures packed I420 (YUV420/sYCC) headlessly.
`--flush` writes the complete frame to stdout without waiting for a later frame
to fill the subprocess's stdio buffer.
One worker drains stdout, timestamps the complete frame with the node ROS
clock (wall clock with default `use_sim_time: false`) and converts it to
full-range BGR with Pillow before the executor consumes a **one-slot** buffer.
It is a host receipt timestamp, not sensor exposure time or publication time;
pipe/ISP latency is not removed. Image and CameraInfo share the exact header.
At 640×480: `step=1920`, `data` contains 921,600 bytes. Sensor-native mode is
chosen by libcamera. No fabricated intrinsics: uncalibrated `CameraInfo`
uses the ROS `K[0] == 0` convention. To calibrate, set `camera_info_url` to a
local ROS camera calibration YAML path or `file:///…`; invalid geometry or
calibration fails startup rather than silently publishing guessed values.

An overwritten or discarded pending frame counts as a drop; driver-side and
DDS losses are not measurable by that counter. EOF, incomplete frames and
five seconds without a complete frame are capture failures. The old slot is
cleared on error, and the worker terminates/reaps the child before retry.
Diagnostics report connection state, published and dropped frames, capture
errors, last received ROS timestamp, reconnect attempts, requested FPS, measured
publish FPS and calibration state. The reconnect budget is per node lifetime.
After exhausting it the node emits an error and exits nonzero. `start_camera.sh`
translates SIGINT/SIGTERM into Jazzy launch's clean shutdown path. A per-user
lock coordinates package capture and probes; `fuser` is an additional check
for visible opens, not a way to identify all processes from other user accounts.

| Parameters (restart to change) | Defaults / limits |
|---|---|
| `camera_id` | `0`; index from `rpicam-hello --list-cameras` |
| `width`, `height`, `fps` | `640`, `480`, `15.0` requested; packed PiSP I420 requires width multiple of 128, 128–1920; even height 64–1080; FPS 1–60. Hardware tests use only 640×480, at 15 or 30 FPS. |
| `encoding`, `frame_id` | `bgr8` only; `camera_optical_frame`, optionally set per device |
| `image_topic`, `camera_info_topic`, `camera_info_url` | As above; relative topics; empty URL = uncalibrated |
| `queue_size` | `1`, range 1–16; capture slot stays at 1 |
| `publish_diagnostics`, `diagnostics_rate` | `true`, `1.0` Hz |
| `auto_reconnect`, `reconnect_delay_sec`, `max_reconnect_attempts` | `true`, `2.0`, `5` |

Stdout has no frame headers; use the supported packed PiSP configuration,
not arbitrary libraries or geometries. If changing modes, verify actual
stride, format and dimensions with the camera stack, and then run the
subscriber with explicit `--width` and `--height`. Match custom topic names
using `--image-topic` and `--camera-info-topic`. Best-effort transport can
drop frames; the 15 FPS setting is a request, not a delivery guarantee.

## Scripts and troubleshooting

- `setup_camera.sh --check`: read-only inventory and camera enumeration;
  `--dry-run`: plan only; normal mode: approved dependency install if needed,
  isolated colcon build and post-check.
- `start_camera.sh`: verifies access and sensor enumeration, sources Jazzy +
  the workspace overlay, then launches; no installs and no `sudo`.
- `check_camera.sh`: checks the ROS graph first. If the namespaced node is
  running, it uses only the test subscriber and validates Image payload,
  timestamps, CameraInfo pairing and stream continuity with sensor QoS. If
  idle, it checks OV5647 and counts complete frames in a short hardware run.
  `--stream` forbids fallback to direct capture; `--snapshot` saves the first
  received Image. Use `--max-gap` to adjust the allowed idle time for low FPS.
- `No cameras available!`: check power and seat/port with power off, DT and
  `journalctl -k -b -g 'ov5647|rp1-cfe|pisp'`. I²C `-121` can indicate no
  response at the selected port, not a missing Python/ROS library.
- `error while loading shared libraries`: verify the prefix and run
  `ldd "$(command -v rpicam-vid)"` in the stack environment.
- No frames: confirm the namespace and `ROS_DOMAIN_ID` match. Use a
  best-effort subscriber; a reliable reader cannot match the Image writer.
  If `fuser` or the lock detects an existing capture, stop it normally.

## Tests and deployment sign-off

```bash
# On Jazzy; install Ubuntu's python3-pytest and ros-jazzy-launch-testing if needed.
source /opt/ros/jazzy/setup.bash
PYTHONPATH="$PWD/searchdiffusion_camera${PYTHONPATH:+:$PYTHONPATH}" \
  /usr/bin/python3 -m pytest -q searchdiffusion_camera/test/test_capture.py
ROS_DOMAIN_ID=79 PYTHONPATH="$PWD/searchdiffusion_camera${PYTHONPATH:+:$PYTHONPATH}" \
  launch_test searchdiffusion_camera/test/ros_integration.py

# Only on stationary CM5, after setup; no GUI or remote DDS required.
./searchdiffusion_camera/test/hardware_smoke.sh results/camera-smoke
```

The fake-camera integration checks message types/payload, synchronized
headers, namespace isolation, QoS, diagnostics and clean shutdown. The
hardware smoke checks enumeration, short capture, 60 seconds of ROS
delivery, saves a PNG, checks SIGINT, restarts, checks SIGTERM and confirms
the camera can be reopened. To independently verify hardware color, place
a recognizable color target in view and check the saved PNG (unit tests
independently verify red and blue channel order and full-range conversion).
Run the smoke on each new device and retain the output and versions report.
A pass on one CM5 does not validate a fresh install, a second device or
deployment to all five drones. See the [original device results and PNG](../docs/camera-smoke/README.md)
and the [follow-up 30 FPS test](../docs/camera-30fps/README.md).
