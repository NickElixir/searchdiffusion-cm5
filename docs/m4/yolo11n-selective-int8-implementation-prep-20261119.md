# Подготовка реализации selective INT8 для YOLO11n — 2026-11-19

## Итог и границы

Завершена только ограниченная подготовка реализации: guarded-runner поддерживает
единственный зафиксированный selective-план 63/25, добавлены mock-регрессии,
проверены JSON, хеши и будущая команда запуска. **Генерация модели, калибровка,
инференс, бенчмарк, эксперимент M4 и доступ к CM5 не выполнялись.** Это не
закрывает M4 и не является независимой проверкой.

Единственная authoritative numerical config:
`results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-quantization-config.json`,
SHA-256 `df476358818ad49105f30b769d2c152042cea3a147001765b66c62f3dd682f06`.
`proposed-selective-quantization-config.json` — только sidecar со списками
узлов. Исторические all-88 config/candidate и FP32 baseline сохранены.

## Изменения реализации

`scripts/yolo11n/quantize_static_packet.py` принимает только зафиксированные
legacy all-88 config либо selective config 63/25. Для selective-варианта
проверяются numerical/IO contract и точное непересекающееся разбиение 88
исходных Conv; в ORT передаются оба аргумента `nodes_to_quantize` и
`nodes_to_exclude`. Исключённые узлы ограничены `/model.23/`.

Graph audit различает входную activation Q/DQ и weight Q/DQ. Для всех 63
выбранных Conv проверяются INT8 веса, per-channel axis 0, положительные scale
(в том числе корректный scale `[1]` для одного выходного канала), нулевые
INT8 weight zero-points и валидная QUInt8 activation boundary. Для каждого
исключённого Conv требуется отсутствие weight Q/DQ и совпадение с исходным
FP32 initializer по имени, типу, форме и байтам. Недостающий/неверный QDQ,
axis или partition приводит к отказу. Квантовое покрытие CPU kernels не
утверждается.

Mock-регрессии проверяют exact selective args, frozen config/hash/partition,
совместимость legacy all-88, ошибки partition/config, missing QDQ, неверный
axis, изменённые исключённые веса, разницу activation-vs-weight boundary и
валидный scale для одного канала. Это не проверка фактического поведения ORT
на модели.

## Зафиксированная команда возможного будущего запуска

Ниже приведена команда для настоящего launcher, а не прямой вызов quantizer.
Она **не запускалась**. Вызов launcher требует существующий локальный venv
` .venv-yolo11-export-20261116-terra-b761`, так как launcher выбирает этот
интерпретатор для изолированного worker; проектный venv используется для
проверок readiness. Запуск включает `bwrap --unshare-net`, неизменённый
launcher resource guard: 600 секунд, preflight минимум 4 GiB доступной памяти,
лимит RSS 2 GiB, лимит выходных данных 512 MiB, свободный резерв диска 2 GiB,
опрос раз в 0,1 с, `OMP/MKL/OPENBLAS_NUM_THREADS=2`. Команда ограничена
generation плюс load-only audit; paired capture, evaluation inference и
timing отсутствуют.

Сначала непосредственно перед отдельным разрешённым запуском нужно проверить
отсутствие корня `results/m4/yolo11n-selective-int8-generation-20261119-luna-01`.
Если он существует или является symlink — остановиться и выбрать новый
run-specific путь; ничего не очищать и не перезаписывать. При подтверждённом
отсутствии точная команда:

```bash
.venv-m42-20261115-a91c/bin/python scripts/yolo11n/host_fp32_screen_launcher.py \
  --root results/m4/yolo11n-selective-int8-generation-20261119-luna-01 \
  --quantize-static \
  --model results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/stage/yolo11n.onnx \
  --calibration-manifest results/m4/yolo11n-local45-int8-prep-20261118-luna-03/calibration-selection.json \
  --evaluation-manifest results/m4/yolo11n-local45-prep-20261116-luna-02/evaluation45-manifest.json \
  --screen-helper scripts/yolo11n/host_fp32_export_screen.py \
  --config results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-quantization-config.json \
  --class-metadata results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json
```

Runner привязывает config path к единственному selective config и требует
указанный hash; обычный legacy-путь остаётся привязан к старому all-88 hash.
Selective generation отправляет ровно 63 frozen имени в `nodes_to_quantize` и
25 в `nodes_to_exclude`; автоматического выбора all-88 для этой команды нет.
Launcher сохраняет `packet.json`, stdout/stderr worker, exit/resource summary;
worker пишет generation audit или failure. До выполнения всё равно требуется
проверить фактическую версию ORT и наличие `nodes_to_quantize`/
`nodes_to_exclude` в её API. Текущий candidate output отсутствует и не создан.

## Holdout и предварительно фиксированные критерии

Неизменённый proposed holdout содержит 64 изображения: 32 COCO + 32
OpenImages, seed 1. Результат сравнения должен вычисляться pooled по всем 64:
matched/FP32 detections >=0.95; unmatched INT8 additions/FP32 detections
<=0.05; median IoU по всем matched detections >=0.90; p95 абсолютной разницы
scores по всем matched detections <=0.05 с NumPy `percentile(method="linear")`.
Нулевой FP32 denominator либо отсутствие matches даёт UNDEFINED, никогда не
PASS. Не усреднять per-image rates/medians/percentiles; после неуспеха не
retune. Два изображения принадлежат известному общему leakage block
`domestic_fishbowl_desk`, у 62 scene labels unresolved: это pooled image-set,
а не 64 независимые сцены. Критерии — только exploratory FP32-preservation,
не GT accuracy и не deployment acceptance.

## Проверки и доказательства

Последний целевой mock-test:

```text
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m pytest -q -p no:cacheprovider tests/yolo11n/test_quantize_static_packet.py
```

Результат: **13 passed in 0.69s**, exit 0. Команда, stdout/stderr, exit и UTC
записи хранятся в
`results/m4/yolo11n-selective-implprep-20261119-luna-01/mock-pytest-final.*`.
Предыдущая промежуточная попытка имела один упавший тестовый assert, затем
фикстура была исправлена и финальный запуск прошёл. После этого исходники
runner/test не менялись; изменялись только документы.

Финальная readiness-папка:
`results/m4/yolo11n-selective-implprep-20261119-luna-01/final-readiness-20261119-01/final-audit-06/`.
Там хранятся точные команды и stdout/stderr/exit для git revision/status/diff,
hash ledger, строгой JSON-проверки с запретом дублирующихся ключей, а также
freeze hashes runner/test. Проверка завершилась PASS:
authoritative config SHA подтверждён; partition 63+25 точный и disjoint;
FP32 SHA `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`;
calibration SHA `d9edd37531973f82e2e9f9d12971373d2bd88ddd919a6a4d250731ce4af5fbdc`;
full 80-class IO contract, 64-row holdout и сохранность all-88 config
подтверждены. Python 3.12.15, pytest 8.4.2. Revision:
`57352659fc13e8337ee3f0af9e0c1c9dbfc64430`.
Source freeze SHA-256: runner
`bd8d21f3ad5c9e3e6021833beda096b05419847818d68f1c246563c79b7aad2b`,
tests `572f45704fa7f51da542b1fb30bf96cc8a57084b8faef570504adaf65ed4874b`.
Полный SHA ledger для runner, launcher, helper, configs, manifests, baseline,
tests и документов: `final-audit-06/sha256sum.stdout`.

Worker venv, который фактически использует launcher, прошёл import-only
`quantize_static` API capability check без модели/session: Python 3.12.15,
NumPy 2.2.4, ONNX 1.23.2, ONNX Runtime 1.31.0, Pillow 13.0.0; присутствуют
оба параметра `nodes_to_quantize` и `nodes_to_exclude`. Команда, версии API,
stdout/stderr/exit: `runtime-capability-01/worker-venv-check.*`. Аналогичная
проверка проектного venv завершилась `ModuleNotFoundError: No module named
'PIL'`. Зависимости не устанавливали; это не препятствовало строгой JSON-
проверке или mock-suite. Не заменять worker venv проектным при запуске:
launcher выбирает worker interpreter самостоятельно.

## Ограничения / блокеры

- Нет нового ONNX candidate, generation audit, ONNX numerical parity,
  quantized accuracy, holdout predictions, latency, provider/thread runtime
  evidence или CM5 evidence.
- Независимая проверка не объявляется завершённой; mock suite не заменяет
  настоящую проверку ORT quantizer/runtime.
- Будущий запуск должен заново проверить отсутствующий output root, сохранённые
  источники/config и фактическую ORT API capability; сохранить свои versions,
  hashes, calibration/evaluation identities, seed, параметры и сырые run logs.
- Генерация и inference не выполнялись. Для будущего исследовательского
  запуска этот preparation packet передаётся на independent review; не
  трактовать его как закрытие M4.
