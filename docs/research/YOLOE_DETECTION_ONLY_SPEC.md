# SearchDiffusion — YOLOE Detection-Only Variable-N Optimization

Date: 2026-12-01
Scope: Track B — open-vocabulary detector.
Source: восстановленная согласованная спецификация из обсуждения SearchDiffusion от 1 декабря 2026 года; статус host validation добавлен из последующего отчёта пользователя.

## 1. Цель

Преобразовать YOLOE-26n-seg Variable-N в detection-only модель для Raspberry Pi CM5 (Ubuntu Server 24.04 ARM64, CPU-only), сохранив open-vocabulary functionality, динамическое N и качество bounding boxes. Исследовательский ориентир — снижение inference latency на 20–30% без существенной деградации качества. Это не hard gate.

Track A (YOLO26n Objects365 Fast Detector) развивается параллельно. YOLOE — второй уровень каскада, вызываемый по необходимости. Детекция контейнеров выполняется внешним планировщиком; OpenCLIP не исследовать и не изменять. Segmentation masks для текущей задачи не нужны. Выход: bounding boxes, class IDs, confidence, центр объекта в исходном кадре. Cascade decision logic вне текущего scope.

## 2. Артефакты и модели

- E0: исходная YOLOE-26n-seg Variable-N ONNX, неизменяемый baseline и fallback.
- E1: YOLOE-26n Detection-only Variable-N ONNX.
- E2: оптимизированная E1, включая INT8 при наличии обоснования.

Изучить существующие M3/M4 reports, custom exporter, validation scripts, MobileCLIP2-B ONNX, Text Head, tokenizer, embedding cache, runtime switching и benchmark tooling. Исторический artifact: results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx. Проверить фактические версии и shapes. Не перезаписывать reference artifacts. Не переходить на другое семейство моделей без доказанной необходимости.

E0 inputs: images float32 [1,3,640,640], text_embeddings float32 [1,N,512].
E0 outputs: predictions [1,36+N,8400], prototypes [1,32,160,160].

## 3. E1.1 — Architecture audit

Official references:
- https://docs.ultralytics.com/models/yoloe/
- https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yoloe-26.yaml
- https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yoloe-26-seg.yaml

Candidate conversion:
```python
from ultralytics import YOLOE
model = YOLOE("yoloe-26n.yaml").load("yoloe-26n-seg.pt")
```

Проверить совместимость версии Ultralytics, перенос detection weights, backbone/neck, classification/regression branches, one-to-one/one-to-many, mask coefficients/prototypes, text projection и visual prompting dependencies. Не удалять компоненты, необходимые для text-prompted detection. Не обучать модель на этом этапе.

## 4. E1.2 — Detection-only conversion

Создать detection-only архитектуру из pretrained segmentation checkpoint. Проверить точный перенос необходимых весов, отсутствие случайно инициализированных detection parameters. Сохранить backbone, neck, bbox regression, open-vocabulary classification, необходимые text embeddings и projection layers. Физически исключить mask coefficient/prototype computation и segmentation postprocessing. Игнорирование outputs в Python недостаточно. Допустимо корректное ONNX graph pruning как альтернатива PyTorch conversion, если все ненужные вычисления исключены.

## 5. E1.3 — Variable-N ONNX export

Адаптировать существующий кастомный exporter; стандартный export с зафиксированными prompts не удовлетворяет требованиям. Сохранить inputs images и text_embeddings [1,N,512]. Ожидаемый raw output при 640 px: predictions float32 [1,4+N,8400]. Проверить реальный контракт: число кандидатов зависит от разрешения и inference head. Не подгонять shapes искусственно.

Поддержать изменение количества, состава и порядка категорий без переэкспорта, пересоздания detector InferenceSession, переобучения или загрузки нового checkpoint. Проверить N=1,2,7,16. Переиспользовать text encoder, Text Head и embedding cache при подтверждённой совместимости.

## 6. E1.4 — Numerical parity

Сравнить E0/E1 с одинаковыми images, preprocessing, embeddings, vocabulary order, resolution, inference branch, confidence thresholds и postprocessing. Проверить raw boxes и class scores до NMS/top-k, class mapping, IoU, final detections. Задать обоснованные numerical tolerances до проверки. Объяснять различия; не требовать bitwise parity для разных корректных реализаций. Export success не равен equivalence.

## 7. E1.5 — Functional open-vocabulary validation

Проверить офисные предметы и инструменты, классы вне COCO-25 и выбранного Objects365 vocabulary, изменение состава при постоянном N, изменение N, перестановку категорий и визуально наблюдаемые атрибуты. Примеры: screwdriver, stapler, USB flash drive, headphones, red mouse, blue notebook, charging cable.

Использовать новые размеченные evaluation images Track A при доступности. Без ground truth — qualitative comparison и numerical parity, не выдумывать mAP. Успешный functional test не доказывает instance-level recognition.

## 8. E1.6 — Host performance pilot

Сравнить E0/E1 при одинаковых backend/runtime settings. Измерить inference, preprocessing, postprocessing, full pipeline latency, model size, output size, peak RSS, graph operators, params/MACs/FLOPs при возможности. Подтвердить физическое отсутствие segmentation operations. При отсутствии ускорения провести ограниченный profiling. Не создавать сложную benchmark infrastructure.

## 9. E1.7 — Controlled CM5 comparison

После host validation выполнить matched E0/E1 benchmark на физическом CM5 с эксклюзивным доступом к устройству. Сначала ONNX Runtime CPUExecutionProvider, FP32, 640 px, 4 threads, N=7, одинаковые изображения и параметры. Дополнительно N=1,2. На перспективных конфигурациях проверить 320/416/640 px и 1/2/4 threads; только короткие pilot experiments вместо полного перебора. NCNN не обязателен, если не сохраняет Variable-N.

Измерять inference/full-pipeline FPS и latency, p50/p95, CPU, peak RSS, temperature, throttling, output size, model size. Отдельно cold vocabulary preparation, warm cache и steady-state image inference. Text encoder не загружать на каждый кадр. Warmup исключить из измерений. Для уменьшения влияния дрейфа runtime выполнить чередующиеся блоки E0/E1 и повтор на сопоставимых температурных условиях; сохранить raw per-frame timings и порядок блоков. Не использовать исторические FPS как единственный denominator.

Соблюдать действующую hardware safety policy: preflight <75°C, STOP при >=85°C или current throttling flags, history-only warnings сохранять, при отсутствии/некорректной обязательной телеметрии STOP/BLOCKED. После transport failure проверить завершение предыдущего процесса до повторного запуска. Не изменять аппаратные параметры.

## 10. E2 — Additional optimization

После успешной E1 validation исследовать resolution, runtime/thread settings, static/selective INT8, graph optimization и сокращение memory allocations по необходимости. Переиспользовать M4 profiling и quantization evidence. Проверять Variable-N после квантизации. Calibration отдельно от независимой evaluation. Fine-tuning, distillation и structural pruning только после отдельного подтверждения пользователя.

## 11. Parallel execution constraints

Отдельный worktree и venv. Не изменять Track A files/artifacts. Не запускать одновременно standalone benchmarks обеих моделей на одном CM5. Согласовать эксклюзивное окно с Track A, проверить отсутствие посторонних inference workloads. Не менять camera package, ОС, governor, firmware, питание и thermal protection. Не устанавливать PyTorch/Ultralytics на CM5. Не делать commit/push без отдельного разрешения (публикация настоящего документа отдельно разрешена пользователем). Не удалять пользовательские изменения и не выполнять destructive Git operations.

## 12. Deliverables and acceptance

Сохранить architecture audit, conversion/export scripts, ONNX artifacts, SHA-256, parity and switching tests, functional evaluation, host and CM5 reports, FP32/INT8 comparison при наличии, raw predictions/metrics/configurations, independent review и рекомендацию. Итоговый отчёт: docs/research/YOLOE_DETECTION_ONLY_REPORT.md.

E1 принимается на замену E0 только если:
1. Segmentation computations физически исключены.
2. Open vocabulary и Variable-N сохранены.
3. Embedding pipeline совместим или корректно адаптирован.
4. Boxes и scores проверены.
5. Нет существенной деградации detection quality.
6. Воспроизводимое преимущество по latency или ресурсам подтверждено.
7. Independent review подтверждает результаты.

До этого E0 остаётся fallback. Architect управляет исследованием, Engineer реализует, Reviewer независимо проверяет. Не усложнять инфраструктуру; сообщения пользователю на русском.

## 13. Handoff — reported status, 2026-12-01

По отчёту пользователя (не независимый аудит локальных артефактов):
- E1 host validation выполнена; 822 state entries перенесены точно, mask branches удалены.
- Output [1,4+N,8400] при 640 px.
- 45 изображений, FP32, N=7: raw boxes/scores и post-NMS detections совпали с E0.
- Реальные vocabularies 7→1→2→16→7→2 переключались в одной ORT session.
- MobileCLIP2-B, Text Head и cache совместимы.
- 14 tests passed.
- Host pilot: 325.2→264.3 ms (−18.7% latency); повтор −45.7%, но baseline нестабилен. Не считать второй результат репрезентативным.
- Local worktree: /home/nikolai/projects/searchdiffusion-yoloe-detection.
- CM5 performance не подтверждена; E0 не заменена.

Следующее действие: не повторять выполненную host validation без причины; проверить сохранённые evidence/hashes и независимое review, затем E1.7 после согласования эксклюзивного окна на CM5. Не запускать аппаратный benchmark одновременно с Objects365. После matched comparison принять решение о замене E0 и необходимости E2.
