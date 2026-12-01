# SearchDiffusion Fast Detector — консолидированный статус

> После D006 завершён [ограниченный тест B1/B2](FAST_DETECTOR_OFFICE_PROFILE_TEST.md): B1 сохранил COCO-21 метрики B0 на трёх размерах; B2 прошёл паритет тензоров 18/18.

> [B2 NCNN FP32 320 экспортирован и проверен на CM5](FAST_DETECTOR_CM5_B2_NCNN.md): 16,03–16,15 FPS файлового пайплайна, на 18,40–20,89% быстрее B0 в двух парных прогонах. Качество B2 и sustained/ROS ещё не измерены.

**2026-12-01 · [D007](FAST_DETECTOR_DECISIONS.md#d007--b2-fast-detector-optimization-continuation).** B2 YOLO26n Objects365 NCNN FP32 — основной кандидат; B0 и YOLO11n — references. Конфигурация для развёртывания не утверждена. **VERIFIED** — подтверждено для указанного артефакта и протокола; **PARTIAL** — проверена только часть условий; **NOT MEASURED** — результата нет. Целевой тест — предметы внутри контейнеров сверху; обнаружение самих контейнеров и маршрут принадлежат планировщику.

## Модели и артефакты

| Вариант | Checkpoint и словарь | Артефакты / разрешения / precision | Статус |
|---|---|---|---|
| A0 YOLO11n COCO-80 | Официальный `yolo11n.pt`, COCO-80; native COCO indices, проекция на COCO-21/25 в метриках | ONNX FP32 320; NCNN FP32 320/416; PyTorch CPU FP32 320/416/640 для качества | **VERIFIED** короткие CM5-пилоты и качество на COCO-подвыборке. Целевой overhead и sustained — **NOT MEASURED**. |
| A1 YOLO11n COCO-25 filtered | Те же веса `yolo11n.pt`; 25 разрешённых ID §7 фильтруются после NMS, ID не перенумеровывались | Использует граф A0; отдельного ONNX/NCNN нет. PyTorch FP32 capture 640 → офлайн-фильтрация | **VERIFIED** эквивалентность проекции A0 на COCO-25 при 640. Свои FPS, inference/full-pipeline latency, CM5/ROS и INT8 — **NOT MEASURED**. |
| B0 YOLO26n Objects365-365 | Официальный `yolo26n-objv1-150.pt`; 365 выходов V1, проверены `model.names`; индексы §8 принадлежат V2 | ONNX FP32 320; NCNN FP32 320/416; PyTorch CPU FP32 320/416/640 для качества | **VERIFIED** короткие CM5-пилоты и качество на COCO-подвыборке. **PARTIAL** ROS и межбэкендовый паритет. Дополнительные офисные классы, целевой overhead, sustained и INT8 — **NOT MEASURED**. |
| B1 YOLO26n Objects365 filtered | Исходный `yolo26n-objv1-150.pt`, согласованный экспериментальный mapping 58/59 | Фильтр после NMS, граф B0 не изменён | **VERIFIED** COCO-21 replay 320/416/640. Target overhead, собственный FPS, latency, INT8 и CM5/ROS — **NOT MEASURED**. |
| B2 YOLO26n Objects365 reduced | Источник — `yolo26n-objv1-150.pt`; 59 физических выходов, 58 семантических категорий | NCNN FP32 320; отдельный PT/ONNX не сохранён | **VERIFIED** редукция, ограниченный tensor parity и короткий CM5 320/2. Качество B2 после NMS, INT8 и sustained/ROS — **NOT MEASURED**. |

Точные пути: A0 `results/m4/yolo11n-checkpoint-provenance-20261116-terra-94b6e2/official/yolo11n.pt` (`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`); B0 `experiments/Y0.1-b0-cpu-audit-20261201T161643Z-imac/yolo26n-objv1-150.pt` (`fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3`). ONNX: `results/fast-detector-cm5-ort320-20261201-01/export-{A0,B0}/checkpoint.onnx`; NCNN 320: `results/y06-{a0,b0}-ncnn320-*/checkpoint_ncnn_model/`; NCNN 416: `results/fast-detector-cm5-ncnn416-20261201-01/export-{A0,B0}/checkpoint_ncnn_model/`. Источники и хеши экспортов — [NCNN](FAST_DETECTOR_CM5_PILOT.md), [ORT](FAST_DETECTOR_ORT_PILOT.md); ссылки на COCO mapping — [A0/A1](FAST_DETECTOR_A0_BASELINE.md) и [общий COCO-21](FAST_DETECTOR_RESOLUTION.md). Native `model.names`, COCO dataset ID и canonical ID — разные поля.

## Качество: VERIFIED на Dataset A, целевой домен NOT MEASURED

240 кадров COCO val2017, host CPU FP32. Ячейки — **mAP50–95 / AR мелких объектов**, %. Сравнение A0/B0 проводится по одним 21 классам; A1 показан на другом, 25-классовом срезе.

| Вариант | 320 | 416 | 640 | Micro recall 640 (conf ≥0,25, IoU ≥0,50) |
|---|---:|---:|---:|---:|
| A0 (21) | 15,80 / 11,48 | 20,59 / 18,47 | 27,96 / 31,58 | 343/1100 |
| B0 (21) | 12,22 / 8,31 | 16,05 / 15,04 | 21,95 / 26,33 | 290/1100 |
| A1 (25) | NOT MEASURED | NOT MEASURED | 27,13 / 31,10 | 390/1300 |
| B1 (21, post-NMS replay) | 12,22 / 8,31 | 16,05 / 15,04 | 21,95 / 26,33 | 290/1100 |
| B2 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |

Примеры **per-class recall** при 640 в той же рабочей точке, `TP/GT`:

| Класс | A0 | A1 | B0 |
|---|---:|---:|---:|
| Book | 15/160 | 15/160 | 7/160 |
| Cell phone | 8/32 | 8/32 | 11/32 |
| Keyboard | 18/41 | 18/41 | 15/41 |
| Mouse | 14/21 | 14/21 | 15/21 |
| Laptop | 31/50 | 31/50 | 28/50 |
| Remote | 12/44 | 12/44 | 2/44 |
| Scissors | 0/12 | 0/12 | 0/12 |

Полные таблицы `per_class` с GT и recall: [A0-640](../../results/fast-detector-a0-a-common21-metrics-20261201-02/metrics.json), [A1-640](../../results/fast-detector-a1-a-coco25-metrics-20261201-01/metrics.json), [B0-640](../../results/fast-detector-b0-a-nms-20261201T162403Z-imac/common21-metrics/metrics.json), [A0/B0-320](../../results/fast-detector-a0-b0-a320-20261201-01/), [A0/B0-416](../../results/fast-detector-a0-b0-a416-20261201-01/). A0 лидирует по агрегату общих классов; это не доказывает покрытие или преимущество на новых верхних ракурсах. Метрики дополнительных Objects365 офисных категорий — **NOT MEASURED**.

## CM5: VERIFIED короткие FP32 замеры, sustained NOT MEASURED

Dataset C, 100 одинаковых кадров, два потока. FPS = `1000 / mean_ms`; полный файловый пайплайн включает чтение/декодирование и pre/postprocessing, без записи JSONL. Latency p50/p95 в мс. Это не ROS FPS.

| Backend / вход | Вариант | Inference FPS | Pipeline FPS | Inference p50/p95 | Pipeline p50/p95 |
|---|---|---:|---:|---:|---:|
| NCNN 320 | A0 | 14,27 | 11,86 | 69,99 / 71,31 | 82,73 / 92,91 |
| NCNN 320 | B0 | 13,56 | 10,78 | 73,52 / 74,78 | 90,50 / 100,80 |
| NCNN 416 | A0 | 7,95 | 6,99 | 125,86 / 126,83 | 141,15 / 150,94 |
| NCNN 416 | B0 | 8,10 | 6,78 | 123,77 / 126,48 | 146,92 / 155,24 |
| ORT 320 | A0 | 18,67 | 15,06 | 53,48 / 54,06 | 64,48 / 73,88 |
| ORT 320 | B0 | 17,65 | 13,71 | 56,67 / 57,08 | 71,33 / 80,01 |

B0 в этих блоках дал около **91% / 97%** pipeline FPS A0 на NCNN 320/416 и **91%** на ORT 320. Это короткие наблюдения; относительная цель не заменяет абсолютные 25–30 FPS и проверку качества. Также сохранены [отдельные короткие сравнения 1/2/4 потоков и ORT-повторы](FAST_DETECTOR_ORT_PILOT.md). NCNN 640, ORT 416/640 и длительные сопоставимые прогоны — **NOT MEASURED**.

**ROS PARTIAL:** B0 ORT FP32 320 на двух потоках обработал 10,35 / 10,60 FPS при профилях OV5647 15 / 30; p95 pipeline 96,64 / 98,22 мс, p95 возраста кадра 181,54 / 174,71 мс. Отдельная проверка контракта (30 FPS, два потока): 211 завершений за 20 секунд (10,55 FPS); заголовки `frame_id` и timestamp совпали у 245/245 обработанных кадров за весь прогон, включая кадры вне окна замера. Возраст от приёма на хосте камеры. Canonical mapping, длительная совместная нагрузка и ROS других моделей — не подтверждены. [Данные ROS](FAST_DETECTOR_ROS_PILOT.md).

**INT8 PARTIAL только для исторического A0.** В отдельном парном CM5-блоке selective INT8: средний inference 305,624 → 289,390 мс, средний pipeline 442,887 → 420,927 мс. На другом историческом GT32 mAP50–95 36,71 → 31,42% (−5,29 п.п.); кандидат не принят. Эти результаты не сравнивать с текущей FP32 матрицей или переносить на A1/B0/B1/B2. Ссылки на исторические ONNX INT8 и отдельные FP32 сравнения — [M4 evidence](M4_FINAL_REPORT.md). Текущий YOLO26n INT8 — **NOT MEASURED**.

Отдельный статический all-88 INT8 на 45 входах хоста: 184 выходных детекции FP32, 136 INT8, 122 совпадения между ними. Ground truth и таймингов в этом тесте не было; это проверка расхождения выходов, не recall или CM5 benchmark.

**Открытые этапы:** согласование [P0 mapping](FAST_DETECTOR_OBJECTS365_MAPPING_PROPOSAL.md); независимые GT офисных предметов сверху, включая мелкие/перекрытые и дополнительные классы; NCNN 640 и контролируемые повторы; B1/B2, паритет и экспорт; оптимизация разрешения и INT8; sustained joint ROS. YOLOE Variable-N остаётся вторым уровнем. Исторические результаты контейнеров не участвуют в выборе.
