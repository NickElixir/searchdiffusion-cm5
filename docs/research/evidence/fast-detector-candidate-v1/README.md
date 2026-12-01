# Fast Detector Candidate v1 — опубликованные результаты

[Отчёт F9](../../FAST_DETECTOR_FINAL_READINESS.md) · [Результаты B2 continuation](../../FAST_DETECTOR_B2_CONTINUATION.md) · [Решение D008](../../FAST_DETECTOR_DECISIONS.md#d008--fast-detector-final-readiness-and-resource-handoff)

**Принятая конфигурация:** B2 YOLO26n Objects365 NCNN FP32, 320×320, 2 CPU threads, OV5647 с профилем `camera.yaml` 15 FPS. В 20-секундном live-окне — 11,45 обработанных FPS. Длительная работа при 15 FPS, acceptance на реальных предметах внутри контейнеров и совместная нагрузка B2/YOLOE пока не подтверждены.

| Файл | Содержание |
|---|---|
| [`recommended-config.json`](recommended-config.json) | Замороженная конфигурация с SHA-256 исходных `param`, `bin`, mapping и профиля камеры. Пути `results/…` обозначают локальный архив исследования. |
| [`class_mapping.json`](class_mapping.json), [`b2-vocabulary.csv`](b2-vocabulary.csv), [`b2-omitted-categories.json`](b2-omitted-categories.json) | 59 физических выходов, 58 семантических категорий и исключения. JSON mapping побитово совпадает с исходным. |
| [`ros-comparison.csv`](ros-comparison.csv), [`ros-summary.json`](ros-summary.json), [`historical-ros-reconciliation-verified.json`](historical-ros-reconciliation-verified.json) | Метрики F9: in-memory BGR, ROS replay, OV5647 live и сверка счётчиков прежнего 300-секундного окна. Из публичного JSON удалены номера локальных процессов. |
| [`resolution-comparison.csv`](resolution-comparison.csv), [`quality-per-class.csv`](quality-per-class.csv) | Разрешения 320/416/640, COCO/HOTS и метрики классов; Open Images — только recall по положительной разметке. |
| [`cm5-thread-comparison.csv`](cm5-thread-comparison.csv), [`cm5-int8-comparison.csv`](cm5-int8-comparison.csv) | Сопоставимые B2/YOLO11n timings и историческое сравнение отклонённых INT8-вариантов. |
| [`independent-review.md`](independent-review.md) | Независимое ревью и вердикт по выбору профиля и передаче CM5. |
| [`SHA256SUMS`](SHA256SUMS) | Контрольные суммы опубликованного пакета. |

Профиль камеры относится к [`feature/searchdiffusion-camera` на `3198995`](https://github.com/NickElixir/searchdiffusion-cm5/blob/3198995/searchdiffusion_camera/config/camera.yaml). Веса, исходные изображения и полные пообъектные и покадровые архивы не включены. Сценарии воспроизведения требуют локальных артефактов и штатного watchdog.
