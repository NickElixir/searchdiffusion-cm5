# SearchDiffusion — B2 Fast Detector Optimization Continuation

- **Date:** 2026-12-01
- **Status:** F9 standalone research closed; provisional readiness and remaining validation are in §35
- **Target:** Raspberry Pi Compute Module 5, CPU-only
- **Scope:** Fixed-vocabulary object detection

---

## 1. Цель проекта

SearchDiffusion разрабатывает распределённую систему поиска объектов с использованием нескольких автономных дронов в помещении.

Текущая исследовательская гипотеза заключается в том, что каскадная архитектура, объединяющая быстрый fixed-vocabulary detector и более тяжёлый open-vocabulary detector, позволит обеспечить высокую частоту восприятия при сохранении возможности поиска ранее неизвестных объектов.

Основные компоненты:

- Fast Detector — обнаружение предметов внутри контейнера, когда дрон находится над ним.
- YOLOE Variable-N — дополнительное распознавание объектов по текстовому запросу.
- ROS 2 Camera Package — независимый источник изображений.
- Cascade Decision Logic — будущий механизм принятия решений о вызове YOLOE.
- Mission Configuration — будущий интерфейс задания целевого объекта.

Настоящее исследование ограничено выбором и оптимизацией Fast Detector.

### Основная цель

Получить максимально производительный CPU-only detector для Raspberry Pi CM5 для обнаружения офисных предметов внутри контейнеров при съёмке сверху. Детекция контейнеров и маршрут принадлежат внешнему планировщику с глобальной камерой и OpenCLIP.

Для текущего сценария предварительно достаточно около 10 обработанных кадров/с полного ROS-пайплайна. 25–30 FPS — исследовательский ориентир. Приоритеты: стабильность, задержка, достаточное качество и запас CPU (§35).

Не жертвовать существенно recall целевых и мелких предметов ради FPS. Основной кандидат — **B2 YOLO26n Objects365 NCNN FP32, 320×320, два потока**, профиль 58 семантических категорий / 59 физических выходов. Это отправная точка оптимизации, а не утверждённая конфигурация для развёртывания. B0 — контроль эффекта редукции; YOLO11n — опорная модель, без параллельной глубокой оптимизации без доказанной необходимости.

## 2. Физическая постановка эксперимента

Дроны выполняют поиск предметов внутри пластиковых контейнеров.

Согласованные условия:

- Indoor environment.
- Контролируемое освещение.
- Камера направлена вниз.
- Приблизительная высота полёта — 1.5 м.
- Коробки расположены на столах.
- Конкретные размеры, цвета и конструкции коробок заранее не фиксируются.
- Содержимое коробок заранее неизвестно.
- В коробке может находиться множество предметов.
- Предметы могут частично перекрываться.
- Допускаются пустые коробки.
- Дрон предположительно может зависать над коробкой для дополнительного распознавания.
- Поиск преимущественно осуществляется внутри коробок.
- Если несколько предметов соответствуют описанию, любой из них может считаться подходящей целью.
- Предварительное условие завершения миссии — первый подтверждённый целевой предмет.

Расстояние от камеры до поверхности содержимого коробки пока не измерено точно.

Не считать высоту полёта относительно пола эквивалентной расстоянию до коробки.

Не предполагать идеальные условия наблюдения или отсутствие окклюзий.

## 3. Целевая архитектура

Предполагаемый dataflow:

Camera → Fast Detector → Cascade Decision Logic → YOLOE при необходимости → Target Decision.

Fast Detector должен:

- обнаруживать известные классы предметов внутри контейнеров;
- устойчиво обрабатывать кадры во время поиска над контейнером с малой задержкой;
- оставлять вычислительный запас для других процессов на борту;
- возвращать bounding boxes, class IDs и confidence scores.

YOLOE должна:

- распознавать объекты вне fixed vocabulary;
- обрабатывать текстовые запросы;
- потенциально уточнять визуальные атрибуты;
- запускаться по необходимости.

Не запускать Variable-N YOLOE постоянно вместо Fast Detector.

OpenCV contour/geometric detection исключён из основной архитектуры.

Отдельный box detector, поиск датасетов контейнеров, Household Tote Evaluation и fine-tuning для контейнеров вне текущего scope. Сохранить I-BADAS и прочие результаты по контейнерам без изменений как исторические данные. OpenCLIP не исследовать, не модифицировать и не интегрировать; существующую YOLOE Variable-N сохранить без изменений. Интерфейс с планировщиком не определять до получения деталей его архитектуры.

Реализация cascade trigger logic не входит в scope текущего исследования.

## 4. Аппаратная платформа

Target platform:

- Raspberry Pi Compute Module 5.
- ARM64/aarch64.
- Quad-core Cortex-A76.
- CPU-only inference.
- Ubuntu Server 24.04 LTS.
- ROS 2 Jazzy.
- CSI camera OV5647.
- Wi-Fi и SSH.
- ROS 2 запускается непосредственно на Ubuntu, без Docker.

Перед выполнением аппаратных экспериментов проверить фактическое состояние устройства, версии runtime, свободную память, дисковое пространство и доступность SSH.

Использовать существующий SSH alias и проектную конфигурацию, не предполагая фиксированный IP.

Не менять:

- CPU governor;
- clocks;
- firmware;
- thermal protection;
- fan settings;
- OS;
- kernel;
- power configuration.

Не устанавливать PyTorch или Ultralytics на CM5.

Экспорт, модификация моделей и потенциальное обучение выполняются на рабочей станции или подходящем сервере.

## 5. Существующий ROS Camera Package

Использовать реализованный пакет:

Repository:

https://github.com/NickElixir/searchdiffusion-cm5

Branch:

feature/searchdiffusion-camera

Documentation commit:

3198995

Camera documentation:

https://github.com/NickElixir/searchdiffusion-cm5/blob/feature/searchdiffusion-camera/docs/camera-30fps/README.md

Подтверждённые пользователем параметры:

- OV5647 CSI.
- Resolution: 640×480.
- Encoding: bgr8.
- ROS message: sensor_msgs/msg/Image.
- Relative topic: camera/image_raw.
- QoS: Best Effort, Volatile, Keep Last.
- Queue depth: 1 по умолчанию.
- Default camera profile: 15 FPS.
- Optional profile: camera_30fps.yaml.
- Local subscriber throughput: 29.98 FPS over 60 seconds.
- I420 → BGR median: 4.55 ms.
- publish(Image) median: 1.34 ms.
- Maximum observed inter-frame gap: 120 ms.

Важно:

- Эти значения не являются exposure-to-subscriber latency.
- 60 FPS локально не проверены.
- 30 FPS через Wi-Fi не проверены.
- Совместная нагрузка камеры и ML inference ещё не подтверждена.
- Timestamp формируется на хосте при получении кадра, а не в момент аппаратной экспозиции.

Не изменять camera package в рамках текущего исследования.

Не реализовывать повторное подключение физической камеры в inference node.

## 6. Модели исследования

### A0 — YOLO11n COCO-80

Существующая pretrained detection-only модель.

Назначение:

- reference baseline;
- проверка производительности;
- сравнение качества на общих классах.

Переиспользовать ранее созданные артефакты только после проверки provenance и совместимости.

### A1 — YOLO11n COCO-25 filtered

Исходная COCO-80 модель с фильтрацией результатов по утверждённому списку классов.

Не считать фильтрацию физическим сокращением модели.

### B0 — YOLO26n Objects365-365

Checkpoint:

yolo26n-objv1-150.pt

Official source:

https://docs.ultralytics.com/datasets/detect/objects365/

Нередуцированный FP32 контроль для B2 и опора для проверки сохранённых каналов и качества.

Проверить фактическую доступность checkpoint, архитектуру, training dataset version, model.names, license, output contracts и export support.

Особое внимание уделить расширенному покрытию офисных категорий.

### B1 — YOLO26n Objects365 filtered

Оригинальная Objects365 модель с ограничением выходных классов до утверждённого словаря.

### B2 — YOLO26n Objects365 reduced head

Основной кандидат. Последние классификационные проекции сокращены до 59 физических выходов; используемый NCNN-граф — FP32 one-to-many с внешним NMS. За исходный артефакт продолжения принять проверенный [B2 NCNN 320](FAST_DETECTOR_CM5_B2_NCNN.md); любые производные сохранять отдельно.

Сохранить pretrained weights выбранных классов без обязательного повторного обучения.

Не изменять backbone, neck и regression branches на первом этапе.

### Исключённые модели

- YOLOv8n Open Images V7.
- YOLO11s.
- Постоянный YOLOE Variable-N как Fast Detector.

Не добавлять новые архитектуры без существенной причины.

Существующую YOLOE-26n-seg Variable-N сохранять без изменений для второго уровня будущего каскада.

## 7. Утверждённый COCO-25 vocabulary

Следующие значения являются Ultralytics COCO indices, а не исходными COCO category IDs.

```yaml
coco_classes:
  24: backpack
  25: umbrella
  26: handbag
  29: frisbee
  32: sports ball
  36: skateboard
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  49: orange
  58: potted plant
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  73: book
  74: clock
  76: scissors
```

Не удалять классы самостоятельно.

## 8. Утверждённый Objects365-65 vocabulary

Dataset: Objects365.

Checkpoint: yolo26n-objv1-150.pt.

```yaml
objects365_classes:
  7: Glasses
  8: Bottle
  10: Cup
  13: Handbag/Satchel
  15: Plate
  18: Book
  20: Storage box
  25: Potted Plant
  26: Bowl/Basin
  30: Vase
  35: Wine Glass
  37: Monitor/TV
  38: Backpack
  39: Umbrella
  41: Speaker
  42: Watch
  48: Barrel/bucket
  52: Basket
  54: Pen/Pencil
  61: Cell Phone
  63: Camera
  70: Stuffed Toy
  73: Laptop
  82: Apple
  84: Knife
  88: Fork
  93: Spoon
  94: Clock
  104: Orange/Tangerine
  106: Keyboard
  112: Banana
  115: Mouse
  118: Soccer
  125: Head Phone
  132: Remote
  145: Skateboard
  150: Donut
  156: Other Balls
  169: Scissors
  170: Marker
  174: Cookies
  177: Basketball
  190: Converter
  202: Extension Cord
  205: Folder
  207: earphone
  219: Frisbee
  238: Wallet/Purse
  239: Volleyball
  242: Tape
  243: Tablet
  251: Key
  265: Sandwich
  275: Router/modem
  281: Notepaper
  283: Pliers
  286: Hammer
  290: Flask
  292: Screwdriver
  297: Board Eraser
  299: Tape Measure/Ruler
  306: Stapler
  316: Calculator
  343: Pencil Case
  357: Eraser
```

Этот список утверждён пользователем.

Перед использованием обязательно сверить соответствие индексов и названий с фактическим model.names загруженного checkpoint.

Если обнаружено расхождение, не изменять семантический состав словаря молча. Зафиксировать причину и корректный mapping.

Не исключать распространённые офисные предметы искусственно ради демонстрации open-vocabulary возможностей.

## 9. Canonical Class Mapping

Подготовить независимый от конкретной модели формат классов SearchDiffusion.

Сохранять:

- canonical class name;
- source dataset;
- source category ID;
- source model class index;
- reduced model class index;
- original class name;
- mapping relationship.

После утверждения mapping использовать непрерывные `0…K−1`, где `K` — число сохраняемых физических выходов. До утверждения 65 строк §8 остаются реестром семантических категорий, а не указанием на размер головы.

Не смешивать исходные dataset category IDs с model output indices.

Учитывать неоднозначные соответствия:

- COCO sports ball → несколько классов Objects365.
- COCO bowl → Objects365 Bowl/Basin.
- COCO orange → Objects365 Orange/Tangerine.
- COCO handbag → Objects365 Handbag/Satchel.

Не считать Storage box, Basket и Barrel/bucket автоматически эквивалентными одному физическому классу plastic_box.

По [D006](FAST_DETECTOR_DECISIONS.md#d006--approved-experimental-office-profile) пользователь согласовал экспериментальный профиль без `Storage box`, `Basket`, `Barrel/bucket`, с сохранением §8 как исходного реестра. [Mapping 58/59](FAST_DETECTOR_OBJECTS365_MAPPING_PROPOSAL.md) применим для ограниченных испытаний B1/B2; это не финальная схема идентификаторов для интеграции.

Подготовить:

- fixed_vocabulary_coco25.yaml;
- fixed_vocabulary_objects365_65.yaml;
- class_mapping.json.

## 10. Исторический контекст исследования

В проекте ранее исследовались:

- YOLO11n NCNN;
- YOLO11n FP32 ONNX;
- YOLO11n selective INT8 ONNX;
- YOLOE-26n-seg Variable-N ONNX;
- MobileCLIP2-B ONNX;
- YOLOE Text Head ONNX;
- embedding cache;
- runtime vocabulary updates;
- ONNX operator profiling;
- CPU-only quantization;
- hardware telemetry;
- ROS camera integration.

Перед началом работы изучить существующие:

- AGENTS.md;
- repository documentation;
- Git branches и worktrees;
- model artifacts;
- previous M4 reports;
- benchmark scripts;
- requirements;
- test suites.

Исторические результаты использовать только с учётом их ограничений.

Не считать неизвестную NCNN weight precision доказанным FP32 baseline.

Не использовать прежние 45 benchmark images как основной новый набор данных.

Не повторять завершённые исследования без технического обоснования.

## 11. Подготовка новых evaluation datasets

Пользователь разрешил самостоятельно искать и загружать небольшие готовые размеченные выборки.

Не собирать новый training dataset вручную.

Не скачивать полные COCO, Objects365 или Open Images datasets без отдельного согласования.

### Dataset A — Common Objects Evaluation

Ориентировочно 200–300 изображений.

Назначение:

- сравнение YOLO11n и YOLO26n;
- оценка общих классов;
- измерение AP, precision и recall;
- сравнение исходной и reduced модели.

Использовать готовые validation/test annotations.

Предпочтительно обеспечить представительство основных общих классов и объектов разных размеров.

### Dataset B — Office Objects Evaluation

Ориентировочно 100–200 изображений.

Назначение:

- оценка офисных предметов, в том числе внутри контейнеров;
- верхний ракурс;
- occlusion;
- clutter.

Возможные источники:

- Objects365 validation;
- готовые размеченные наборы офисных и настольных сцен;
- Roboflow Universe;
- готовые indoor robotics datasets;
- другие открытые источники с проверяемыми annotations и лицензиями.

Приоритетные сценарии:

1. Мелкие предметы при съёмке сверху.
2. Несколько предметов внутри контейнера, в том числе частично перекрытых.
3. Естественные офисные и настольные сцены, разные масштабы и освещение.
4. Сцены без целевых предметов как отрицательные примеры.

Для метрик требуются независимые рамки экземпляров предметов, проверяемые названия классов и условия использования. Отдельно оценить общие классы и дополнительное покрытие Objects365.

### Dataset C — Performance Benchmark

100 новых изображений, ориентировочно.

Использовать одинаковые изображения для всех performance configurations.

Допускается использовать фиксированную подвыборку Dataset A и Dataset B.

Сохранять порядок изображений и SHA-256.

Не изменять содержимое benchmark dataset между сравниваемыми runs.

### Dataset D — INT8 Calibration

Отдельная репрезентативная выборка.

Размер определить с учётом backend и результатов pilot experiment.

Не использовать изображения независимой evaluation выборки для calibration.

Не подбирать параметры модели по финальному holdout test.

### Dataset requirements

Для каждого изображения сохранить:

- unique ID;
- source URL или dataset identifier;
- source split;
- license;
- SHA-256;
- annotation path;
- image dimensions;
- relevant class IDs.

Подготовить reproducible download scripts и manifests.

Проверить exact duplicates и потенциальные пересечения выборок.

Не требовать наличия большого количества изображений, если это не нужно для первого эксперимента.

Ограничения:

- Source validation split мог использоваться при выборе pretrained checkpoint.
- Не объявлять такую выборку полностью независимой от процесса разработки исходной модели.
- Для целевого domain generalization желательно использовать внешний набор изображений.
- При отсутствии достаточных annotations сообщать об ограничении.
- Не выдавать pseudo-labels от исследуемой модели за независимый ground truth.
- Не публиковать файлы с неподтверждёнными правами.

## 12. Y0.1 — Model Acquisition & Audit

Получить официальный YOLO26n Objects365 checkpoint.

Проверить:

- checkpoint source;
- SHA-256;
- file size;
- architecture;
- number of classes;
- model.names;
- input shapes;
- output shapes;
- detection head structure;
- number of parameters;
- MACs/FLOPs;
- supported inference modes;
- supported export formats;
- license.

Проверить архитектуру YOLO26, включая one-to-one и one-to-many branches.

Зафиксировать версии:

- Python;
- PyTorch на host;
- Ultralytics;
- ONNX;
- ONNX Runtime;
- NCNN;
- export toolchain.

Не полагаться исключительно на опубликованные FLOPs и parameter counts.

По возможности измерить фактическую архитектуру конкретного checkpoint.

Acceptance:

- checkpoint идентифицирован;
- словарь проверен;
- модель выполняет inference на host;
- provenance и configuration задокументированы.

## 13. Y0.2 — Functional Detection & Vocabulary Evaluation

Проверить YOLO11n COCO-80 и YOLO26n Objects365-365 на новых evaluation datasets.

Особое внимание уделить:

- офисным предметам;
- мелким объектам;
- объектам при наблюдении сверху;
- перекрытиям.

Сохранить:

- raw predictions;
- class labels;
- confidence;
- bounding boxes;
- annotated images;
- per-image results.

Раздельно оценить:

1. Общие классы YOLO11n и YOLO26n.
2. Дополнительные офисные категории Objects365.
3. Small-object detection.

Не сравнивать общий COCO mAP с общим Objects365 mAP как напрямую эквивалентные показатели.

Recall контейнеров не участвует в выборе модели.

Acceptance:

- функциональный inference подтверждён;
- coverage matrix подготовлена;
- пригодность модели для целевого сценария предварительно оценена.

## 14. Y0.3 — Output Filtering

Подготовить:

- YOLO11n COCO-25 filtered;
- YOLO26n Objects365 filtered по утверждённому mapping.

Backbone и detection head не изменяются.

Проверить:

- mapping;
- filtering behavior;
- confidence threshold;
- class-aware postprocessing;
- top-k limitations;
- correspondence between output indices and class names.

Различать filtering:

- до NMS/top-k;
- после NMS/top-k;
- внутри exported graph;
- во внешнем postprocessing.

Не предполагать, что все варианты дают одинаковый результат.

Если raw inference идентичен, переиспользовать сохранённые raw outputs для filtered comparisons.

Не дублировать аппаратные benchmark runs без необходимости.

Acceptance:

- outputs содержат только утверждённые классы;
- mapping корректен;
- семантические различия между filtering modes задокументированы.

## 15. Y0.4 — Physical Classification Head Reduction

После утверждения mapping создать экспериментальную YOLO26n Objects365 с сокращённой головой.

Основная гипотеза:

Физическое сокращение классификационной части модели с 365 до `K` утверждённых физических выходов может снизить нагрузку и размер outputs без существенного изменения качества сохранённых классов.

Требования:

1. Изучить реальную структуру detection head.
2. Определить все class-dependent layers.
3. Сохранить соответствующие pretrained weights и biases.
4. Сохранить порядок mapping.
5. Не изменять backbone.
6. Не изменять neck.
7. Не изменять regression branches.
8. Учесть one-to-one и one-to-many branches.
9. Проверить class-dependent metadata и graph configuration.
10. Корректно обновить число классов.

Не создавать случайно инициализированную classification head вместо переноса обученных весов.

Не выполнять простое slicing output tensor и называть его физическим сокращением.

На первом этапе допускается сокращать только конечные classification projections.

Если промежуточные classification layers имеют размеры, зависящие от исходного числа классов, исследовать их отдельно.

Не уменьшать промежуточные layers без доказанной возможности переноса весов или необходимости дополнительного обучения.

Не изменять reference checkpoint.

Подготовить reproducible reduction script.

Acceptance:

- reduced head содержит `K` физических выходов по утверждённому mapping;
- сохранены необходимые веса;
- reference model неизменна;
- изменения параметров и вычислительной сложности измерены;
- модель выполняет inference.

Если корректная физическая редукция невозможна без обучения, зафиксировать BLOCKED или PARTIAL и продолжить независимое сравнение B0/B1.

## 16. Y0.5 — Numerical Parity & Regression Tests

Сравнить оригинальную и reduced модели.

Проверить:

- corresponding class logits или scores;
- bounding box regression;
- feature/output shapes;
- class mapping;
- preprocessing equivalence;
- postprocessing behavior;
- detection counts;
- output ordering.

Где возможно, сравнивать raw tensors до top-k и NMS.

Не требовать необоснованного exact parity для финальных детекций, если изменение числа классов меняет candidate selection.

Отдельно объяснять:

- numerical drift;
- intentional output differences;
- mapping defects;
- backend-specific deviations.

Проверить несколько изображений, включая:

- пустую сцену;
- офисные предметы внутри контейнера;
- несколько известных предметов;
- несколько похожих объектов;
- отсутствующий целевой класс.

Подготовить unit и regression tests.

Acceptance:

- numerical tolerances определены до проверки;
- сохранённые классификационные outputs согласуются в пределах обоснованных допусков;
- regression branches не изменены непреднамеренно;
- class mapping проверен;
- выявленные различия объяснены.

## 17. Y0.6 — Export to NCNN and ONNX

Приоритетный runtime backend — NCNN.

ONNX использовать для:

- reference inference;
- graph inspection;
- numerical validation;
- backend comparison;
- дальнейшей quantization.

Проверить фактически поддерживаемые export modes конкретной версии YOLO26.

При необходимости использовать разные export contracts:

- end-to-end inference;
- traditional detection output;
- one-to-one;
- one-to-many.

Не предполагать совместимость существующего YOLO11n decoder с YOLO26.

Для каждого exported artifact сохранить:

- source checkpoint hash;
- export configuration;
- input size;
- input/output shapes;
- precision;
- backend;
- class mapping;
- artifact SHA-256;
- runtime requirements.

Не считать NCNN FP16 storage эквивалентным FP16 arithmetic.

Не считать export success подтверждением корректного inference.

Выполнить smoke tests и parity checks.

Acceptance:

- перспективные модели экспортированы;
- output contracts задокументированы;
- локальный inference работает;
- соответствие исходной модели проверено.

Если NCNN export несовместим с конкретной моделью, исследовать ONNX Runtime как fallback.

## 18. Y0.7 — Controlled CM5 Performance Benchmark

### Benchmark matrix

Основные варианты:

- A0: YOLO11n COCO-80.
- A1: YOLO11n COCO-25 filtered.
- B0: YOLO26n Objects365-365.
- B1: YOLO26n Objects365 filtered.
- B2: YOLO26n Objects365 reduced.

Input resolutions:

- 320×320.
- 416×416.
- 640×640.

Сначала NCNN.

ONNX Runtime полноценно сравнивать на наиболее перспективных конфигурациях.

Не выполнять полный декартов перебор всех параметров, если результаты пилотных экспериментов позволяют исключить очевидно неэффективные варианты.

### Experimental controls

Использовать:

- одинаковый Performance Dataset;
- одинаковое число измеренных изображений;
- одинаковый preprocessing contract;
- одинаковую границу измерения inference;
- одинаковую границу измерения full pipeline;
- фиксированные thread settings;
- одинаковую warmup policy;
- сопоставимые температурные условия.

При одинаковой inference graph не повторять inference исключительно ради другого output filtering.

Проверить 1, 2 и 4 CPU threads на перспективных конфигурациях.

Зафиксировать:

- CPU architecture;
- backend version;
- thread configuration;
- temperature;
- throttling status;
- CPU frequency telemetry, если доступна;
- memory usage.

### Measurement stages

Раздельно измерять:

- image decoding;
- preprocessing;
- model inference;
- postprocessing;
- full pipeline.

Не смешивать model initialization с steady-state inference.

Warmup исключать из основного измерения.

Сохранить raw per-image timings.

Повторять измерения перспективной конфигурации для оценки вариативности, только если существующих повторов недостаточно для конкретного решения; записать причину по §34.

### Metrics

- mean inference latency;
- median/p50;
- p95;
- full pipeline latency;
- inference FPS;
- processed FPS;
- CPU utilization;
- peak RSS;
- temperature;
- throttling;
- model size;
- parameters;
- MACs/FLOPs.

Не выдавать theoretical FLOPs за измеренную производительность.

Не использовать исторический benchmark как denominator speedup, если экспериментальные условия несопоставимы.

Acceptance:

- результаты воспроизводимы;
- одинаковые условия сравнения документированы;
- температурные и энергетические ограничения учтены;
- получены фактические показатели перспективных конфигураций.

## 19. Y0.8 — Fast Detector Selection

Сформировать Pareto frontier по скорости и качеству.

Основные критерии:

1. Recall целевых и мелких офисных предметов, mAP50–95 и покрытие словаря.
2. Sustained CPU-only FPS, p95 latency, CPU, RSS и простота эксплуатации.

При сопоставимых качестве и скорости предпочесть YOLO26n Objects365 за расширенный словарь. Не отклонять его по скорости исходного B0 до оценки разрешения, NCNN, сокращения головы и INT8. YOLO11n остаётся опорой общего сравнения.

Результат — выбранный Fast Detector и объяснение компромиссов.

## 20. Y1 — Additional Architecture & Resolution Optimization

Выполнять только после анализа Y0.

Исследовать:

- optimal input resolution;
- output filtering;
- efficient postprocessing;
- backend graph optimization;
- thread configuration;
- memory allocation;
- минимизацию лишних копирований;
- дополнительные корректные варианты сокращения classification head.

Не изменять утверждённый семантический состав словаря самостоятельно.

Не выполнять дорогостоящее обучение.

Цель — получить максимально эффективную модель простыми методами до применения сложных оптимизаций.

## 21. Y2 — Fine-tuning Decision

Fine-tuning не является обязательным этапом.

Оценить необходимость по результатам:

- office object recall;
- small-object performance;
- domain shift;
- reduced-head parity;
- недостаточного качества отдельных классов.

Если fine-tuning не требуется, присвоить этапу SKIPPED с обоснованием.

Если требуется, подготовить:

- исследовательскую гипотезу;
- подходящий готовый dataset;
- data preparation plan;
- training configuration;
- estimated compute requirements;
- expected benefit;
- evaluation protocol.

Не запускать обучение без отдельного подтверждения пользователя.

Не собирать новый training dataset вручную.

## 22. Y3 — INT8 Quantization

INT8-исследования разрешены пользователем.

Сначала использовать выбранную перспективную FP32 модель.

Исследовать применимые методы:

- Static PTQ.
- Selective INT8.
- Per-channel quantization.
- Backend-specific quantization.

Проверить фактически доступную поддержку операций и ARM64 kernels.

Не считать INT8 автоматически более быстрым.

Для NCNN проверить доступность нативного quantization toolchain.

Не предполагать, что стандартный Ultralytics NCNN export поддерживает INT8.

Использовать отдельный calibration dataset.

Сравнивать FP32 и INT8 при одинаковом input resolution и сопоставимом postprocessing.

Измерять:

- real latency;
- real FPS;
- peak RSS;
- model size;
- accuracy degradation;
- per-class recall;
- small-object recall.

При ухудшении качества исследовать selective quantization.

При отсутствии ускорения сохранять FP32 как допустимый final candidate.

Не перезаписывать reference models.

## 23. Y4 — Distillation & Structural Optimization

Этап условный.

Переходить к нему только при доказанной необходимости.

Возможные причины:

- недостаточный FPS;
- чрезмерная CPU load;
- недостаточное качество на меньшем разрешении;
- деградация после INT8;
- необходимость уменьшить width/depth модели.

Рассмотреть:

- teacher-student distillation;
- feature distillation;
- classification distillation;
- localization distillation;
- structured channel pruning;
- compact student architecture.

Не считать knowledge distillation самостоятельным ускорением модели, если её runtime architecture остаётся неизменной.

Не применять unstructured pruning без доказанной backend support.

До реализации представить:

- конкретную гипотезу;
- teacher selection;
- student architecture;
- dataset;
- compute requirements;
- expected improvement;
- risks;
- acceptance criteria.

Fine-tuning, distillation и structural pruning выполнять только после отдельного подтверждения пользователя.

Если предыдущие оптимизации обеспечивают необходимые результаты, этап пропустить.

## 24. Y5 — Joint ROS Camera & Detector Validation

Проверить совместную работу B2 с существующим ROS camera package. Пилот B0 использовать как подтверждённую базу интеграции, без автоматического повторения его матрицы.

Использовать неподвижный CM5 с OV5647.

Проверить camera profiles:

- 15 FPS;
- 30 FPS.

Camera topic:

camera/image_raw

Поддержать namespace и configurable input topic.

QoS должен быть совместим с существующим Best Effort publisher.

Использовать:

- bounded buffering;
- latest-frame policy;
- timestamp preservation;
- асинхронную обработку изображений;
- ограниченную очередь;
- отсутствие повторного открытия CSI camera.

Не пытаться обязательно обработать каждый camera frame.

При перегрузке допускается пропуск устаревших кадров.

Не допускать неограниченного роста latency.

### Detection output contract

Внутренне сохранять:

- model identifier;
- source class ID;
- canonical class ID;
- class name;
- confidence;
- bounding box;
- center coordinates;
- source image timestamp;
- source frame_id;
- image dimensions.

Bounding boxes и центры приводить к исходной системе координат изображения камеры, а не к model input или ROI.

Центр bounding box:

cx = (xmin + xmax) / 2

cy = (ymin + ymax) / 2

Финальный внешний формат ROS detection messages будет согласован при проектировании perception package.

Не реализовывать сложный внешний mission API в текущем исследовании.

### Joint metrics

- Camera subscriber FPS.
- Processed frame FPS.
- Model inference latency.
- Full pipeline latency.
- Frame age.
- p50/p95 latency.
- Observed frame drops.
- CPU utilization.
- RSS.
- Temperature.
- Throttling.

Не смешивать camera host-receipt timestamp с hardware exposure timestamp.

Не заявлять exposure-to-inference latency без соответствующей аппаратной измерительной возможности.

Acceptance:

- существующая камера и выбранная модель работают совместно;
- кадры не накапливаются в неограниченной очереди;
- координаты объектов корректно преобразуются;
- фактическая производительность системы измерена;
- ресурсы и аппаратные ограничения задокументированы.

## 25. Accuracy & Performance Acceptance Criteria

### Performance

Исследовательские ориентиры:

- 15 FPS — минимальный предварительный ориентир.
- 25–30 FPS — основная цель.
- 30+ FPS — дополнительная цель.

При одинаковых условиях ориентир для YOLO26n — ≥90% FPS YOLO11n; 80–90% допустимо, если расширенное покрытие и качество офисных предметов оправдывают разницу. Сравнивать одинаковые границы замера. Приоритет профиля сравнения — NCNN FP32, 320/416/640, те же кадры, потоки, preprocessing и сопоставимые термоусловия.

Это не абсолютные hard gates.

Более медленная модель может быть предпочтительнее при существенно лучшем recall.

Различать:

- standalone model FPS;
- standalone full-pipeline FPS;
- ROS integrated processed FPS.

Не требовать обработки более 30 уникальных кадров в секунду от camera stream на 30 FPS.

### Accuracy

Использовать:

- mAP50;
- mAP50-95;
- precision;
- recall;
- per-class AP;
- per-class recall;
- small-object recall.

Предварительный допустимый ориентир деградации после оптимизации — до 2 абсолютных процентных пунктов mAP50-95 относительно соответствующей reference модели.

При этом существенное ухудшение recall критических классов недопустимо даже при сохранении среднего mAP.

Определять small-object evaluation protocol заранее.

Для recall офисных предметов фиксировать:

- определение целевой категории и правила допустимости GT;
- IoU threshold;
- confidence threshold;
- number of ground-truth boxes;
- number of correctly detected boxes.

Не придумывать количественные accuracy results при отсутствии ground truth.

Если данных недостаточно для статистически убедительного вывода, обозначить это явно.

### Final candidate

Выбирать по speed/accuracy Pareto frontier.

Если цель достигнута простыми методами, не продолжать сложные оптимизации без доказанной дополнительной ценности.

## 26. Hardware Safety Policy

Использовать ранее согласованную hardware safety policy после проверки её актуальности.

Перед аппаратным запуском проверить:

- доступность устройства;
- temperature telemetry;
- current throttle flags;
- состояние питания;
- возможность корректного завершения процессов.

Исторически согласованные ограничения:

- preflight temperature ниже 75°C;
- остановка при температуре 85°C или выше;
- current throttle warnings → STOP;
- history-only warnings → сохранить в evidence;
- malformed или отсутствующая обязательная телеметрия → STOP/BLOCKED.

Не считать history-only warning доказательством стабильного питания.

Не обходить safety checks.

Не изменять аппаратные параметры для получения более высоких benchmark результатов.

При существенном аппаратном сбое остановить соответствующий эксперимент.

Не повторять автоматически аппаратный запуск после неизвестного transport failure до проверки состояния предыдущего процесса.

## 27. Research Organization

Использовать одну интерактивную основную сессию OpenCode для планирования и реализации. Research Architect и Research Engineer — обязанности этой сессии, а не обязательные отдельные запуски. Существующие профили сохраняются для целевого использования; действующие разрешения и штатные подтверждения инструментов не меняются.

### Research Architect

- Управляет исследованием.
- Поддерживает roadmap.
- Определяет гипотезы.
- Выбирает экспериментальные конфигурации.
- Определяет границы реализации и критерии проверки.
- Анализирует независимые reviews.
- Принимает решения о переходах между этапами.
- Контролирует scope.

### Research Engineer

- Реализует скрипты.
- Подготавливает datasets.
- Проверяет checkpoints.
- Выполняет reduction и export.
- Запускает тесты.
- Проводит разрешённые hardware experiments.
- Сохраняет raw evidence.
- Формирует технические отчёты.

### Research Reviewer

- Независимо проверяет код и evidence.
- Проверяет numerical parity.
- Проверяет class mapping.
- Проверяет fairness benchmark methodology.
- Проверяет provenance.
- Проверяет обоснованность conclusions.
- Не изменяет исходные файлы.
- Работает в отдельной read-only сессии. Не запускает команды, тесты или аппаратные прогоны.
- Подключается для аудита результатов, влияющих на допуск модели, корректность редукции, методику замеров на CM5 и итоговый выбор; не нужен для каждого рутинного действия.

Использовать актуальные конфигурации агентов OpenCode.

Все сообщения пользователю — на русском.

Код и техническая документация могут быть английскими.

## 28. Autonomous Execution Rules

Пользователь разрешает автономное выполнение Y0–Y5, включая:

- загрузку официальных checkpoints;
- загрузку небольших evaluation datasets;
- создание проектных virtual environments;
- установку Python libraries внутри project venv;
- создание экспериментальных моделей;
- export ONNX/NCNN;
- unit tests;
- integration tests;
- INT8 quantization;
- аппаратные benchmarks в рамках safety policy;
- переход между этапами после review.

Не запрашивать подтверждение для каждого обычного инженерного действия.

Отдельное подтверждение необходимо для:

- fine-tuning;
- distillation;
- structural pruning;
- дорогостоящего обучения;
- загрузки крупных datasets;
- системных изменений;
- изменения утверждённого vocabulary;
- существенного изменения архитектуры;
- commit;
- push;
- pull request.

При невозможности завершить отдельную задачу продолжать независимые разрешённые задачи.

Не считать наличие blocker основанием для выдумывания результата.

## 29. Scope & Risk Management

Не повторять ситуацию, при которой разработка benchmark infrastructure становится отдельным исследовательским проектом.

Правила:

- Не более двух циклов исправления одной инфраструктурной проблемы без повторного архитектурного решения.
- Не создавать сложные orchestration frameworks без необходимости.
- Переиспользовать существующие проверенные скрипты.
- Не увеличивать количество экспериментов без исследовательской гипотезы.
- Сначала выполнять короткие pilot experiments.
- Исключать неперспективные конфигурации до дорогостоящей оптимизации.
- Не проводить обучение ради формального прохождения roadmap.
- Не проводить redundant benchmarks.

При блокере фиксировать:

- техническую причину;
- evidence;
- влияние на исследование;
- альтернативные пути;
- необходимое решение пользователя.

## 30. Git & Artifact Management

Перед изменениями проверить:

- current repository;
- current branch;
- HEAD;
- worktree;
- tracked changes;
- untracked changes;
- remote configuration.

Не считать пустой tracked diff доказательством отсутствия пользовательской работы.

Не изменять чужие worktrees.

Не удалять пользовательские файлы.

Не выполнять:

- git reset;
- git clean;
- destructive checkout;
- force push.

Не создавать commit/push/PR без подтверждения.

Не перезаписывать исторические artifacts.

Использовать уникальные experiment directories.

Reference checkpoints и модели должны оставаться неизменными.

Для каждого эксперимента сохранять:

- experiment ID;
- config;
- model hashes;
- dataset manifest;
- runtime versions;
- test results;
- raw metrics;
- predictions;
- conclusions;
- status.

Не использовать /tmp как единственное долговременное хранилище evidence.

Не хранить секреты и credentials в repository artifacts.

## 31. Experiment Registry

Подготовить:

```text
docs/research/
  FAST_DETECTOR_OPTIMIZATION_SPEC.md
  FAST_DETECTOR_PROGRESS.md
  FAST_DETECTOR_EXPERIMENTS.md
  FAST_DETECTOR_DECISIONS.md
  M4_FAST_DETECTOR_REPORT.md
```

Фактические paths адаптировать к существующей структуре репозитория.

Для каждого этапа использовать статусы:

- PENDING;
- RUNNING;
- PASS;
- PARTIAL;
- FAIL;
- BLOCKED;
- SKIPPED.

Разделять:

- VERIFIED;
- INFERRED;
- UNKNOWN.

Не объявлять непроверенные предположения подтверждёнными результатами.

## 32. Deliverables

Обязательные результаты:

1. Checkpoint inventory.
2. COCO-25 vocabulary.
3. Objects365-65 vocabulary.
4. Canonical class mapping.
5. Dataset download/preparation scripts.
6. Evaluation manifests.
7. Reduced classification head script.
8. Numerical parity tests.
9. Export scripts.
10. ONNX/NCNN artifacts.
11. Benchmark configurations.
12. Raw timing measurements.
13. Accuracy reports.
14. Оценка качества офисных предметов в целевой сцене, включая дополнительные категории Objects365.
15. Small-object evaluation.
16. INT8 artifacts и comparison, если успешны.
17. Joint ROS camera/inference report.
18. Experiment registry.
19. Decision log.
20. Final fast detector recommendation.

Не требовать создания артефакта для этапа, который обоснованно пропущен. Зафиксировать соответствующий статус.

## 33. Final Research Report

Создать:

docs/research/M4_FAST_DETECTOR_REPORT.md

Отчёт должен содержать:

### Executive summary

- выбранная модель;
- достигнутая производительность;
- качество обнаружения;
- обоснование выбора;
- основные ограничения.

### Model comparison

Сравнительная таблица:

- YOLO11n-80;
- YOLO11n-25 filtered;
- YOLO26n-365;
- YOLO26n Objects365 filtered;
- YOLO26n Objects365 reduced;
- лучшие INT8 candidates.

Для каждого доступного варианта:

- resolution;
- backend;
- precision;
- threads;
- params;
- FLOPs;
- model size;
- inference FPS;
- full pipeline FPS;
- p50/p95;
- mAP;
- recall;
- recall офисных и мелких предметов;
- RSS;
- CPU;
- temperature.

### Optimization analysis

Отдельно показать влияние:

- vocabulary filtering;
- physical head reduction;
- input resolution;
- backend selection;
- INT8;
- thread settings.

Не приписывать ускорение одному фактору, если одновременно изменилось несколько параметров без контролируемого сравнения.

### Hardware validation

- текущая конфигурация CM5;
- temperature;
- throttling;
- power limitations;
- camera profile;
- integrated processed FPS;
- frame age;
- queue behavior.

### Remaining risks

- domain shift;
- insufficient box annotations;
- small-object limitations;
- occlusion;
- export compatibility;
- precision limitations;
- incomplete hardware evidence.

### Recommendations

- final Fast Detector configuration;
- необходимость дальнейшего обучения;
- необходимость дистилляции;
- вклад дополнительных офисных категорий в выбор модели;
- рекомендации для будущего каскада с YOLOE.

### Repository handoff

- Git branch и HEAD;
- changed files;
- model paths;
- SHA-256;
- test results;
- commands to reproduce;
- pending approvals.

## 34. Continuation baseline and execution order

Эта Goal заменяет исходный запуск Y0. Существующие checkpoints, datasets, рабочие файлы пользователя, отчёты и артефакты сохранить. Не повторять завершённые проверки без записанной технической причины: новый артефакт или runtime, другое разрешение/precision, изменение контракта либо проверяемая проблема воспроизводимости.

| Завершённая проверка | Подтверждённая граница |
|---|---|
| Аудит B0, согласованный профиль 58/59, B1 post-NMS | B1 сохранил COCO-21 метрики B0 на 320/416/640. Полный canonical mapping для интеграции остаётся открытым. |
| Редукция проекций B2 и паритет CPU FP32 | [18/18 пар](FAST_DETECTOR_OFFICE_PROFILE_TEST.md), точная регрессия в обеих ветвях; веса вне изменённых проекций сохранены. |
| Экспорт B2 NCNN FP32 320 | [4/4 проверки хоста, 8/8 проверки B2 на ARM64](FAST_DETECTOR_CM5_B2_NCNN.md); паритет плотных выходов. |
| Парный CM5 B0/B2, NCNN FP32 320/2 | 400 замеров, B2 **19,91–20,09 inference FPS**, **16,03–16,15 pipeline FPS**, **+18,40–20,89% pipeline FPS** относительно B0. Короткий файловый тест, не sustained и не ROS. |
| ROS с OV5647 | [Пилот B0 и сверка 245/245 заголовков](FAST_DETECTOR_ROS_PILOT.md); совместная работа B2 не проверена. |

Порядок продолжения:

1. Проверить B2 после NMS относительно B0, спроецированного на тот же профиль, отдельно от сравнения с полным B0. Измерить качество на общих классах и отдельно по дополнительным категориям Objects365. Заморозить независимый набор офисных предметов сверху до просмотра результатов; включить мелкие и перекрытые предметы внутри контейнеров.
2. Использовать текущий B2 NCNN 320/2 как baseline. Исследовать разрешения и runtime/потоки с сопоставимыми входами и watchdog; запускать 416/640 там, где это оправдано результатами качества. Фиксировать model-only, full-pipeline и wall FPS отдельно. Сопоставленный YOLO11n остаётся контролем для относительных целей §25.
3. Сравнить статический/селективный INT8 B2 с FP32 на отдельной калибровке; сохранить FP32 и проверять реальное выполнение операций на ARM64.
4. Провести B2 + OV5647 joint ROS validation по §24 на 15/30 FPS и проверку длительной нагрузки. Проверить canonical ID и пропуски, сохраняя различие между host receipt и аппаратной экспозицией.
5. Подвести итог по устойчивой скорости, качеству и покрытию (§25). 25–30 CPU-only FPS остаются ориентиром; не утверждать итоговый профиль по одному короткому замеру.

Поиск датасетов контейнеров, Household Tote Evaluation, отдельный box detector и вмешательство в OpenCLIP вне scope; YOLOE Variable-N оставить без изменений. Fine-tuning, distillation и structural pruning — только при доказанной необходимости и отдельном разрешении. Сохраняются §26 и правила воспроизводимости и публикации.

## 35. F9 — финальная конфигурация и приёмка

Этот раздел заменяет прежние критерии скорости и этапы дальнейшей оптимизации §§19–25 и §34 в части текущей задачи. Исходные B0/B2 и архивы экспериментов сохраняются.

- **Базовый кандидат:** B2 YOLO26n Objects365 NCNN FP32, 59 физических выходов / 58 семантических категорий. Приняты export, post-NMS/top-k parity с projected B0 на 322/322 изображениях, преимущество над сопоставимым YOLO11n по standalone pipeline и совместная работа с OV5647.
- **F9.1:** сравнить in-memory BGR standalone, воспроизводимый ROS replay и ROS live на CM5 при 320 px / 2 потока. Учёт publication, callback, completion, capture drops, latest-frame replacements и границ окна — раздельно. Длительности отсутствующих стадий не заменять нулями.
- **F9.2:** сравнить неизменённые профили OV5647 15/30 FPS. Выбрать по обработанным FPS, задержке и запасу CPU; сохранить Best Effort и latest-frame policy.
- **F9.3:** сравнить 320/416/640 px по сопоставимым данным. 256 px исключён из основной конфигурации. Низкий recall отдельных мелких предметов не является блокером и не требует обучения в этой задаче.
- **F9.4:** зафиксировать рекомендованный профиль, SHA-256, runtime, mapping, существующий контракт и ограничения в [итоговом отчёте](FAST_DETECTOR_FINAL_READINESS.md). Около 10 processed FPS предварительно достаточно. Проверка качества на реальных предметах внутри контейнеров будет проведена отдельно.
- Full/Selective INT8 отклонены по качеству. Дополнительные INT8, fine-tuning, distillation, structural pruning, поиск архитектуры, container detection и Cascade Integration исключены из F9. Не реализовывать динамический выбор профилей. Соблюдать эксклюзивность CM5, после закрытия F9 передать окно исследованию YOLOE Detection-only.

**Результат F9 принят:** **Fast Detector Candidate v1** — B2 NCNN FP32, 320×320, 2 CPU threads, OV5647 `camera.yaml` 15 FPS. В короткой паре — 11,45 processed FPS и p95 frame age 169,62 мс. Длительная устойчивость 15 FPS, acceptance на реальных предметах внутри контейнеров и нагрузка при совместной работе B2 и YOLOE не измерены. Standalone-оптимизация закрыта, CM5 остаётся в распоряжении YOLOE Detection-only. См. [F9 Readiness](FAST_DETECTOR_FINAL_READINESS.md) и [D008](FAST_DETECTOR_DECISIONS.md#d008--fast-detector-final-readiness-and-resource-handoff).
