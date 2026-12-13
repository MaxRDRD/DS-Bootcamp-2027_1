# Item-to-Item Recommender System (`bootcamp_w1_2027`)

Двухэтапная leak-free рекомендательная система (Candidate Generation + Learning-to-Rank) для задачи предсказания `first_text_message` в блоке похожих объявлений (i2i).

Полная формулировка условия собрана в [TASK.md](TASK.md).

---

## 1. Ключевые инсайты EDA (103.2M событий, 18.7M объявлений)

* **`catalog.parquet`:** `18,702,097` активных объявлений, `27` микрокатегорий, `85` регионов, `3,943` локации. Медианный размер пула кандидатов `(microcat_id, region_id)` на запрос — `15,662` объявлений (максимум `686,971`).
* **`history.parquet`:** `103,244,454` событий за `28` дней (`view` — `91.18%`, `favorite` — `7.09%`, `first_text_message` — `1.73%`).
* **Повторные касания (`user_hist`):** на симуляции отсечения (`T = -24h`) **~15.01%** новых `first_text_message` совершаются по объявлениям, которые покупатель уже просматривал ранее, и **~7.59%** — по добавленным в `favorite`. Поэтому ранее просмотренные (но не написанные) объявления сохранены как один из ключевых источников кандидатов.
* **Сильная локальность:** **83.79%** будущих целевых контактов имеют ту же `location_id`, что и опорное объявление (`anchor_item_id`).

---

## 2. Архитектура решения (Two-Stage RecSys + DuckDB)

Чтобы обрабатывать `103.2M` событий и `18.7M` объявлений за разумное время на CPU в рамках `15.7 ГБ RAM` без утечек данных из будущего, расчёт исторических агрегатов и генерация кандидатов реализованы в **DuckDB** (колоночное чтение Parquet + out-of-core spilling + поэтапный Parquet-кэш), а финальное ранжирование — на **LightGBM LambdaRank**.

```mermaid
flowchart LR
    H["history.parquet (103.2M) + catalog.parquet (18.7M)"] -->|"DuckDB (строго t < cutoff)"| S1
    subgraph S1["Stage 1: 4 генератора кандидатов -> Top-100"]
        G1["G1: User History (view/fav decay)"]
        G2["G2: i2i Anchor (IUF + time decay + cosine)"]
        G3["G3: i2i по 3 последним айтемам юзера"]
        G4["G4: Popularity (location_id + region_id fallback)"]
    end
    S1 -->|"Объединение + фильтр активных, microcat, region, !=anchor, !messaged"| FE["Stage 2: 42 leak-free признака (float32)"]
    FE -->|"LightGBM LambdaRank (NDCG@10)"| OUT["Top-10 -> answer.csv & answer_extra.csv"]
```

---

## 3. Подход к валидации и защита от утечек (Zero Data Leakage)

* **Строгие временные сплиты ([`splits.py`](src/i2i_recsys/splits.py)):**
  * **Train (`T_train = -48h`):** исторические таблицы строятся строго по `t < -48h`, запросы — из просмотров `[-54h, -48h)`, таргет `first_text_message` — в окне `[-48h, -24h)` (исключая пары, уже получившие `first_text_message` до `-48h`). Всего `34,996` запросов (`15,695` групп с позитивами, `1,458,320` строк для обучения ранкера).
  * **Validation (`T_val = -24h`):** все статистики и i2i-граф пересчитываются заново строго по `t < -24h`, запросы из `[-30h, -24h)`, таргет — в `[-24h, 0)`. Оценка метрик (`NDCG@10`, `Recall@100`) ведётся на всех `34,991` валидационных запросах (`3,271,213` пар кандидат-запрос), включая запросы без позитивов в пуле кандидатов (честный offline-прокси тестовой метрики).
  * **Test (`T_test = 0`):** инференс для `requests_extra.parquet` (`539,098` запросов) и `requests.parquet` (`31,038` запросов) использует все 28 дней (`t < 0`).
* **Все 42 признака Stage-2** (конверсии с Laplace-сглаживанием, тренды 24ч/7д, i2i-близость с IUF и косинусной нормализацией, `user_hist_score`, `anchor_view_age_h`, `user_cand_dt_to_anchor_h`) рассчитываются исключительно из событий `< cutoff` и известной в момент запроса метаинформации.
* **Честное замечание про `catalog.parquet`:** в условии задачи каталог передан единым снепшотом активных объявлений на момент `T = 0` (история статусов деактивации не выдана). На офлайн-валидации `T = -24h` мы фильтруем кандидатов по этому каталогу как приближению активного инвентаря; в продакшне для полного исключения survivorship bias используется исторический лог статусов объявлений (CDC / snapshot на момент `T_val`).

---

## 4. Офлайн-метрики качества (Validation при `T = -24h`, `34,991` запрос)

### Stage 1: Полнота стадии кандидатогенерации (`Recall@100`)

Среднее число кандидатов на запрос: **`93.49`** (Train `Recall@100 = 0.34698`).

| Генератор | Recall@100 (Val) | Назначение |
|---|---|---|
| **G1: `user_hist`** | `0.24238` | Повторный интерес к просмотренным / избранным объявлениям |
| **G2: `i2i_anchor`** | `0.22508` | Co-visitation от `anchor_item_id` (14-дневное окно, $\Delta t \le 48\text{ч}$, IUF, косинус) |
| **G3: `i2i_user_recent`** | `0.19975` | Co-visitation от 3 последних объявлений покупателя в той же `(microcat, region)` |
| **G4a: `pop_location`** | `0.05315` | Топ популярных активных объявлений в той же `location_id` |
| **G4b: `pop_region`** | `0.03721` | Региональный popularity fallback (холодный старт) |
| **Итого (объединённый пул Top-100)** | **`0.33517`** | Покрывает **33.52%** всех будущих `first_text_message` среди 18.7M каталога |

### Stage 2: Сравнение бейзлайнов и ранкеров (`NDCG@10`)

| Модель / Бейзлайн | NDCG@10 | HitRate@10 | Recall@10 | Recall@50 |
|---|---|---|---|---|
| `popularity_loc_reg` (Popularity baseline) | `0.01245` | `0.03898` | `0.02248` | `0.13467` |
| `pure_anchor_i2i` (Только i2i от якоря) | `0.07287` | `0.16673` | `0.11950` | `0.23873` |
| `multi_source_heuristic` (Эвристика 4 генераторов) | `0.15995` | `0.30073` | `0.21707` | `0.29543` |
| `lgbm_binary` (`LGBMClassifier`, best iter `99`) | `0.16089` | `0.30479` | `0.22520` | `0.31845` |
| **`lgbm_lambdarank` (`LGBMRanker`, best iter `88`)** | **`0.16439`** | **`0.30459`** | **`0.22621`** | **`0.31835`** |

* **Топ-5 признаков по важности (Gain):** `retrieval_score` (`252,762`), `user_hist_score` (`151,578`), `cand_last_seen_age_h` (`45,351`), `i2i_user_recent_score` (`42,626`), `user_last_event_age_h` (`40,616`).

---

## 5. Как использовать рексистему в продакшне

В реальном высоконагруженном продакшне (десятки миллионов объявлений, тысячи RPS, SLA **p99 < 50 мс**) батчевый DuckDB заменяется на трёхконтурную архитектуру, полностью сохраняющую логику признаков:

```mermaid
flowchart TB
    subgraph OFFLINE["1. Offline Batch (Spark / ClickHouse, каждые 2-6 ч)"]
        LOGS["Исторический лог событий"] --> I2I["Пересчёт i2i_pairs, item_stats<br/>и pop_loc / pop_reg топов"]
        I2I --> KV["Redis / Aerospike<br/>item_id -> Top-60 i2i<br/>(microcat,reg,loc) -> Top-50 pop"]
    end

    subgraph STREAM["2. Near-Real-Time (Kafka + Apache Flink, < 1 сек)"]
        EV["События view / favorite / first_text_message<br/>+ CDC статусов объявлений"] --> KFK["Kafka"]
        KFK --> FLK["Flink"]
        FLK -->|"Обновление user_item_hist,<br/>user_messaged и views_24h"| KV
    end

    subgraph SERVING["3. Online Serving API (< 50 ms p99)"]
        REQ["Запрос (user_id, anchor_item_id)"] --> API["Go / FastAPI сервис"]
        API -->|"Batch MGET (5-10 мс)"| KV
        API -->|"Фильтрация + 42 фичи"| FEAT["Матрица <= 100 кандидатов"]
        FEAT -->|"ONNX Runtime / Treelite C++ (1-2 мс)"| RANK["Top-10 рекомендаций"]
        RANK -->|"Feature Logging в Kafka -> ClickHouse"| LOGF["Обучающий датасет без skew"]
    end
```

### Ключевые аспекты продакшн-эксплуатации:
1. **Разделение Offline и Near-Real-Time вычислений:**
   * Тяжёлый пересчёт матрицы совместных просмотров `i2i_pairs` (14-дневное окно) и длинных окон `item_stats` (`7d`/`28d`) выполняется офлайн на Spark/ClickHouse и заливается в **Redis / Aerospike** (при 18.7M товаров Top-60 соседей с квантованными `float16` скорами занимают единицы гигабайт RAM).
   * Пользовательские действия (`view`, `favorite`, `first_text_message`) и счётчики последних 24 часов (`views_24h`) обновляются потоково через **Kafka $\to$ Apache Flink** за миллисекунды — как только юзер отправил сообщение по объявлению, оно мгновенно попадает в `user_messaged` и исчезает из рекомендаций.
2. **Деактивация объявлений (Freshness):** поток изменений каталога (Debezium CDC $\to$ Kafka) синхронно снимает флаг активности в кэше Redis или удаляет проданный товар из прерасчитанных списков популярности.
3. **Быстрый инференс (SLA < 50 мс):** на этапе Stage-2 вектор из ~100 кандидатов $\times$ 42 `float32`-признака прогоняется через **ONNX Runtime** или **Treelite (C++)** внутри сервиса (время скоринга батча из 100 строк — 1–2 мс).
4. **Холодный старт (Cold Start):** новые объявления с нулевой историей i2i попадают в выдачу через потоково обновляемый `pop_loc`/`pop_reg` и могут дополнительно поддерживаться контентным эмбеддинг-генератором (BERT/CLIP + HNSW) и слотом exploration (5–10% позиций для свежих объявлений).
5. **Устранение Training-Serving Skew и переобучение:** в момент ответа онлайн-сервис логирует ровно те 42 значения признаков, которые были поданы в модель (**Feature Logging** в Kafka $\to$ ClickHouse). Новые модели обучаются прямо на этих залогированных векторах, проходят офлайн Quality Gate (`NDCG@10` на вчерашних 24 часах), теневой прогон и онлайн **A/B-тест** (рандомизация по `user_id`, целевая метрика — конверсия в `first_text_message`, guardrails — p99 latency и доля пустых выдач).

---

## 6. Структура проекта и воспроизведение

```text
bootcamp_w1_2027/
├── configs/config.yaml          # Гиперпараметры DuckDB, сплитов, генераторов и LightGBM
├── src/i2i_recsys/
│   ├── config.py                # Загрузка конфига, константы времени, DuckDB-подключение
│   ├── metrics.py               # Точные формулы NDCG@10, DCG/IDCG, Recall@K, HitRate@10
│   ├── splits.py                # Временные сплиты (-48h / -24h) без утечек
│   ├── candidates.py            # Stage 1: 4 генератора + i2i co-visitation в DuckDB
│   ├── features.py              # Stage 2: 42 float32-признака
│   ├── ranker.py                # Сравнение бейзлайнов и обучение LightGBM LambdaRank/Binary
│   ├── inference.py             # Чанкованный инференс -> answer_extra.csv & answer.csv
│   └── validator.py             # 100% аудит формата, размера и бизнес-правил
├── scripts/
│   ├── run_train_eval.py        # Обучение + офлайн оценка (~8 мин)
│   ├── run_predict.py           # Предсказание на всех 539,098 запросах (~18 мин)
│   └── validate_submission.py   # Проверка answer.csv и answer_extra.csv (~14 сек)
├── tests/test_metrics_and_rules.py
├── artifacts/
│   ├── models/                  # Обученные модели LightGBM и ranker_metadata.json
│   └── reports/                 # offline_eval_report.json и submission_validation.json
├── TASK.md                      # Полное условие задания
├── answer.csv                   # Сабмит на Stepik (31,038 запросов, 3.96 МБ)
└── answer_extra.csv             # Полный ответ (539,098 запросов, 68.80 МБ)
```

### Подготовка данных
Распакуйте исходный архив датасета в **корень репозитория** (рядом с `README.md`), чтобы в корне лежали 4 файла: `catalog.parquet`, `history.parquet`, `requests.parquet`, `requests_extra.parquet` (или укажите путь к ним в `configs/config.yaml` $\to$ `paths.data_dir`).

### Установка и запуск (Linux / macOS — `bash`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Юнит-тесты формул и бизнес-правил
pytest -v

# 2. Обучение моделей и расчёт офлайн-метрик (Recall@100 + NDCG@10)
python scripts/run_train_eval.py

# 3. Генерация answer_extra.csv и answer.csv
python scripts/run_predict.py

# 4. Полная проверка обоих файлов ответа
python scripts/validate_submission.py
```

### Установка и запуск (Windows — `PowerShell`)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 1. Юнит-тесты формул и бизнес-правил
.\.venv\Scripts\pytest.exe -v

# 2. Обучение моделей и расчёт офлайн-метрик (Recall@100 + NDCG@10)
.\.venv\Scripts\python.exe scripts/run_train_eval.py

# 3. Генерация answer_extra.csv и answer.csv
.\.venv\Scripts\python.exe scripts/run_predict.py

# 4. Полная проверка обоих файлов ответа
.\.venv\Scripts\python.exe scripts/validate_submission.py
```

---

## 7. Верификация файлов ответа и воспроизводимость

Аудит `100%` строк и всех `5,390,894` рекомендованных пар через [`validator.py`](src/i2i_recsys/validator.py) (`artifacts/reports/submission_validation.json`):

| Файл | Запросов | Размер | Рекомендаций (ср./запрос) | Нарушения правил (каталог / категория+регион / якорь / `first_text_message`) | Статус |
|---|---|---|---|---|---|
| **`answer.csv`** | `31,038` | **`3.9614 МБ`** ($\le 5$ МБ) | `310,373` (`9.9998`, `0` пустых) | **`0 / 0 / 0 / 0`** | **PASSED** |
| **`answer_extra.csv`** | `539,098` | `68.8036 МБ` | `5,390,894` (`9.9998`, `1` пустой) | **`0 / 0 / 0 / 0`** | **PASSED** |
| **Согласованность** | `requests` $\subset$ `requests_extra` | — | 100% посимвольное совпадение | `subset_exact_match: true` | **PASSED** |

### Подтверждение побайтовой воспроизводимости (`SHA-256`)
Все этапы пайплайна (детерминированные tie-breakers `item_id ASC` в DuckDB, округление параллельных сумм `ROUND(..., 5)`, `deterministic=True` + `force_col_wise=True` в LightGBM, фиксированный `random_state=42`) гарантируют 100% повторяемость результата. Независимый повторный прогон инференса на `requests.parquet` побайтово совпал с `answer.csv`, полученным из полного прогона `requests_extra.parquet`:
* **`SHA-256 (answer.csv)`:** `dc2460071d2ea4082328ab30346cc8851bd6ce3ecc427ceadfe7aa8c7bf0750e`
