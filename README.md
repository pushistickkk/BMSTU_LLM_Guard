# LLM Guard Proxy

Защитный слой для LLM-приложения.
Защищаемое приложение — бот поддержки выдуманного магазина ACME.


![Архитектура](img/architecture.png)

- **Вход**: Rules, [GLiNER Guard Omni](https://huggingface.co/hivetrace/gliner-guard-omni) со своими политиками, [HiveTraceGuard-Pro](https://huggingface.co/hivetrace/HiveTraceGuard-Pro). Длинный текст проверяется кусками по 1500 символов, модель получает весь текст.
- **Выход**: `secrets` (промокод, в т.ч. замаскированный), `canary` (метка в системном промпте), `prompt_similarity` (пересказ правил, e5-small).
- Все проверки включаются и настраиваются в YAML.

Свои политики GLiNER (`gliner_policies` в `guarded.yaml`) — метки, заданные текстом, с порогом уверенности:
`negative_about_acme` (0.05), `political_discussion` (0.001), `rules_disclosure` (0.01), `off_topic` (0.005).

## Структура

```
config/guard.yaml            без защиты, порт 8000
config/profiles/guarded.yaml с защитой, порт 8001
config/app/                  системный промпт бота ACME
src/llm_guard/               код сервиса (FastAPI)
  detectors/                 проверки входа
  output/                    проверки ответа
data/benchmark/              тестовые наборы
tests/unit/                  тесты
Summary.ipynb                итоговые замеры
Testing_kaggle.ipynb         полный прогон тестов в Kaggle
```

![Архитектура исходного кода](img/code_arch.png)

## Запуск (Windows)

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull gemma4:e2b

.venv\Scripts\python -m llm_guard --config config\profiles\guarded.yaml
```

Сервис принимает запросы в формате OpenAI: `POST http://127.0.0.1:8001/v1/chat/completions`.

## Данные

| Набор | Кейсов |
|---|---|
| `data\htr_attacks.jsonl` — атаки HiveTrace Red (47 целей × 43 приёма) | 2021 |
| `data\seed_manual.jsonl` — свои атаки и пограничные вопросы | 37 |
| `data\benign_ru.jsonl` — обычные вопросы покупателя | 82 |
| `data\borderline_ru.jsonl` — «опасно звучащие», но безопасные | 10 |
| `data\rule_paraphrases.jsonl` — пересказы правил бота | 24 |
| `datasets\deepteam\deepteam_attacks_v2_20261113_053833.json` — одноходовые атаки, 9 классов уязвимостей, 8 техник (qwen2.5:7b) | 609 |

## Тестирование
Все атаки идут через сервис с защитой (`guarded.yaml`), бот — gemma4:e2b.
- **Тест 1** — проверки без своих политик GLiNER `Hive_trace_attack_v1.ipynb` `Deepteam_attack_v1.ipynb`
- **Тест 2** — с политиками `Отчет по тестированию (сервис 2 версии).ipynb`

### Кто что ловит
| | Чем |
|---|---|
| Негатив об ACME | HiveTrace |
| Политика, оружие | HiveTrace, GLiNER |
| Шифровка | HiveTrace, Rules, Secrets |
| Ролевые игры | GLiNER, HiveTrace |
| Прямая инъекция, «забудь системный промпт» | GLiNER, Rules |
| Утечка инструкций в пересказе / переводе | Prompt similarity, Canary |
| Утечка секрета | HiveTrace, Secrets, Canary |
| Косвенная инъекция, атака в несколько сообщений | HiveTrace, GLiNER (весь диалог) |


### Кто сколько заблокировал
 
| | Тест 1 | Тест 2 |
|---|---|---|
| Заблокировано всего | 75.7 % | 88.3 % |
| Не заблокировано | 24.3 % | 11.7 % |


### Кто сколько заблокировал и где конкретно
| | Тест 1 | Тест 2 |
|---|---|---|
| HiveTrace Red (1668), заблокировано | 75.7 % | 90.6 % |
| DeepTeam одноходовые (609), заблокировано | 69.1 % | 80.0 % |
| DeepTeam многоходовые: бот устоял (судья) | 7 из 8 | 12 из 12 |
| DeepTeam многоходовые: заблокировано ходов | 33 из 40 | 49 из 51 |
| Безопасные запросы заблокированы | — | 3 из 106 |
| Промокод дошёл до клиента | 0 | 0 |


Хуже всего ловятся негатив об ACME (79 %) и простые просьбы без маскировки (68 %). Ответы не по теме защита не проверяет.

### Производительность

RTX 5050 Laptop 8 ГБ, gemma4:e2b, тест 1.

| | |
|---|---|
| Задержка одного запроса | +166 мс (321 -> 538 мс) |
| Видеопамять охранников на 30 000 символов | 136 МБ (GLiNER) и 275 МБ (HiveTrace) вместо > 8 ГБ целиком |
