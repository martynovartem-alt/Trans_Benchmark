# Translation Benchmark

Двухэтапный пайплайн для бенчмарка LLM-переводчиков: сначала модели переводят фразы датасета по разным промптам, затем модель-судья (LLM-as-a-judge) оценивает качество переводов и строит рейтинг промптов и моделей.

## Как это работает

1. **Этап 1 — перевод.** Каждая модель переводит строки XLSX-датасета по каждому промпту выбранного профиля. На этом этапе фиксируются только скорость и успешность ответа.
2. **Этап 2 — judge-оценка.** Модель-судья проверяет каждый перевод: критические ошибки, числовые ошибки и целевой язык (перевод не на тот язык — критическая ошибка). Итоговая метрика `Результирующая, %` — доля полностью корректных переводов.

Результаты каждого запуска сохраняются в `results/run_YYYYMMDD_HHMMSS/` (Excel/JSON-отчёты, `pipeline.log`, кэш judge-оценок, `run_config.json`), а сводка победителя дописывается в общий `leaderboard.xlsx`.

## Поддерживаемые провайдеры

Режим задаётся переменной `API_ACCESS_MODE` в `.env`:

| Режим | Описание |
|---|---|
| `local` | Любой OpenAI-совместимый сервер (LM Studio, Ollama, vLLM). Без VPN и лимитов RPS |
| `oauth` | Корпоративный AlfaGen API по OAuth (VPN/VDI, до 2 RPS) |
| `sandbox` | Корпоративный Sandbox API по UUID-токену (VPN/VDI, 0.2 RPS) |

Судью можно вынести на отдельного провайдера через `METRIC_ACCESS_MODE` (например, переводить локальной моделью, а оценивать через DeepSeek API).

## Быстрый старт

```bash
pip install -r requirements.txt
cp .env.example .env   # заполните доступы к выбранному провайдеру
```

Запуск через интерактивный мастер:

```bash
python run_pipeline.py
```

Или через консольное меню с выбором промптов, датасета и числа строк:

```bash
python benchmark_menu.py
```

Неинтерактивный запуск на весь датасет:

```bash
python run_pipeline.py --non-interactive --access-mode local \
  --models <model_id> --sample-size all --yes --no-open
```

## Структура проекта

| Файл | Назначение |
|---|---|
| `run_pipeline.py` | Основной двухэтапный пайплайн (мастер + CLI) |
| `benchmark_menu.py` | Интерактивное меню запуска |
| `llm_metric_evaluator.py` | Этап 2: judge-оценка переводов |
| `prompts.py` / `prompts_legacy.py` | Профили промптов `current` и `legacy` |
| `make_mock_dataset.py` | Генерация мок-датасета (языки СНГ + упрощённый китайский) |
| `combine_datasets.py` | Объединение датасетов |
| `translation_test_dataset_*.xlsx` | Тестовые датасеты |
| `leaderboard.xlsx` | Накопительный лидерборд по всем прогонам |
| `tests/` | Тесты пайплайна |

## Документация

- [QUICK_START.md](QUICK_START.md) — подробная инструкция по запуску и настройке провайдеров
- [README_RUNBOOK.md](README_RUNBOOK.md) — полный ранбук
- [RELEASE_NOTES.md](RELEASE_NOTES.md) — история изменений
- [HISTORICAL_DATASETS.md](HISTORICAL_DATASETS.md) — описание исторических датасетов
