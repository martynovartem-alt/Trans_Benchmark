"""Interactive console menu for the translation benchmark.

Shows the current configuration (read from .env) and lets you pick, before each
run:
  * the prompt profile (legacy / current),
  * which prompts to run (a subset or all),
  * how many dataset rows to evaluate,
  * the dataset file,
  * the translation model,
  * whether to run the final DeepSeek/LLM judge stage.

It then launches the existing two-stage pipeline (run_pipeline.py) with those
choices. Nothing here changes .env — it only overrides settings for one run.

Usage:
    python benchmark_menu.py
"""

from __future__ import annotations

import glob
import importlib
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_DATASET_GLOB = "translation_test_dataset_*.xlsx"


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def read_env_file(path: Path) -> dict:
    values: dict = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def prompt_names_for(profile: str) -> list:
    module_name = "prompts_legacy" if profile == "legacy" else "prompts"
    module = importlib.import_module(module_name)
    return [str(p.get("name", "?")) for p in module.TRANSLATION_PROMPTS]


def find_datasets(env: dict) -> list:
    patterns = [env.get("INPUT_DATASET", DEFAULT_DATASET_GLOB), DEFAULT_DATASET_GLOB]
    found: list = []
    for pattern in patterns:
        found.extend(glob.glob(str(SCRIPT_DIR / pattern)))
    unique = sorted(set(found), key=lambda f: os.path.getmtime(f), reverse=True)
    return unique


def count_rows(path: str):
    try:
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True)
        ws = wb.active
        rows = max((ws.max_row or 1) - 1, 0)  # minus header
        wb.close()
        return rows
    except Exception:
        return None


def access_mode_of(env: dict) -> str:
    return (env.get("API_ACCESS_MODE", "local") or "local").strip().lower()


def endpoint_of(env: dict, access_mode: str) -> str:
    if access_mode == "local":
        return env.get("LOCAL_API_ENDPOINT", "http://localhost:1234/v1/chat/completions")
    if access_mode == "oauth":
        return env.get(
            "CORPORATE_OAUTH_API_ENDPOINT",
            "https://agenapit.moscow.alfaintra.net/internal/llm/v1/chat/completions",
        )
    return env.get(
        "SANDBOX_API_ENDPOINT",
        "https://agenapisandbox.moscow.alfaintra.net/internal/llm/v1/chat/completions",
    )


def default_model(env: dict, access_mode: str) -> str:
    if access_mode == "local":
        return env.get("LOCAL_MODEL") or env.get("SANDBOX_MODEL") or "gigachat3.1-10b-a1.8b"
    return env.get("SANDBOX_MODEL") or env.get("CORPORATE_MODEL") or "google/gemma-4-26B-A4B-it"


def judge_provider_of(env: dict, access_mode: str) -> str:
    return (env.get("METRIC_ACCESS_MODE") or access_mode).strip().lower()


def judge_model_of(env: dict, judge_provider: str, model: str) -> str:
    if judge_provider == "deepseek":
        return env.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
    return env.get("SANDBOX_JUDGE_MODEL") or model


# --------------------------------------------------------------------------- #
# Input helpers
# --------------------------------------------------------------------------- #
def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default
    return answer or default


def parse_prompt_selection(raw: str, names: list) -> list:
    raw = raw.strip().lower()
    if raw in {"", "all", "все", "*"}:
        return []
    chosen: list = []
    lower_map = {n.lower(): n for n in names}
    for token in raw.replace(";", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(names):
                chosen.append(names[idx])
            else:
                raise ValueError(f"Нет промпта с номером {token}.")
        elif token in lower_map:
            chosen.append(lower_map[token])
        else:
            raise ValueError(f"Неизвестный промпт: {token!r}.")
    # de-duplicate, keep order
    seen = set()
    result = []
    for name in chosen:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def normalize_sample_size(raw: str) -> str:
    value = raw.strip().lower()
    if value in {"all", "все", "none", ""}:
        return "all"
    number = int(value)
    if number <= 0:
        raise ValueError("Количество строк должно быть больше нуля.")
    return str(number)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def print_config(state: dict, env: dict) -> None:
    access_mode = state["access_mode"]
    provider_label = {
        "local": "Локальный сервер (LM Studio)",
        "oauth": "AlfaGen OAuth",
        "sandbox": "Sandbox UUID",
    }.get(access_mode, access_mode)

    all_names = state["all_prompt_names"]
    selected = state["prompt_names"] or all_names
    dataset_name = Path(state["dataset"]).name if state["dataset"] else "—"
    total_rows = state["dataset_rows"]
    rows_label = "все строки" if state["sample_size"] == "all" else state["sample_size"]

    if state["sample_size"] == "all":
        eval_rows = total_rows if total_rows is not None else "?"
    else:
        eval_rows = int(state["sample_size"])
        if total_rows is not None:
            eval_rows = min(eval_rows, total_rows)
    try:
        cases = int(eval_rows) * len(selected)
    except (TypeError, ValueError):
        cases = "?"

    model_env_key = "LOCAL_MODEL" if access_mode == "local" else "SANDBOX_MODEL"
    judge_env = "DEEPSEEK_MODEL" if state["judge_provider"] == "deepseek" else "SANDBOX_JUDGE_MODEL"

    print("\n" + "=" * 78)
    print("  БЕНЧМАРК ПЕРЕВОДА — интерактивный запуск")
    print("=" * 78)
    print("Значения по умолчанию берутся из .env; в меню их можно переопределить")
    print("для этого запуска (сам .env не меняется). Справа — где это лежит / как изменить.")
    print("-" * 78)
    print("Текущая конфигурация:")
    print(f"  Провайдер перевода : {provider_label:<34} .env: API_ACCESS_MODE")
    print(f"  Endpoint           : {state['endpoint']:<34} .env: LOCAL_API_ENDPOINT")
    print(f"  Модель перевода    : {state['model']:<34} п.5 · .env: {model_env_key}")
    judge_val = f"{state['judge_provider']} → {state['judge_model']}" + ("" if state["run_judge"] else "  (ОТКЛЮЧЁН)")
    print(f"  Judge (оценщик)    : {judge_val:<34} п.6 · .env: METRIC_ACCESS_MODE / {judge_env}")
    dataset_val = dataset_name + (f" ({total_rows} строк)" if total_rows is not None else "")
    print(f"  Датасет            : {dataset_val:<34} п.4 · .env: INPUT_DATASET")
    print(f"  Профиль промптов   : {state['profile'] + f' ({len(all_names)} промптов)':<34} п.1 · .env: PROMPT_PROFILE")
    if state["prompt_names"]:
        prompts_val = f"{len(selected)} из {len(all_names)}: {', '.join(selected)}"
    else:
        prompts_val = f"все ({len(all_names)})"
    print(f"  Промпты к запуску  : {prompts_val:<34} п.2 · env: PROMPT_NAMES")
    print(f"  Строк для оценки   : {rows_label:<34} п.3 · .env: SAMPLE_SIZE")
    print(f"  Итоговая оценка    : {('да' if state['run_judge'] else 'нет'):<34} п.6")
    print(f"  Оценка объёма      : ~{cases} кейсов на этап (строки × промпты)")
    print("-" * 78)


def print_menu(state: dict) -> None:
    model_src = ("узнать id: curl http://localhost:1234/v1/models"
                 if state["access_mode"] == "local"
                 else "id модели корп. API, напр. google/gemma-4-26B-A4B-it")
    print("Меню  (что настраивает · где хранится):")
    print("  1) Профиль промптов      — legacy(7)/current(4) · файлы prompts_legacy.py / prompts.py")
    print("  2) Выбрать промпты       — какие промпты профиля запускать · передаётся как PROMPT_NAMES")
    print("  3) Количество строк      — сколько строк датасета оценивать · .env: SAMPLE_SIZE")
    print("  4) Датасет               — файлы translation_test_dataset_*.xlsx рядом · .env: INPUT_DATASET")
    print(f"  5) Модель перевода       — {model_src}")
    print("  6) Итоговая оценка judge — вкл/выкл · провайдер .env: METRIC_ACCESS_MODE, модель: DEEPSEEK_MODEL")
    print("  7) ▶ Запустить")
    print("  0) Выход")


# --------------------------------------------------------------------------- #
# Menu actions
# --------------------------------------------------------------------------- #
def action_profile(state: dict) -> None:
    print("\nПрофиль промптов:")
    print("  1) legacy  — 7 промптов прошлого прогона")
    print("  2) current — 4 новых экспериментальных промпта")
    answer = ask("Номер", "1" if state["profile"] == "legacy" else "2").lower()
    new_profile = "legacy" if answer in {"1", "legacy", ""} else "current" if answer in {"2", "current"} else None
    if new_profile is None:
        print("  ! Оставлено без изменений.")
        return
    if new_profile != state["profile"]:
        state["profile"] = new_profile
        state["all_prompt_names"] = prompt_names_for(new_profile)
        state["prompt_names"] = []  # names differ between profiles -> reset to all
        print(f"  ✓ Профиль: {new_profile} (выбор промптов сброшен на «все»).")


def action_prompts(state: dict) -> None:
    names = state["all_prompt_names"]
    print(f"\nПрофиль {state['profile']} — доступные промпты:")
    for i, name in enumerate(names, 1):
        mark = "•" if (not state["prompt_names"] or name in state["prompt_names"]) else " "
        print(f"  {mark} {i}) {name}")
    current = "все" if not state["prompt_names"] else ", ".join(state["prompt_names"])
    print(f"Текущий выбор: {current}")
    raw = ask("Номера/имена через запятую или 'all'", "all")
    try:
        state["prompt_names"] = parse_prompt_selection(raw, names)
    except ValueError as exc:
        print(f"  ! {exc} Оставлено без изменений.")
        return
    if state["prompt_names"]:
        print(f"  ✓ Выбрано промптов: {len(state['prompt_names'])}.")
    else:
        print("  ✓ Будут запущены все промпты.")


def action_rows(state: dict) -> None:
    total = state["dataset_rows"]
    hint = f" (в датасете {total})" if total is not None else ""
    raw = ask(f"Количество строк или 'all'{hint}", state["sample_size"])
    try:
        state["sample_size"] = normalize_sample_size(raw)
        print(f"  ✓ Строк для оценки: {state['sample_size']}.")
    except ValueError as exc:
        print(f"  ! {exc} Оставлено без изменений.")


def action_dataset(state: dict, env: dict) -> None:
    datasets = find_datasets(env)
    if not datasets:
        print("  ! Датасеты не найдены рядом со скриптом.")
        return
    print("\nДоступные датасеты (сначала новые):")
    for i, path in enumerate(datasets, 1):
        rows = count_rows(path)
        rows_label = f" — {rows} строк" if rows is not None else ""
        marker = "•" if path == state["dataset"] else " "
        print(f"  {marker} {i}) {Path(path).name}{rows_label}")
    raw = ask("Номер датасета", "1")
    if not raw.isdigit() or not (1 <= int(raw) <= len(datasets)):
        print("  ! Неверный номер. Оставлено без изменений.")
        return
    state["dataset"] = datasets[int(raw) - 1]
    state["dataset_rows"] = count_rows(state["dataset"])
    print(f"  ✓ Датасет: {Path(state['dataset']).name}.")


def action_model(state: dict) -> None:
    print("\nМодель перевода — это id модели, а не номер пункта.")
    if state["access_mode"] == "local":
        print("  Где взять id: выполните  curl http://localhost:1234/v1/models")
        print("  (в LM Studio это имя загруженной модели). По умолчанию — .env: LOCAL_MODEL.")
    else:
        print("  Укажите id модели корпоративного API (напр. google/gemma-4-26B-A4B-it,")
        print("  gpt-oss-120b). По умолчанию — .env: SANDBOX_MODEL.")
    raw = ask("ID модели перевода", state["model"])
    if raw:
        state["model"] = raw
        print(f"  ✓ Модель перевода: {state['model']}.")


def action_toggle_judge(state: dict) -> None:
    state["run_judge"] = not state["run_judge"]
    print(f"  ✓ Итоговая оценка judge: {'включена' if state['run_judge'] else 'выключена'}.")


def action_run(state: dict) -> int:
    if not state["dataset"]:
        print("  ! Не выбран датасет.")
        return 1
    command = [
        sys.executable,
        str(SCRIPT_DIR / "run_pipeline.py"),
        "--non-interactive",
        "--access-mode", state["access_mode"],
        "--models", state["model"],
        "--judge-model", state["model"],
        "--prompt-profile", state["profile"],
        "--sample-size", state["sample_size"],
        "--dataset", state["dataset"],
        "--yes",
        "--no-open",
    ]
    if not state["run_judge"]:
        command.append("--skip-metrics")

    child_env = dict(os.environ)
    if state["prompt_names"]:
        child_env["PROMPT_NAMES"] = ",".join(state["prompt_names"])
    else:
        child_env.pop("PROMPT_NAMES", None)

    print("\n" + "=" * 68)
    print("Запуск пайплайна со следующими промптами: "
          + (", ".join(state["prompt_names"]) if state["prompt_names"] else "все"))
    print("=" * 68 + "\n")
    try:
        result = subprocess.run(command, cwd=str(SCRIPT_DIR), env=child_env)
        return result.returncode
    except KeyboardInterrupt:
        print("\nЗапуск прерван пользователем.")
        return 130


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def build_initial_state(env: dict) -> dict:
    access_mode = access_mode_of(env)
    model = default_model(env, access_mode)
    judge_provider = judge_provider_of(env, access_mode)
    datasets = find_datasets(env)
    dataset = datasets[0] if datasets else ""
    profile = (env.get("PROMPT_PROFILE", "legacy") or "legacy").strip().lower()
    if profile not in {"legacy", "current"}:
        profile = "legacy"
    return {
        "access_mode": access_mode,
        "endpoint": endpoint_of(env, access_mode),
        "model": model,
        "judge_provider": judge_provider,
        "judge_model": judge_model_of(env, judge_provider, model),
        "run_judge": True,
        "dataset": dataset,
        "dataset_rows": count_rows(dataset) if dataset else None,
        "profile": profile,
        "all_prompt_names": prompt_names_for(profile),
        "prompt_names": [],  # empty -> all
        "sample_size": normalize_sample_size(env.get("SAMPLE_SIZE", "50")),
    }


def main() -> int:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

    env = read_env_file(ENV_PATH)
    state = build_initial_state(env)

    while True:
        print_config(state, env)
        print_menu(state)
        choice = ask("Выбор", "7")
        if choice in {"0", "q", "exit", "выход"}:
            print("Выход.")
            return 0
        if choice == "1":
            action_profile(state)
        elif choice == "2":
            action_prompts(state)
        elif choice == "3":
            action_rows(state)
        elif choice == "4":
            action_dataset(state, env)
        elif choice == "5":
            action_model(state)
        elif choice == "6":
            action_toggle_judge(state)
        elif choice == "7":
            code = action_run(state)
            print(f"\nПайплайн завершился с кодом {code}.")
            again = ask("Ещё один запуск? (y/n)", "n").lower()
            if again not in {"y", "yes", "д", "да"}:
                return code
        else:
            print("  ! Неизвестный пункт меню.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nПрервано.")
        raise SystemExit(130)
