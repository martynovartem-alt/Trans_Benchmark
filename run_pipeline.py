"""Interactive launcher for the complete corporate LLM pipeline."""

from __future__ import annotations

import argparse
import getpass
import glob
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_GLOB = "translation_test_dataset_*.xlsx"
DEFAULT_METRICS_DOCX = "описание метрик_2.docx"
DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_SAMPLE_SIZE = "50"
DEFAULT_PROMPT_PROFILE = "legacy"
DEFAULT_SPEED_PROFILE = "fast"
MODEL_ALIASES = {
    "gemma": DEFAULT_MODEL,
    "llama": "/models/llama-3.3",
    "gpt": "gpt-oss-120b",
}
REQUIRED_MODULES = ("aiohttp", "numpy", "openpyxl", "pandas", "requests", "tqdm")
PLACEHOLDER_TOKENS = {"", "PASTE_UUID_TOKEN_HERE", "YOUR_TOKEN_HERE"}
UUID_TOKEN_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
PASSTHROUGH_ENV_KEYS = {
    "SANDBOX_BASE_URL",
    "SANDBOX_API_ENDPOINT",
    "SANDBOX_SYSTEM_ID",
    "SANDBOX_VERIFY_SSL",
    "SANDBOX_TIMEOUT_SECONDS",
    "LOCAL_API_ENDPOINT",
    "LOCAL_MODEL",
    "LOCAL_API_KEY",
    "LOCAL_SYSTEM_ID",
    "LOCAL_VERIFY_SSL",
    "LOCAL_TIMEOUT_SECONDS",
    "METRIC_ACCESS_MODE",
    "DEEPSEEK_API_ENDPOINT",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_TIMEOUT_SECONDS",
    "DEEPSEEK_VERIFY_SSL",
    "CORPORATE_AUTH_URL",
    "CORPORATE_OAUTH_API_ENDPOINT",
    "CORPORATE_OAUTH_SYSTEM_ID",
    "CORPORATE_VERIFY_SSL",
    "CORPORATE_TIMEOUT_SECONDS",
    "PROMPT_NAMES",
    "USE_ASYNC",
    "REQUEST_DELAY",
    "REQUEST_TIMEOUT",
    "REQUEST_TIMEOUT_RETRIES",
    "PREFLIGHT_REQUEST_TIMEOUT",
    "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR",
    "ENABLE_QUALITY_EVAL",
    "ENABLE_ERROR_DETECTION",
    "MAX_CONSECUTIVE_TRANSPORT_FAILURES",
    "RATE_LIMIT_MAX_RETRIES",
    "RATE_LIMIT_BACKOFF_BASE",
    "LEGACY_RU_BENCHMARK",
    "USE_SEPARATE_JUDGE",
    "JUDGE_REQUEST_DELAY",
    "JUDGE_RETRY_ON_FAILURE",
}

DEFAULT_OAUTH_AUTH_URL = (
    "https://idp-api-test.alfaintra.net/auth/realms/alfagen-rm/protocol/openid-connect/token"
)
DEFAULT_OAUTH_API_ENDPOINT = (
    "https://agenapit.moscow.alfaintra.net/internal/llm/v1/chat/completions"
)
DEFAULT_SANDBOX_API_ENDPOINT = (
    "https://agenapisandbox.moscow.alfaintra.net/internal/llm/v1/chat/completions"
)
DEFAULT_LOCAL_API_ENDPOINT = "http://localhost:1234/v1/chat/completions"


class PipelineError(RuntimeError):
    """Expected configuration or child-process failure."""


def setup_console() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if os.name == "nt":
        os.system("chcp 65001 >NUL")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass


def read_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def clean_path_input(value: str) -> str:
    return value.strip().strip('"').strip("'")


def normalize_sandbox_token(value: str) -> str:
    token = str(value or "").strip().strip('"').strip("'").strip()
    token = re.sub(r"^Bearer\s+", "", token, flags=re.IGNORECASE).strip()
    if token.startswith("{") and token.endswith("}"):
        token = token[1:-1].strip()
    if not UUID_TOKEN_RE.fullmatch(token):
        raise PipelineError(
            "Токен Sandbox API должен быть UUID вида "
            "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx. Вставьте сам UUID; префикс Bearer необязателен."
        )
    return token


def prompt_yes_no(message: str, default: bool = True) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        answer = input(message + suffix).strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes", "д", "да"}:
            return True
        if answer in {"n", "no", "н", "нет"}:
            return False
        print("Введите y/да или n/нет.")


def resolve_token(env_file: Dict[str, str], non_interactive: bool) -> str:
    saved = (
        os.getenv("SANDBOX_API_KEY")
        or env_file.get("SANDBOX_API_KEY")
        or os.getenv("CORPORATE_API_KEY")
        or env_file.get("CORPORATE_API_KEY")
        or ""
    ).strip()
    if saved in PLACEHOLDER_TOKENS:
        saved = ""

    if non_interactive:
        if not saved:
            raise PipelineError("Не задан SANDBOX_API_KEY для неинтерактивного запуска.")
        return normalize_sandbox_token(saved)

    hint = " (Enter = использовать ключ из .env)" if saved else ""
    entered = getpass.getpass(f"Токен/ключ Sandbox API{hint}: ").strip()
    token = entered or saved
    if token in PLACEHOLDER_TOKENS:
        raise PipelineError("Токен Sandbox API не введён.")
    return normalize_sandbox_token(token)


def choose_access_mode(
    raw_value: Optional[str],
    non_interactive: bool,
    env_file: Optional[Dict[str, str]] = None,
) -> str:
    if raw_value:
        return raw_value
    saved = (
        os.getenv("API_ACCESS_MODE")
        or (env_file or {}).get("API_ACCESS_MODE")
        or ""
    ).strip().lower()
    if saved in {"oauth", "sandbox", "local"}:
        return saved
    if non_interactive:
        return "oauth"

    print("\nСпособ подключения к API:")
    print("  1. AlfaGen OAuth (по умолчанию, рекомендуется для Gemma 4 26B)")
    print("  2. Sandbox API с UUID-токеном")
    print("  3. Локальный сервер OpenAI-совместимый (LM Studio, без авторизации)")
    answer = input("Номер [1]: ").strip().lower()
    if answer in {"", "1", "oauth"}:
        return "oauth"
    if answer in {"2", "sandbox"}:
        return "sandbox"
    if answer in {"3", "local"}:
        return "local"
    raise PipelineError("Неизвестный способ подключения. Выберите 1, 2 или 3.")


def resolve_oauth_credentials(
    env_file: Dict[str, str], non_interactive: bool
) -> tuple[str, str]:
    client_id = (
        os.getenv("CORPORATE_CLIENT_ID")
        or env_file.get("CORPORATE_CLIENT_ID")
        or "translator_api"
    ).strip()
    saved_secret = (
        os.getenv("CORPORATE_CLIENT_SECRET")
        or env_file.get("CORPORATE_CLIENT_SECRET")
        or ""
    ).strip()
    if saved_secret in {"PASTE_CLIENT_SECRET_HERE", "YOUR_CLIENT_SECRET_HERE"}:
        saved_secret = ""

    if non_interactive:
        if not saved_secret:
            raise PipelineError(
                "Не задан CORPORATE_CLIENT_SECRET для неинтерактивного OAuth-запуска."
            )
        return client_id, saved_secret

    entered_id = input(f"OAuth client_id [{client_id}]: ").strip()
    client_id = entered_id or client_id
    hint = " (Enter = использовать значение из .env)" if saved_secret else ""
    entered_secret = getpass.getpass(f"OAuth client_secret{hint}: ").strip()
    client_secret = entered_secret or saved_secret
    if not client_secret:
        raise PipelineError("OAuth client_secret не введён.")
    return client_id, client_secret


def discover_files(patterns: Iterable[str]) -> List[Path]:
    found: Dict[Path, Path] = {}
    for pattern in patterns:
        for raw_path in glob.glob(str(PROJECT_DIR / pattern)):
            path = Path(raw_path).resolve()
            if path.is_file() and not path.name.startswith("~$"):
                found[path] = path
    return sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def choose_file(
    label: str,
    candidates: Sequence[Path],
    explicit_path: Optional[str],
    non_interactive: bool,
    allowed_suffixes: Sequence[str],
) -> Path:
    if explicit_path:
        path = Path(clean_path_input(explicit_path)).expanduser()
        if not path.is_absolute():
            path = PROJECT_DIR / path
        path = path.resolve()
        if not path.is_file():
            raise PipelineError(f"Файл не найден: {path}")
        if path.suffix.lower() not in allowed_suffixes:
            raise PipelineError(f"Для '{label}' требуется файл: {', '.join(allowed_suffixes)}")
        return path

    if non_interactive:
        if not candidates:
            raise PipelineError(f"Не найден файл для параметра: {label}")
        return candidates[0]

    print(f"\n{label}:")
    if candidates:
        for index, path in enumerate(candidates, start=1):
            marker = " (по умолчанию)" if index == 1 else ""
            print(f"  {index}. {path.name}{marker}")
        raw = input("Номер, полный путь или Enter: ").strip()
        if not raw:
            return candidates[0]
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            return candidates[int(raw) - 1]
    else:
        raw = input("Подходящих файлов рядом со скриптом нет. Введите полный путь: ").strip()

    path = Path(clean_path_input(raw)).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    path = path.resolve()
    if not path.is_file():
        raise PipelineError(f"Файл не найден: {path}")
    if path.suffix.lower() not in allowed_suffixes:
        raise PipelineError(f"Для '{label}' требуется файл: {', '.join(allowed_suffixes)}")
    return path


def parse_models(raw_value: str) -> List[str]:
    models: List[str] = []
    for item in (part.strip() for part in raw_value.split(",")):
        if not item:
            continue
        if item.lower() == "all":
            for model in MODEL_ALIASES.values():
                if model not in models:
                    models.append(model)
            continue
        model = MODEL_ALIASES.get(item.lower(), item)
        if model not in models:
            models.append(model)
    if not models:
        raise PipelineError("Не выбрана ни одна модель.")
    return models


def choose_models(
    raw_value: Optional[str],
    non_interactive: bool,
    default_model: str = DEFAULT_MODEL,
) -> List[str]:
    if raw_value:
        return parse_models(raw_value)
    if non_interactive:
        return [default_model]
    print("\nМодель перевода — укажите ID модели (не номер пункта!), можно несколько через запятую.")
    print("  Локальный сервер: id смотрите в  curl http://localhost:1234/v1/models")
    print("  Корпоративный API: напр. google/gemma-4-26B-A4B-it, gpt-oss-120b")
    raw = input(f"Модель [{default_model}]: ").strip()
    return parse_models(raw or default_model)


def choose_prompt_profile(raw_value: Optional[str], non_interactive: bool) -> str:
    if raw_value:
        return raw_value
    if non_interactive:
        return DEFAULT_PROMPT_PROFILE
    print("\nНабор промптов:")
    print("  1. legacy: 7 промптов из прогона предыдущей Gemma (по умолчанию)")
    print("  2. current: 4 новых экспериментальных промпта")
    answer = input("Номер [1]: ").strip().lower()
    if answer in {"", "1", "legacy"}:
        return "legacy"
    if answer in {"2", "current"}:
        return "current"
    raise PipelineError("Неизвестный профиль промптов. Выберите 1 или 2.")


def choose_speed_profile(
    raw_value: Optional[str], access_mode: str, non_interactive: bool
) -> str:
    if access_mode == "sandbox":
        return "sandbox_safe"
    if access_mode == "local":
        return "local"
    if raw_value:
        return raw_value
    if non_interactive:
        return DEFAULT_SPEED_PROFILE
    print("\nСкорость OAuth-прогона:")
    print("  1. fast: до 2 параллельных кейсов, 1 запрос/с (по умолчанию)")
    print("  2. balanced: последовательно, 0.5 запроса/с")
    print("  3. safe: последовательно, 0.2 запроса/с")
    answer = input("Номер [1]: ").strip().lower()
    if answer in {"", "1", "fast"}:
        return "fast"
    if answer in {"2", "balanced"}:
        return "balanced"
    if answer in {"3", "safe"}:
        return "safe"
    raise PipelineError("Неизвестный профиль скорости. Выберите 1, 2 или 3.")


def normalize_sample_size(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"all", "все", "none"}:
        return "all"
    try:
        number = int(normalized)
    except ValueError as exc:
        raise PipelineError("Количество строк должно быть положительным числом или 'all'.") from exc
    if number <= 0:
        raise PipelineError("Количество строк должно быть больше нуля.")
    return str(number)


def choose_sample_size(raw_value: Optional[str], default: str, non_interactive: bool) -> str:
    if raw_value:
        return normalize_sample_size(raw_value)
    if non_interactive:
        return normalize_sample_size(default)
    raw = input(f"Количество строк датасета (число или all) [{default}]: ").strip()
    return normalize_sample_size(raw or default)


def missing_dependencies() -> List[str]:
    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]


def ensure_dependencies(non_interactive: bool) -> None:
    missing = missing_dependencies()
    if not missing:
        return
    print(f"\nНе установлены зависимости: {', '.join(missing)}")
    if non_interactive or not prompt_yes_no("Установить их из requirements.txt?", default=True):
        raise PipelineError("Сначала установите зависимости: python -m pip install -r requirements.txt")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(PROJECT_DIR / "requirements.txt")],
        check=True,
        cwd=PROJECT_DIR,
    )


def print_header() -> None:
    print("=" * 72)
    print("  ПЕРЕВОДНОЙ БЕНЧМАРК | CORPORATE LLM API")
    print("=" * 72)
    print("Ключ используется только во время запуска и не сохраняется в результатах.")


def print_summary(config: Dict[str, object]) -> None:
    sample_label = "все строки" if config["sample_size"] == "all" else config["sample_size"]
    print("\nПараметры запуска")
    print("-" * 72)
    connection = {
        "oauth": "AlfaGen OAuth",
        "sandbox": "Sandbox UUID",
        "local": "Локальный сервер (LM Studio)",
    }.get(config["access_mode"], config["access_mode"])
    print(f"Подключение:       {connection}")
    if config["access_mode"] == "local":
        print(f"Endpoint:          {config['api_endpoint']}")
    if config["access_mode"] == "oauth":
        print(f"OAuth client_id:   {config['oauth_client_id']}")
    print(f"Датасет:          {config['dataset']}")
    print(f"Методология:      {config['metrics_docx']}")
    print(f"Модели перевода:  {', '.join(config['models'])}")
    if config.get("judge_provider") == "deepseek":
        print(f"Модель-оценщик:   {config.get('judge_model_effective')} (DeepSeek API)")
        print(f"Judge endpoint:   {config.get('judge_endpoint')}")
    else:
        print(f"Модель-оценщик:   {config['judge_model']}")
    print(f"Промпты:          {config['prompt_profile']}")
    print(f"Скорость:         {config['speed_profile']}")
    print(f"Строк датасета:   {sample_label}")
    print(f"Итоговая оценка:  {'да' if config['run_metrics'] else 'нет'}")
    inline_label = "полная (медленнее)" if config.get("inline_evaluation") else "только переводы (быстрее)"
    print(f"Первичный этап:   {inline_label}")
    if config["sample_size"] != "all":
        prompt_count = 7 if config.get("prompt_profile") == "legacy" else 4
        rows = int(str(config["sample_size"]))
        model_count = len(config["models"])
        stage_one_calls = rows * prompt_count * model_count
        if config.get("inline_evaluation"):
            stage_one_calls *= 3
        final_calls = rows * prompt_count if config.get("run_metrics") else 0
        print(f"Оценка запросов:  около {stage_one_calls + final_calls} LLM-вызовов")
    print(f"Результаты:       {config['run_dir']}")
    print("-" * 72)


def command_text(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


class UnifiedProgress:
    """One green progress bar spanning both pipeline stages. Worker processes emit
    ``##PROG_TOTAL <n>`` / ``##PROG_TICK`` markers (UNIFIED_PROGRESS=1); this bar
    grows its total as each stage announces its work and advances on every tick."""

    def __init__(self) -> None:
        from tqdm import tqdm  # imported lazily; deps are ensured before this runs

        self.bar = tqdm(
            total=0, desc="Общий прогресс", unit="кейс", colour="green", dynamic_ncols=True,
            bar_format=(
                "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                "[прошло {elapsed} · ETA {remaining} · {rate_fmt}]{postfix}"
            ),
        )
        self.stage_index = 0
        self.stage_total = 0

    def add_total(self, n: int) -> None:
        self.bar.total = (self.bar.total or 0) + n
        self.bar.refresh()

    def update(self, n: int = 1) -> None:
        self.bar.update(n)

    def reserve_stages(self, n: int) -> None:
        """Stages known up-front by the parent (e.g. the final judge stage)."""
        self.stage_total += n

    def add_stages(self, n: int) -> None:
        """Stages announced by a worker (one per translation prompt)."""
        self.stage_total += n

    def next_stage(self, desc: str) -> None:
        self.stage_index += 1
        total = self.stage_total if self.stage_total else "?"
        self.bar.set_postfix_str(f"Этап {self.stage_index}/{total} — {desc}")

    def write(self, text: str) -> None:
        self.bar.write(text)

    def close(self) -> None:
        self.bar.close()


def run_command(
    command: Sequence[str],
    cwd: Path,
    env: Dict[str, str],
    log_path: Path,
    progress: Optional[UnifiedProgress] = None,
) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {command_text(command)}\n")
        log.flush()
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            if progress is not None:
                # Line-oriented: consume progress markers, forward everything else.
                for line in process.stdout:
                    stripped = line.rstrip("\r\n")
                    if stripped == "##PROG_TICK":
                        progress.update(1)
                        continue
                    if stripped.startswith("##PROG_TOTAL"):
                        parts = stripped.split()
                        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                            progress.add_total(int(parts[1]))
                        continue
                    if stripped.startswith("##PROG_STAGES"):
                        parts = stripped.split()
                        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                            progress.add_stages(int(parts[1]))
                        continue
                    if stripped.startswith("##PROG_STAGE "):
                        progress.next_stage(stripped[len("##PROG_STAGE "):])
                        continue
                    progress.write(stripped)
                    log.write(line)
            else:
                while True:
                    chunk = process.stdout.read(1)
                    if not chunk:
                        break
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    log.write(chunk)
        except KeyboardInterrupt as exc:
            process.terminate()
            process.wait(timeout=10)
            log.write("\n[interrupted by user]\n")
            raise PipelineError("Запуск остановлен пользователем.") from exc
        finally:
            process.stdout.close()
        return_code = process.wait()
        log.write(f"\n[exit_code={return_code}]\n")
    if return_code != 0:
        raise PipelineError(f"Команда завершилась с кодом {return_code}: {command[1]}")


def build_child_env(
    token: Optional[str],
    models: Sequence[str],
    judge_model: str,
    dataset: Path,
    sample_size: str,
    env_file: Optional[Dict[str, str]] = None,
    access_mode: str = "sandbox",
    oauth_client_id: str = "",
    oauth_client_secret: str = "",
    prompt_profile: str = DEFAULT_PROMPT_PROFILE,
    speed_profile: str = DEFAULT_SPEED_PROFILE,
    enable_inline_evaluation: bool = True,
) -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("CORPORATE_API_KEY", None)
    env.pop("SANDBOX_API_KEY", None)
    env.pop("CORPORATE_CLIENT_SECRET", None)
    for key, value in (env_file or {}).items():
        if key in PASSTHROUGH_ENV_KEYS:
            env[key] = value
    env.update(
        {
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "API_ACCESS_MODE": access_mode,
            "SANDBOX_MODEL": judge_model,
            "SANDBOX_JUDGE_MODEL": judge_model,
            "CORPORATE_MODEL": judge_model,
            "PROMPT_PROFILE": prompt_profile,
            "INPUT_DATASET": str(dataset),
            "SAMPLE_SIZE": sample_size,
            "ENABLE_QUALITY_EVAL": "true" if enable_inline_evaluation else "false",
            "ENABLE_ERROR_DETECTION": "true" if enable_inline_evaluation else "false",
            "MAX_CONSECUTIVE_TRANSPORT_FAILURES": "2",
        }
    )
    if access_mode == "oauth":
        if not oauth_client_secret:
            raise PipelineError("OAuth client_secret не задан.")
        env.update(
            {
                "CORPORATE_CLIENT_ID": oauth_client_id or "translator_api",
                "CORPORATE_CLIENT_SECRET": oauth_client_secret,
                "CORPORATE_AUTH_URL": env.get("CORPORATE_AUTH_URL", DEFAULT_OAUTH_AUTH_URL),
                "CORPORATE_OAUTH_API_ENDPOINT": env.get(
                    "CORPORATE_OAUTH_API_ENDPOINT", DEFAULT_OAUTH_API_ENDPOINT
                ),
                "CORPORATE_OAUTH_SYSTEM_ID": env.get(
                    "CORPORATE_OAUTH_SYSTEM_ID", "translator_api"
                ),
                "CORPORATE_VERIFY_SSL": env.get("CORPORATE_VERIFY_SSL", "false"),
            }
        )
        speed_settings = {
            "fast": {
                "GLOBAL_RPS": "1.0",
                "ASYNC_BATCH_SIZE": "2",
                "REQUEST_TIMEOUT": "120",
                "REQUEST_TIMEOUT_RETRIES": "0",
                "PREFLIGHT_REQUEST_TIMEOUT": "30",
                "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR": "false",
                "REQUEST_DELAY": "0",
                "JUDGE_REQUEST_DELAY": "0",
                "PIPELINE_METRIC_SLEEP_SECONDS": "0",
                "PIPELINE_METRIC_WORKERS": "2",
                "METRIC_GLOBAL_RPS": "1.0",
                "CORPORATE_TIMEOUT_SECONDS": "120",
                "PIPELINE_METRIC_MAX_RETRIES": "0",
                "PIPELINE_STAGE_RETRIES": "0",
            },
            "balanced": {
                "GLOBAL_RPS": "0.5",
                "ASYNC_BATCH_SIZE": "1",
                "REQUEST_TIMEOUT": "120",
                "REQUEST_TIMEOUT_RETRIES": "0",
                "PREFLIGHT_REQUEST_TIMEOUT": "30",
                "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR": "false",
                "REQUEST_DELAY": "0",
                "JUDGE_REQUEST_DELAY": "0",
                "PIPELINE_METRIC_SLEEP_SECONDS": "0",
                "PIPELINE_METRIC_WORKERS": "1",
                "METRIC_GLOBAL_RPS": "0.5",
                "CORPORATE_TIMEOUT_SECONDS": "120",
                "PIPELINE_METRIC_MAX_RETRIES": "0",
                "PIPELINE_STAGE_RETRIES": "0",
            },
            "safe": {
                "GLOBAL_RPS": "0.2",
                "ASYNC_BATCH_SIZE": "1",
                "REQUEST_TIMEOUT": "180",
                "REQUEST_TIMEOUT_RETRIES": "0",
                "PREFLIGHT_REQUEST_TIMEOUT": "30",
                "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR": "false",
                "REQUEST_DELAY": "0",
                "JUDGE_REQUEST_DELAY": "0",
                "PIPELINE_METRIC_SLEEP_SECONDS": "5",
                "PIPELINE_METRIC_WORKERS": "1",
                "METRIC_GLOBAL_RPS": "0.2",
                "CORPORATE_TIMEOUT_SECONDS": "180",
                "PIPELINE_METRIC_MAX_RETRIES": "0",
                "PIPELINE_STAGE_RETRIES": "0",
            },
        }
        if speed_profile not in speed_settings:
            raise PipelineError(f"Неизвестный OAuth-профиль скорости: {speed_profile}")
        env.update(speed_settings[speed_profile])
    elif access_mode == "local":
        local_timeout = env.get("LOCAL_TIMEOUT_SECONDS", "600")
        env.update(
            {
                "LOCAL_API_ENDPOINT": env.get("LOCAL_API_ENDPOINT", DEFAULT_LOCAL_API_ENDPOINT),
                "LOCAL_API_KEY": env.get("LOCAL_API_KEY", ""),
                "LOCAL_SYSTEM_ID": env.get("LOCAL_SYSTEM_ID", ""),
                "LOCAL_VERIFY_SSL": env.get("LOCAL_VERIFY_SSL", "false"),
                "LOCAL_MODEL": models[0] if len(models) == 1 else env.get("LOCAL_MODEL", judge_model),
                "LOCAL_TIMEOUT_SECONDS": local_timeout,
                # Local server has no external rate limit: keep requests sequential
                # (one local GPU) but remove the artificial throttling delays.
                "GLOBAL_RPS": env.get("GLOBAL_RPS", "1000"),
                "METRIC_GLOBAL_RPS": env.get("METRIC_GLOBAL_RPS", "1000"),
                "ASYNC_BATCH_SIZE": env.get("ASYNC_BATCH_SIZE", "1"),
                "REQUEST_TIMEOUT": local_timeout,
                "REQUEST_TIMEOUT_RETRIES": "0",
                "PREFLIGHT_REQUEST_TIMEOUT": env.get("PREFLIGHT_REQUEST_TIMEOUT", "60"),
                "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR": "false",
                "REQUEST_DELAY": "0",
                "JUDGE_REQUEST_DELAY": "0",
                "PIPELINE_METRIC_SLEEP_SECONDS": "0",
                # Judge stage: parallelize when it runs on a remote API (DeepSeek/OAuth);
                # keep it sequential when the judge is another local model.
                "PIPELINE_METRIC_WORKERS": env.get(
                    "PIPELINE_METRIC_WORKERS",
                    "4" if env.get("METRIC_ACCESS_MODE", "").strip().lower() in {"deepseek", "oauth"} else "1",
                ),
                "CORPORATE_TIMEOUT_SECONDS": local_timeout,
                "PIPELINE_METRIC_MAX_RETRIES": "0",
                "PIPELINE_STAGE_RETRIES": "0",
            }
        )
    else:
        if not token:
            raise PipelineError("Sandbox UUID-токен не задан.")
        env.update(
            {
                "SANDBOX_API_KEY": token,
                "SANDBOX_SYSTEM_ID": env.get("SANDBOX_SYSTEM_ID", "sanduser"),
                "GLOBAL_RPS": "0.2",
                "ASYNC_BATCH_SIZE": "1",
                "REQUEST_TIMEOUT": env.get("SANDBOX_TIMEOUT_SECONDS", "120"),
                "REQUEST_TIMEOUT_RETRIES": "0",
                "PREFLIGHT_REQUEST_TIMEOUT": "30",
                "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR": "false",
                "PIPELINE_METRIC_SLEEP_SECONDS": "5",
                "PIPELINE_METRIC_WORKERS": "1",
                "METRIC_GLOBAL_RPS": "0.2",
                "PIPELINE_METRIC_MAX_RETRIES": "0",
                "PIPELINE_STAGE_RETRIES": "0",
            }
        )
    if "gemma" in judge_model.lower():
        env["SANDBOX_GEMMA_MODEL"] = judge_model
    if "llama" in judge_model.lower():
        env["SANDBOX_LLAMA_MODEL"] = judge_model
    if "gpt" in judge_model.lower():
        env["SANDBOX_GPT_MODEL"] = judge_model
    if len(models) == 1:
        env["SANDBOX_MODEL"] = models[0]
    return env


def save_run_config(config: Dict[str, object], status: str, error: Optional[str] = None) -> None:
    safe_config = {
        "created_at": config["created_at"],
        "status": status,
        "dataset": str(config["dataset"]),
        "metrics_docx": str(config["metrics_docx"]),
        "models": config["models"],
        "judge_model": config["judge_model"],
        "sample_size": config["sample_size"],
        "run_metrics": config["run_metrics"],
        "inline_evaluation": config.get("inline_evaluation", False),
        "prompt_profile": config.get("prompt_profile", DEFAULT_PROMPT_PROFILE),
        "speed_profile": config.get("speed_profile", DEFAULT_SPEED_PROFILE),
        "access_mode": config["access_mode"],
        "api_endpoint": config["api_endpoint"],
        "judge_provider": config.get("judge_provider", config["access_mode"]),
    }
    if config.get("judge_provider") == "deepseek":
        safe_config["judge_model_effective"] = config.get("judge_model_effective")
        safe_config["judge_endpoint"] = config.get("judge_endpoint")
    if config["access_mode"] == "oauth":
        safe_config["oauth_client_id"] = config["oauth_client_id"]
    if error:
        safe_config["error"] = error
    config_path = Path(config["run_dir"]) / "run_config.json"
    config_path.write_text(json.dumps(safe_config, ensure_ascii=False, indent=2), encoding="utf-8")


def execute_pipeline(
    config: Dict[str, object],
    token: Optional[str],
    env_file: Optional[Dict[str, str]] = None,
    oauth_client_secret: str = "",
) -> None:
    run_dir = Path(config["run_dir"])
    log_path = run_dir / "pipeline.log"
    env = build_child_env(
        token,
        config["models"],
        str(config["judge_model"]),
        Path(config["dataset"]),
        str(config["sample_size"]),
        env_file,
        str(config.get("access_mode", "sandbox")),
        str(config.get("oauth_client_id", "")),
        oauth_client_secret,
        str(config.get("prompt_profile", DEFAULT_PROMPT_PROFILE)),
        str(config.get("speed_profile", DEFAULT_SPEED_PROFILE)),
        bool(config.get("inline_evaluation", not config.get("run_metrics", True))),
    )

    total_stages = 2 if config["run_metrics"] else 1
    first_stage_label = (
        "Перевод и первичная оценка"
        if config.get("inline_evaluation")
        else "Перевод без дублирующей первичной LLM-оценки"
    )

    # One green progress bar across both stages. If tqdm is unavailable we fall
    # back to the workers' own per-stage bars (progress stays None).
    try:
        progress: Optional[UnifiedProgress] = UnifiedProgress()
        env["UNIFIED_PROGRESS"] = "1"
        # Reserve the final judge stage so the granular "Этап k/N" total is correct
        # (translation prompts add their own stages once stage 1 starts).
        progress.reserve_stages(1 if config["run_metrics"] else 0)
    except Exception:
        progress = None

    def say(text: str) -> None:
        if progress is not None:
            progress.write(text)
        else:
            print(text)

    try:
        say(f"[Фаза 1/{total_stages}] {first_stage_label}")
        first_command = [
            sys.executable,
            str(PROJECT_DIR / "test-prompts_2.py"),
            "--models",
            *config["models"],
            "--no-model-prompt",
        ]
        run_command(first_command, run_dir, env, log_path, progress)
        reports = sorted(run_dir.glob("translation_test_llm_report_*.xlsx"))
        if not reports:
            raise PipelineError("Первый этап не создал ни одного Excel-отчёта. Проверьте pipeline.log.")

        if config["run_metrics"]:
            say(f"[Фаза 2/{total_stages}] Итоговая оценка по методологии")
            second_command = [
                sys.executable,
                str(PROJECT_DIR / "llm_metric_evaluator.py"),
                "--input-dir",
                str(run_dir),
                "--report-glob",
                "translation_test_llm_report_*.xlsx",
                "--metrics-docx",
                str(config["metrics_docx"]),
                "--cache-file",
                str(run_dir / "llm_metric_cache.jsonl"),
                "--output-xlsx",
                str(run_dir / "llm_metric_judgement.xlsx"),
                "--output-json",
                str(run_dir / "llm_metric_judgement.json"),
                "--sleep-seconds",
                env.get("PIPELINE_METRIC_SLEEP_SECONDS", "5"),
                "--workers",
                env.get("PIPELINE_METRIC_WORKERS", "1"),
                "--max-retries",
                env.get("PIPELINE_METRIC_MAX_RETRIES", "0"),
            ]
            if len(config["models"]) == 1:
                # Show the exact translation model name in the judgement (not inferred).
                second_command += ["--model-name", str(config["models"][0])]
            env["SANDBOX_MODEL"] = str(config["judge_model"])
            env["CORPORATE_MODEL"] = str(config["judge_model"])
            stage_retries = max(int(env.get("PIPELINE_STAGE_RETRIES", "0")), 0)
            for attempt in range(stage_retries + 1):
                try:
                    run_command(second_command, run_dir, env, log_path, progress)
                    break
                except PipelineError:
                    if attempt >= stage_retries:
                        raise
                    say("Итоговая оценка прервалась. Повторяем из сохранённого кэша...")
    finally:
        if progress is not None:
            progress.close()


def open_results_folder(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive corporate LLM pipeline launcher")
    parser.add_argument(
        "--access-mode",
        choices=("oauth", "sandbox", "local"),
        help="Corporate access mode, or 'local' for an OpenAI-compatible server (LM Studio); interactive default is AlfaGen OAuth",
    )
    parser.add_argument("--dataset", help="Path to the input XLSX dataset")
    parser.add_argument("--metrics-docx", help="Path to the metrics methodology DOCX")
    parser.add_argument("--models", help="Comma-separated corporate model IDs or aliases")
    parser.add_argument("--judge-model", help="Corporate model used for the final metric evaluation")
    parser.add_argument(
        "--prompt-profile",
        choices=("legacy", "current"),
        help="legacy reproduces the previous Gemma prompt set; current uses new prompts",
    )
    parser.add_argument(
        "--speed-profile",
        choices=("fast", "balanced", "safe"),
        help="OAuth throughput profile; Sandbox always uses its safe 0.2 RPS limit",
    )
    parser.add_argument("--sample-size", help="Dataset row count or 'all'")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip llm_metric_evaluator.py")
    parser.add_argument(
        "--full-inline-evaluation",
        action="store_true",
        help="Run the two legacy LLM evaluations per translation before the final evaluator",
    )
    parser.add_argument("--results-root", default=str(PROJECT_DIR / "results"), help="Root directory for run results")
    parser.add_argument("--non-interactive", action="store_true", help="Use defaults and environment variables")
    parser.add_argument("--yes", action="store_true", help="Skip the final confirmation")
    parser.add_argument("--no-open", action="store_true", help="Do not offer to open the result directory")
    return parser.parse_args()


def main() -> int:
    setup_console()
    args = parse_args()
    print_header()
    env_file = read_env_file(PROJECT_DIR / ".env")

    try:
        ensure_dependencies(args.non_interactive)
        access_mode = choose_access_mode(args.access_mode, args.non_interactive, env_file)
        token: Optional[str] = None
        oauth_client_id = ""
        oauth_client_secret = ""
        if access_mode == "oauth":
            oauth_client_id, oauth_client_secret = resolve_oauth_credentials(
                env_file, args.non_interactive
            )
        elif access_mode == "local":
            token = None  # local OpenAI-compatible server needs no credentials
        else:
            token = resolve_token(env_file, args.non_interactive)

        dataset_candidates = discover_files([env_file.get("INPUT_DATASET", DEFAULT_DATASET_GLOB), DEFAULT_DATASET_GLOB])
        dataset = choose_file(
            "Входной Excel-датасет",
            dataset_candidates,
            args.dataset,
            args.non_interactive,
            (".xlsx",),
        )
        metrics_candidates = discover_files([DEFAULT_METRICS_DOCX, "*метрик*.docx", "*metric*.docx"])
        metrics_docx = choose_file(
            "DOCX с описанием метрик",
            metrics_candidates,
            args.metrics_docx,
            args.non_interactive,
            (".docx",),
        )
        default_model = DEFAULT_MODEL
        if access_mode == "local":
            default_model = env_file.get("LOCAL_MODEL") or env_file.get("SANDBOX_MODEL") or DEFAULT_MODEL
        models = choose_models(args.models, args.non_interactive, default_model)
        prompt_profile = choose_prompt_profile(args.prompt_profile, args.non_interactive)
        speed_profile = choose_speed_profile(
            args.speed_profile, access_mode, args.non_interactive
        )

        judge_default = models[0]
        if args.judge_model:
            judge_model = parse_models(args.judge_model)[0]
        elif args.non_interactive:
            judge_model = judge_default
        else:
            judge_provider = (env_file.get("METRIC_ACCESS_MODE") or access_mode).strip().lower()
            if judge_provider == "deepseek":
                print(f"\nИтоговую оценку выполняет DeepSeek ({env_file.get('DEEPSEEK_MODEL', 'deepseek-v4-flash')}) —")
                print("  задаётся в .env (METRIC_ACCESS_MODE/DEEPSEEK_MODEL). Ниже — модель для этапа 1.")
            print("\nМодель-оценщик — ID модели (Enter = та же, что и для перевода).")
            judge_raw = input(f"Модель для итоговой оценки [{judge_default}]: ").strip()
            judge_model = parse_models(judge_raw or judge_default)[0]

        sample_default = env_file.get("SAMPLE_SIZE", DEFAULT_SAMPLE_SIZE)
        sample_size = choose_sample_size(args.sample_size, sample_default, args.non_interactive)
        run_metrics = not args.skip_metrics
        if not args.non_interactive and not args.skip_metrics:
            run_metrics = prompt_yes_no("Запустить итоговую оценку по DOCX-методологии?", default=True)
        inline_evaluation = args.full_inline_evaluation or not run_metrics

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_root = Path(args.results_root).expanduser().resolve()
        run_dir = results_root / f"run_{timestamp}"
        config: Dict[str, object] = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": dataset,
            "metrics_docx": metrics_docx,
            "models": models,
            "judge_model": judge_model,
            "prompt_profile": prompt_profile,
            "speed_profile": speed_profile,
            "sample_size": sample_size,
            "run_metrics": run_metrics,
            "inline_evaluation": inline_evaluation,
            "run_dir": run_dir,
            "access_mode": access_mode,
            "oauth_client_id": oauth_client_id,
            "judge_provider": (env_file.get("METRIC_ACCESS_MODE") or access_mode).strip().lower(),
            "judge_endpoint": env_file.get(
                "DEEPSEEK_API_ENDPOINT", "https://api.deepseek.com/v1/chat/completions"
            ),
            "judge_model_effective": env_file.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
            "api_endpoint": (
                env_file.get("CORPORATE_OAUTH_API_ENDPOINT", DEFAULT_OAUTH_API_ENDPOINT)
                if access_mode == "oauth"
                else env_file.get("LOCAL_API_ENDPOINT", DEFAULT_LOCAL_API_ENDPOINT)
                if access_mode == "local"
                else env_file.get("SANDBOX_API_ENDPOINT", DEFAULT_SANDBOX_API_ENDPOINT)
            ),
        }
        print_summary(config)
        if not args.yes and not args.non_interactive and not prompt_yes_no("Начать запуск?", default=True):
            print("Запуск отменён.")
            return 0

        run_dir.mkdir(parents=True, exist_ok=False)
        save_run_config(config, "running")
        execute_pipeline(config, token, env_file, oauth_client_secret)
        save_run_config(config, "completed")

        print("\n" + "=" * 72)
        print("ПАЙПЛАЙН ЗАВЕРШЁН УСПЕШНО")
        print(f"Результаты: {run_dir}")
        print(f"Журнал:    {run_dir / 'pipeline.log'}")
        print("=" * 72)
        if not args.no_open and not args.non_interactive and prompt_yes_no("Открыть папку результатов?", default=True):
            open_results_folder(run_dir)
        return 0
    except (PipelineError, subprocess.CalledProcessError, OSError) as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        config_obj = locals().get("config")
        if isinstance(config_obj, dict) and Path(config_obj["run_dir"]).exists():
            save_run_config(config_obj, "failed", str(exc))
            print(f"Диагностика: {Path(config_obj['run_dir']) / 'pipeline.log'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
