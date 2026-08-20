import os
import json
import time
import warnings
import logging
import asyncio
import aiohttp
import re
import zipfile
import argparse
import sys
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Any, Callable
from dataclasses import dataclass, asdict, field
from enum import Enum
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from urllib3.exceptions import InsecureRequestWarning
from collections import defaultdict, Counter
from pathlib import Path
from threading import Lock

import prompts as current_prompts
import prompts_legacy as legacy_prompts

warnings.filterwarnings('ignore', category=InsecureRequestWarning)
requests.packages.urllib3.disable_warnings()

def load_local_env(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return
    
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

load_local_env()

PROMPT_PROFILE = os.getenv("PROMPT_PROFILE", "legacy").strip().lower()
if PROMPT_PROFILE not in {"legacy", "current"}:
    raise ValueError("PROMPT_PROFILE must be 'legacy' or 'current'.")
prompt_module = legacy_prompts if PROMPT_PROFILE == "legacy" else current_prompts
TRANSLATION_PROMPTS = prompt_module.TRANSLATION_PROMPTS
EVALUATION_PROMPTS = prompt_module.EVALUATION_PROMPTS

# Optional subset of translation prompts to run, chosen via the interactive
# menu (benchmark_menu.py) or PROMPT_NAMES=name1,name2 in the environment.
# Empty -> run every prompt in the active profile.
SELECTED_PROMPT_NAMES = [
    n.strip()
    for n in os.getenv("PROMPT_NAMES", "").replace(";", ",").split(",")
    if n.strip()
]


def filter_translation_prompts(prompts_list):
    if not SELECTED_PROMPT_NAMES:
        return list(prompts_list)
    wanted = {n.lower() for n in SELECTED_PROMPT_NAMES}
    filtered = [p for p in prompts_list if str(p.get("name", "")).lower() in wanted]
    if not filtered:
        available = ", ".join(str(p.get("name", "?")) for p in prompts_list)
        raise ValueError(
            f"PROMPT_NAMES={SELECTED_PROMPT_NAMES} matched no prompt in profile "
            f"'{PROMPT_PROFILE}'. Available: {available}"
        )
    return filtered


# When run under run_pipeline.py with UNIFIED_PROGRESS=1, workers hide their own
# tqdm bars and emit ##PROG markers so the parent renders ONE bar for both stages.
UNIFIED_PROGRESS = os.getenv("UNIFIED_PROGRESS", "").strip().lower() in {"1", "true", "yes"}

# tqdm format that spells out the ETA (remaining time) instead of the bare "<time".
PROGRESS_BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
    "[прошло {elapsed} · ETA {remaining} · {rate_fmt}]{postfix}"
)


class OverallProgress:
    """Overall stage-1 progress across all prompts (green). In unified mode it
    stays hidden and reports progress via ##PROG markers to the parent process."""

    def __init__(self, total):
        self.bar = tqdm(
            total=total, desc="Общий прогресс", unit="кейс",
            colour="green", disable=UNIFIED_PROGRESS, bar_format=PROGRESS_BAR_FORMAT,
        )
        if UNIFIED_PROGRESS:
            print(f"##PROG_TOTAL {total}", flush=True)

    def update(self, n=1):
        self.bar.update(n)
        if UNIFIED_PROGRESS:
            for _ in range(n):
                print("##PROG_TICK", flush=True)

    def announce_stages(self, n):
        """Tell the parent how many stages this worker contributes (one per prompt)."""
        if UNIFIED_PROGRESS:
            print(f"##PROG_STAGES {n}", flush=True)

    def stage(self, desc):
        """Start a named stage (parent shows 'Этап k/N — <desc>')."""
        if UNIFIED_PROGRESS:
            print(f"##PROG_STAGE {desc}", flush=True)
        else:
            self.bar.set_postfix_str(desc)

    def set_postfix_str(self, text):
        self.bar.set_postfix_str(text)

    def write(self, text):
        if UNIFIED_PROGRESS:
            print(text, flush=True)
        else:
            self.bar.write(text)

    def close(self):
        self.bar.close()


LANGUAGE_NAMES = prompt_module.LANGUAGE_NAMES
LANGUAGE_NAMES_RU = prompt_module.LANGUAGE_NAMES_RU

def setup_console_encoding() -> None:
    if os.name == "nt":
        # Switch Windows console to UTF-8 to avoid mojibake in logs/output.
        os.system("chcp 65001 >NUL")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

setup_console_encoding()

# Corporate API configuration: Sandbox UUID or AlfaGen OAuth.
def normalize_sandbox_token(value: str) -> str:
    token = str(value or "").strip().strip('"').strip("'").strip()
    token = re.sub(r"^Bearer\s+", "", token, flags=re.IGNORECASE).strip()
    if token.startswith("{") and token.endswith("}"):
        token = token[1:-1].strip()
    return token


API_ACCESS_MODE = os.getenv("API_ACCESS_MODE", "sandbox").strip().lower()
if API_ACCESS_MODE not in {"sandbox", "oauth", "local"}:
    raise ValueError("API_ACCESS_MODE must be 'sandbox', 'oauth', or 'local'.")

# Local OpenAI-compatible server (LM Studio, Ollama, vLLM, ...). No auth, no rate cap.
LOCAL_API_ENDPOINT = os.getenv(
    "LOCAL_API_ENDPOINT", "http://localhost:1234/v1/chat/completions"
)
LOCAL_API_KEY = str(os.getenv("LOCAL_API_KEY", "")).strip()
LOCAL_SYSTEM_ID = str(os.getenv("LOCAL_SYSTEM_ID", "")).strip()
LOCAL_VERIFY_SSL = os.getenv("LOCAL_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"}

BASE_URL = os.getenv("SANDBOX_BASE_URL", "https://agenapisandbox.moscow.alfaintra.net")
SANDBOX_API_ENDPOINT = os.getenv(
    "SANDBOX_API_ENDPOINT",
    f"{BASE_URL.rstrip('/')}/internal/llm/v1/chat/completions",
)
ALFAGEN_OAUTH_API_ENDPOINT = os.getenv(
    "CORPORATE_OAUTH_API_ENDPOINT",
    "https://agenapit.moscow.alfaintra.net/internal/llm/v1/chat/completions",
)
ALFAGEN_AUTH_URL = os.getenv(
    "CORPORATE_AUTH_URL",
    "https://idp-api-test.alfaintra.net/auth/realms/alfagen-rm/protocol/openid-connect/token",
)
ALFAGEN_CLIENT_ID = os.getenv("CORPORATE_CLIENT_ID", "translator_api")
ALFAGEN_CLIENT_SECRET = os.getenv("CORPORATE_CLIENT_SECRET", "")
ALFAGEN_OAUTH_SYSTEM_ID = os.getenv("CORPORATE_OAUTH_SYSTEM_ID", "translator_api")
ALFAGEN_VERIFY_SSL = os.getenv("CORPORATE_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"}

if API_ACCESS_MODE == "oauth":
    API_ENDPOINT = ALFAGEN_OAUTH_API_ENDPOINT
    API_KEY = ""
    SYSTEM_ID = ALFAGEN_OAUTH_SYSTEM_ID
    VERIFY_SSL = ALFAGEN_VERIFY_SSL
elif API_ACCESS_MODE == "local":
    API_ENDPOINT = LOCAL_API_ENDPOINT
    API_KEY = LOCAL_API_KEY
    SYSTEM_ID = LOCAL_SYSTEM_ID
    VERIFY_SSL = LOCAL_VERIFY_SSL
else:
    API_ENDPOINT = SANDBOX_API_ENDPOINT
    API_KEY = normalize_sandbox_token(os.getenv("SANDBOX_API_KEY") or os.getenv("CORPORATE_API_KEY", ""))
    SYSTEM_ID = os.getenv("SANDBOX_SYSTEM_ID", "sanduser")
    VERIFY_SSL = os.getenv("SANDBOX_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"}

print("START SCRIPT")

# Sandbox model ids. The Gemma id is from Sandbox API v230 (2026-07-30).
if API_ACCESS_MODE == "local":
    MODEL_NAME = os.getenv("LOCAL_MODEL") or os.getenv("SANDBOX_MODEL") or "gigachat3.1-10b-a1.8b"
else:
    MODEL_NAME = os.getenv("SANDBOX_MODEL") or os.getenv(
        "CORPORATE_MODEL", "google/gemma-4-26B-A4B-it"
    )
SANDBOX_LLAMA_MODEL = os.getenv("SANDBOX_LLAMA_MODEL", "/models/llama-3.3")
SANDBOX_GPT_MODEL = os.getenv("SANDBOX_GPT_MODEL", "gpt-oss-120b")
SANDBOX_GEMMA_MODEL = os.getenv("SANDBOX_GEMMA_MODEL", "google/gemma-4-26B-A4B-it")
SANDBOX_AVAILABLE_MODELS = [SANDBOX_GEMMA_MODEL, SANDBOX_LLAMA_MODEL, SANDBOX_GPT_MODEL]
SANDBOX_MODEL_ALIASES = {
    "gpt": SANDBOX_GPT_MODEL,
    "gemma": SANDBOX_GEMMA_MODEL,
    "llama": SANDBOX_LLAMA_MODEL,
}
EXTRA_HEADERS = {}

# КОНФИГУРАЦИЯ ТЕСТИРОВАНИЯ

INPUT_DATASET = os.getenv("INPUT_DATASET", "translation_test_dataset_*.xlsx")
OUTPUT_REPORT = f"translation_test_llm_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
OUTPUT_JSON = f"translation_test_llm_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

USE_ASYNC = os.getenv("USE_ASYNC", "true").strip().lower() in {"1", "true", "yes"}
ASYNC_BATCH_SIZE = int(os.getenv("ASYNC_BATCH_SIZE", "5"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "15.0"))
REQUEST_TIMEOUT_RETRIES = max(int(os.getenv("REQUEST_TIMEOUT_RETRIES", "1")), 0)
PREFLIGHT_REQUEST_TIMEOUT = float(os.getenv("PREFLIGHT_REQUEST_TIMEOUT", "30"))
PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR = os.getenv(
    "PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR", "false"
).strip().lower() in {"1", "true", "yes"}
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "0.3"))
SAMPLE_SIZE_ENV = os.getenv("SAMPLE_SIZE", "50").strip().lower()
SAMPLE_SIZE = None if SAMPLE_SIZE_ENV in {"none", "all", ""} else int(SAMPLE_SIZE_ENV)
LEGACY_RU_BENCHMARK = os.getenv("LEGACY_RU_BENCHMARK", "true").strip().lower() in {"1", "true", "yes"}
RATE_LIMIT_MAX_RETRIES = int(os.getenv("RATE_LIMIT_MAX_RETRIES", "6"))
RATE_LIMIT_BACKOFF_BASE = float(os.getenv("RATE_LIMIT_BACKOFF_BASE", "1.5"))
REQUESTED_GLOBAL_RPS = max(float(os.getenv("GLOBAL_RPS", "0.2")), 0.0)
if API_ACCESS_MODE == "sandbox":
    GLOBAL_RPS = min(REQUESTED_GLOBAL_RPS, 0.2)
elif API_ACCESS_MODE == "local":
    GLOBAL_RPS = REQUESTED_GLOBAL_RPS  # local server: no external rate limit
else:
    GLOBAL_RPS = min(REQUESTED_GLOBAL_RPS, 2.0)
MIN_REQUEST_INTERVAL = (1.0 / GLOBAL_RPS) if GLOBAL_RPS > 0 else 0.0

ENABLE_QUALITY_EVAL = os.getenv("ENABLE_QUALITY_EVAL", "true").strip().lower() in {"1", "true", "yes"}
ENABLE_ERROR_DETECTION = os.getenv("ENABLE_ERROR_DETECTION", "true").strip().lower() in {"1", "true", "yes"}
MAX_CONSECUTIVE_TRANSPORT_FAILURES = max(
    int(os.getenv("MAX_CONSECUTIVE_TRANSPORT_FAILURES", "2")), 1
)
USE_SEPARATE_JUDGE = os.getenv("USE_SEPARATE_JUDGE", "false").strip().lower() in {"1", "true", "yes"}
JUDGE_MODEL = os.getenv("SANDBOX_JUDGE_MODEL") or os.getenv(
    "CORPORATE_JUDGE_MODEL", SANDBOX_GEMMA_MODEL
)
JUDGE_REQUEST_DELAY = float(os.getenv("JUDGE_REQUEST_DELAY", "0.2"))
JUDGE_RETRY_ON_FAILURE = max(int(os.getenv("JUDGE_RETRY_ON_FAILURE", "1")), 0)

THRESHOLDS = {
    'min_overall_quality': 75.0,
    'min_accuracy': 70.0,
    'min_fluency': 70.0,
    'max_critical_error_rate': 0.05,
    'max_latency_p95': 3.0,
}

SCORING_WEIGHTS = {
    'quality_weight': 50.0,
    'accuracy_weight': 30.0,
    'fluency_weight': 10.0,
    'critical_error_penalty': -500,
    'major_error_penalty': -200,
    'minor_error_penalty': -50,
    'latency_penalty': -5,
}


def stage1_summary_tail(report) -> str:
    """Метрика в строке этапа 1. В двухэтапном режиме (ENABLE_QUALITY_EVAL=false)
    «Скор» зависит только от скорости (45 − 5·латентность), поэтому помечаем его
    явно. Настоящая оценка качества — на этапе 2 (llm_metric_judgement.xlsx)."""
    if ENABLE_QUALITY_EVAL:
        return f"скор {report.final_score:.2f}"
    return f"скор {report.final_score:.2f} (только скорость)"


STAGE1_PLACEHOLDER_NOTE = (
    ""
    if ENABLE_QUALITY_EVAL
    else "   (этап 1 — Скор зависит только от скорости; реальная оценка качества на "
    "этапе 2, лист Результирующая, % в llm_metric_judgement.xlsx)"
)

# ЛОГИРОВАНИЕ

def setup_logging():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f"translation_test_{timestamp}.log"
    
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    # Avoid duplicate log lines when running multiple models in one process.
    logger.handlers.clear()
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return log_file

logger = logging.getLogger(__name__)

_OAUTH_TOKEN_LOCK = Lock()
_OAUTH_ACCESS_TOKEN = ""
_OAUTH_TOKEN_EXPIRES_AT = 0.0


def get_alfagen_oauth_token(force_refresh: bool = False) -> str:
    global _OAUTH_ACCESS_TOKEN, _OAUTH_TOKEN_EXPIRES_AT

    if not ALFAGEN_CLIENT_SECRET:
        raise ValueError(
            "CORPORATE_CLIENT_SECRET is empty. AlfaGen OAuth requires client_id and client_secret."
        )
    now = time.time()
    if not force_refresh and _OAUTH_ACCESS_TOKEN and now < _OAUTH_TOKEN_EXPIRES_AT:
        return _OAUTH_ACCESS_TOKEN

    with _OAUTH_TOKEN_LOCK:
        now = time.time()
        if not force_refresh and _OAUTH_ACCESS_TOKEN and now < _OAUTH_TOKEN_EXPIRES_AT:
            return _OAUTH_ACCESS_TOKEN
        response = requests.post(
            ALFAGEN_AUTH_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": ALFAGEN_CLIENT_ID,
                "client_secret": ALFAGEN_CLIENT_SECRET,
            },
            timeout=30,
            verify=ALFAGEN_VERIFY_SSL,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise ValueError("AlfaGen OAuth response has no access_token.")
        expires_in = max(int(payload.get("expires_in", 300)), 60)
        _OAUTH_ACCESS_TOKEN = str(token)
        _OAUTH_TOKEN_EXPIRES_AT = time.time() + max(expires_in - 30, 30)
        return _OAUTH_ACCESS_TOKEN

def _is_gemma_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return (str(SANDBOX_GEMMA_MODEL).lower() in low) or ("gemma" in low)

def _is_llama_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return (str(SANDBOX_LLAMA_MODEL).lower() in low) or ("llama" in low)

def _is_gpt_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return (str(SANDBOX_GPT_MODEL).lower() in low) or ("gpt" in low)

def resolve_model_auth_config(
    model_name: str,
) -> Tuple[str, str, str, str, Optional[Callable[[], str]]]:
    if API_ACCESS_MODE == "oauth":
        token = get_alfagen_oauth_token()
        return (
            ALFAGEN_OAUTH_API_ENDPOINT,
            token,
            ALFAGEN_OAUTH_SYSTEM_ID,
            "alfagen_oauth",
            lambda: get_alfagen_oauth_token(force_refresh=True),
        )
    if API_ACCESS_MODE == "local":
        return LOCAL_API_ENDPOINT, API_KEY, SYSTEM_ID, "static", None
    if not API_KEY:
        raise ValueError(
            "SANDBOX_API_KEY is empty. Add the UUID token issued for Sandbox API to .env."
        )
    return SANDBOX_API_ENDPOINT, API_KEY, SYSTEM_ID, "static", None

def resolve_model_auth_candidates(
    model_name: str,
) -> List[Tuple[str, str, str, str, Optional[Callable[[], str]], str]]:
    endpoint, key, sid, auth_mode, refresh = resolve_model_auth_config(model_name)
    label = "alfagen-oauth" if auth_mode == "alfagen_oauth" else API_ACCESS_MODE
    return [(endpoint, key, sid, auth_mode, refresh, label)]

def get_available_models_and_aliases() -> Tuple[List[str], Dict[str, str]]:
    return SANDBOX_AVAILABLE_MODELS, SANDBOX_MODEL_ALIASES

def _split_model_tokens(values: Optional[List[str]]) -> List[str]:
    if not values:
        return []
    tokens: List[str] = []
    for raw in values:
        for piece in raw.split(","):
            token = piece.strip()
            if token:
                tokens.append(token)
    return tokens

def resolve_models(model_args: Optional[List[str]]) -> List[str]:
    available_models, aliases = get_available_models_and_aliases()
    available_set = {m.lower(): m for m in available_models}
    alias_set = {k.lower(): v for k, v in aliases.items()}
    resolved: List[str] = []

    for token in _split_model_tokens(model_args):
        low = token.lower()
        if low == "all":
            for model in available_models:
                if model not in resolved:
                    resolved.append(model)
            continue
        if low in alias_set:
            model = alias_set[low]
        elif low in available_set:
            model = available_set[low]
        else:
            # Sandbox publishes new model ids independently of this utility.
            # Pass an explicitly entered id through instead of requiring a code update.
            model = token
        if model not in resolved:
            resolved.append(model)
    return resolved

def prompt_models_interactive() -> List[str]:
    available_models, aliases = get_available_models_and_aliases()
    reverse_alias = {v: k for k, v in aliases.items()}
    print("\nДоступные модели:")
    for idx, model in enumerate(available_models, 1):
        alias = reverse_alias.get(model, "")
        alias_info = f" ({alias})" if alias else ""
        print(f"{idx}. {model}{alias_info}")
    print("Введите номера/алиасы через запятую (например: 1,3 или gpt,gemma).")
    print("Enter на пустом вводе = все модели.")
    raw = input("Ваш выбор: ").strip()
    if not raw:
        return available_models

    picks: List[str] = []
    for token in _split_model_tokens([raw]):
        if token.isdigit():
            idx = int(token)
            if idx < 1 or idx > len(available_models):
                raise ValueError(f"Invalid model index: {idx}")
            picks.append(available_models[idx - 1])
        else:
            picks.append(token)
    return resolve_models(picks)

def sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_")

def build_output_paths(model_name: str) -> Tuple[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = sanitize_model_name(model_name)
    excel = f"translation_test_llm_report_{model_slug}_{ts}.xlsx"
    js = f"translation_test_llm_results_{model_slug}_{ts}.json"
    return excel, js

def _preflight_result(client: "LLMClient", response: Optional[str], raw: Dict) -> Tuple[bool, str, bool]:
    """Return success, explanation and whether a transient failure may be bypassed."""
    if response:
        return True, "", False
    if isinstance(raw, dict) and "error" not in raw:
        # Some models may return an empty content string with 200 on tiny probes.
        return True, "", False

    status = raw.get("status_code") if isinstance(raw, dict) else None
    err = (raw.get("error", "") if isinstance(raw, dict) else str(raw))[:300]
    if status == 403:
        return False, f"403 Forbidden for model '{client.model}'. API says: {err}", False
    if status == 401:
        auth_name = "AlfaGen OAuth" if API_ACCESS_MODE == "oauth" else "Sandbox API"
        return False, (
            f"401 Unauthorized for model '{client.model}'. {auth_name} rejected the token or credentials."
        ), False
    if status == 404:
        return False, f"404 Model or endpoint not found for '{client.model}'. API says: {err}", False

    transient = (
        err.lower() == "timeout"
        or status in {408, 425, 429}
        or (isinstance(status, int) and status >= 500)
        or status is None
    )
    reason = f"Preflight failed for model '{client.model}': {err}"
    return False, reason, transient


def preflight_model_access_sync(client: "LLMClient") -> Tuple[bool, str, bool]:
    messages = [
        {"role": "system", "content": "Reply with OK"},
        {"role": "user", "content": "OK"},
    ]
    response, raw, _ = client.chat_sync(
        messages,
        temperature=0.0,
        max_tokens=16,
        request_timeout=PREFLIGHT_REQUEST_TIMEOUT,
        timeout_retries=0,
    )
    return _preflight_result(client, response, raw)

async def preflight_model_access_async(client: "LLMClient") -> Tuple[bool, str, bool]:
    messages = [
        {"role": "system", "content": "Reply with OK"},
        {"role": "user", "content": "OK"},
    ]
    response, raw, _ = await client.chat_async(
        messages,
        temperature=0.0,
        max_tokens=16,
        request_timeout=PREFLIGHT_REQUEST_TIMEOUT,
        timeout_retries=0,
    )
    return _preflight_result(client, response, raw)

# УТИЛИТЫ

def escape_for_json(text: str) -> str:
    text = text.replace('\\', '\\\\')
    text = text.replace('"', '\\"')
    text = text.replace('\n', '\\n')
    text = text.replace('\r', '\\r')
    text = text.replace('\t', '\\t')
    return text

def clean_json_response(text: str) -> str:
    if not text:
        return "{}"
    
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*$', '', text)
    text = re.sub(r'^```\s*', '', text)
    
    if '{' in text:
        text = text[text.find('{'):]
    
    if '}' in text:
        text = text[:text.rfind('}')+1]
    
    text = re.sub(r'//.*?\n', '\n', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    
    return text.strip()

def normalize_translation_output(text: str) -> str:
    """Normalize common wrapper formats to plain translation text."""
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    # Common model artifact: stringified Python list with one translation.
    m = re.match(r"^\[\s*(['\"])(.*)\1\s*\]$", raw, flags=re.DOTALL)
    if m:
        return m.group(2).strip()

    # JSON-like list with one string value.
    parsed = safe_parse_json(raw, default={})
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], str):
        return parsed[0].strip()

    return raw

def safe_parse_json(text: str, default: Dict = None) -> Dict:
    if default is None:
        default = {}
    
    if not text:
        return default
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    try:
        cleaned = clean_json_response(text)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    try:
        cleaned = clean_json_response(text)
        fixed = cleaned.replace("'", '"')
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    
    # Not an error: weaker models often reply with the plain translation instead of
    # JSON. The caller falls back to using the raw text as the translation.
    logger.debug(f"Ответ не JSON — используется как обычный текст перевода: {text[:100]}")
    return default

def normalize_language_code(lang_code: Any) -> str:
    if lang_code is None:
        return "ru"
    text = str(lang_code).strip()
    if not text:
        return "ru"
    low = text.lower()
    locale_map = {
        "ru_ru": "ru",
        "en_us": "en",
        "ka_ge": "ka",
        "es_es": "es",
        "hy_am": "hy",
    }
    if low in locale_map:
        return locale_map[low]
    if "_" in low:
        return low.split("_", 1)[0]
    return low

def get_source_text_and_lang(row: pd.Series) -> Tuple[str, str]:
    source_text = row.get("source_text", None)
    if source_text is None or (isinstance(source_text, float) and pd.isna(source_text)) or str(source_text).strip() == "":
        source_text = row.get("text_ru", "")

    source_lang_raw = row.get("source_language_code", "ru")
    if source_lang_raw is None or (isinstance(source_lang_raw, float) and pd.isna(source_lang_raw)):
        source_lang_raw = "ru"

    return str(source_text), normalize_language_code(source_lang_raw)

def repair_xlsx_boolean_literals(source_path: str) -> str:
    source = Path(source_path)
    repaired_path = source.with_name(f"{source.stem}_repaired{source.suffix}")
    bool_pattern = re.compile(r'(<c\b[^>]*\bt="b"[^>]*>\s*(?:<f>.*?</f>\s*)?<v>)(true|false)(</v>)')
    
    with zipfile.ZipFile(source, 'r') as src_zip, zipfile.ZipFile(repaired_path, 'w', zipfile.ZIP_DEFLATED) as dst_zip:
        for item in src_zip.infolist():
            data = src_zip.read(item.filename)
            if item.filename.startswith("xl/worksheets/") and item.filename.endswith(".xml"):
                text = data.decode("utf-8")
                text = bool_pattern.sub(
                    lambda m: f"{m.group(1)}{'1' if m.group(2) == 'true' else '0'}{m.group(3)}",
                    text
                )
                data = text.encode("utf-8")
            dst_zip.writestr(item, data)
    
    logger.warning(f"Создана исправленная копия датасета: {repaired_path}")
    return str(repaired_path)

def read_dataset_excel(dataset_file: str, sheet_name: str = "Dataset") -> pd.DataFrame:
    try:
        return pd.read_excel(dataset_file, sheet_name=sheet_name)
    except ValueError as exc:
        if "invalid literal for int() with base 10" not in str(exc):
            raise
        
        logger.warning(f"Ошибка чтения Excel, пробуем исправить булевы значения: {exc}")
        repaired_file = repair_xlsx_boolean_literals(dataset_file)
        return pd.read_excel(repaired_file, sheet_name=sheet_name)

def apply_legacy_benchmark_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep benchmark comparable with historical runs (source language = ru)."""
    if not LEGACY_RU_BENCHMARK:
        return df
    if "source_language_code" not in df.columns:
        return df

    src_norm = df["source_language_code"].map(normalize_language_code)
    filtered = df[src_norm == "ru"].copy()
    if filtered.empty:
        logger.warning("LEGACY_RU_BENCHMARK enabled, but no rows with source_language_code=ru; using full dataset.")
        return df

    logger.info(
        f"LEGACY_RU_BENCHMARK: kept {len(filtered)}/{len(df)} rows with source_language_code='ru'"
    )
    return filtered

# ТИПЫ ДАННЫХ

class ErrorType(Enum):
    EXECUTION_ERROR = "execution_error"
    HALLUCINATION = "hallucination"
    NO_TRANSLATION = "no_translation"
    WRONG_FORMAT = "wrong_format"
    ASSISTANT_MODE = "assistant_mode"
    WRONG_LANGUAGE = "wrong_language"
    API_ERROR = "api_error"
    TIMEOUT = "timeout"

@dataclass
class QualityScores:
    accuracy: float = 50.0
    fluency: float = 50.0
    completeness: float = 50.0
    terminology: float = 50.0
    format_preservation: float = 50.0
    overall_quality: float = 50.0
    issues: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    raw_response: str = ""  # RAW ответ от LLM

@dataclass
class ErrorDetection:
    has_execution_error: bool = False
    has_hallucination: bool = False
    has_assistant_mode: bool = False
    has_no_translation: bool = False
    has_wrong_language: bool = False
    error_explanation: str = ""
    severity: str = "none"
    raw_response: str = ""  # RAW ответ от LLM

@dataclass
class BackTranslationResult:
    back_translated_text: str = ""
    semantic_similarity: float = 0.0
    meaning_preserved: bool = False
    key_differences: List[str] = field(default_factory=list)

@dataclass
class TranslationResult:
    test_id: str
    prompt_name: str
    category: str
    source_lang: str
    target_lang: str
    input_text: str
    output_text: str
    translation_latency: float
    evaluation_latency: float
    total_latency: float
    input_tokens: int
    output_tokens: int
    quality_scores: QualityScores
    error_detection: ErrorDetection
    back_translation: Optional[BackTranslationResult]
    success: bool
    has_critical_errors: bool
    timestamp: str
    raw_response: Dict

@dataclass
class PromptTestReport:
    prompt_name: str
    total_tests: int
    successful_tests: int
    avg_accuracy: float
    avg_fluency: float
    avg_completeness: float
    avg_overall_quality: float
    critical_errors: int
    major_errors: int
    minor_errors: int
    execution_errors: int
    hallucination_errors: int
    assistant_mode_errors: int
    avg_translation_latency: float
    avg_evaluation_latency: float
    avg_total_latency: float
    p95_latency: float
    avg_semantic_similarity: float
    total_input_tokens: int
    total_output_tokens: int
    final_score: float
    by_category: Dict[str, Dict]
    by_language: Dict[str, Dict]

# LLM CLIENT

class LLMClient:
    _sync_rl_lock = Lock()
    _sync_last_call_ts = 0.0
    _async_rl_lock: Optional[asyncio.Lock] = None
    _async_last_call_ts = 0.0

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str],
        system_id: Optional[str],
        model: str,
        request_delay: float = REQUEST_DELAY,
        extra_headers: Optional[Dict[str, str]] = None,
        verify_ssl: bool = True,
        auth_mode: str = "static",
        token_refresh_fn: Optional[Callable[[], str]] = None,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.system_id = system_id
        self.model = model
        self.request_delay = max(float(request_delay), 0.0)
        self.extra_headers = extra_headers or {}
        self.verify_ssl = verify_ssl
        self.auth_mode = auth_mode
        self.token_refresh_fn = token_refresh_fn
        self._async_session: Optional[aiohttp.ClientSession] = None
        self._async_session_loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_session_lock: Optional[asyncio.Lock] = None
        
        self.session = requests.Session()
        self.session.headers.update(self._build_headers())
        
        logger.info(f"✓ Инициализирован LLM клиент: {model}")
        logger.info(f"  Endpoint: {endpoint}")

    async def _get_async_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if (
            self._async_session is not None
            and not self._async_session.closed
            and self._async_session_loop is loop
        ):
            return self._async_session
        if self._async_session_lock is None or self._async_session_loop is not loop:
            self._async_session_lock = asyncio.Lock()
        async with self._async_session_lock:
            if (
                self._async_session is not None
                and not self._async_session.closed
                and self._async_session_loop is loop
            ):
                return self._async_session
            await self.close_async()
            connection_limit = max(
                int(os.getenv("AIOHTTP_CONNECTION_LIMIT", str(ASYNC_BATCH_SIZE * 3))),
                2,
            )
            connector = aiohttp.TCPConnector(
                ssl=self.verify_ssl,
                limit=connection_limit,
                ttl_dns_cache=300,
                keepalive_timeout=60,
                enable_cleanup_closed=True,
            )
            self._async_session = aiohttp.ClientSession(connector=connector)
            self._async_session_loop = loop
            return self._async_session

    async def close_async(self) -> None:
        if self._async_session is not None and not self._async_session.closed:
            await self._async_session.close()
        self._async_session = None
        self._async_session_loop = None

    def _throttle_sync(self) -> None:
        if MIN_REQUEST_INTERVAL <= 0:
            return
        with LLMClient._sync_rl_lock:
            now = time.monotonic()
            wait_s = (LLMClient._sync_last_call_ts + MIN_REQUEST_INTERVAL) - now
            if wait_s > 0:
                time.sleep(wait_s)
                now = time.monotonic()
            LLMClient._sync_last_call_ts = now

    async def _throttle_async(self) -> None:
        if MIN_REQUEST_INTERVAL <= 0:
            return
        if LLMClient._async_rl_lock is None:
            LLMClient._async_rl_lock = asyncio.Lock()
        async with LLMClient._async_rl_lock:
            now = time.monotonic()
            wait_s = (LLMClient._async_last_call_ts + MIN_REQUEST_INTERVAL) - now
            if wait_s > 0:
                await asyncio.sleep(wait_s)
                now = time.monotonic()
            LLMClient._async_last_call_ts = now

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            'Content-Type': 'application/json',
        }
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        if self.system_id:
            headers['systemId'] = self.system_id
        headers.update({k: v for k, v in self.extra_headers.items() if v})
        return headers

    def _refresh_token_if_needed(self) -> bool:
        if self.auth_mode != "alfagen_oauth" or not self.token_refresh_fn:
            return False
        try:
            self.api_key = self.token_refresh_fn()
            self.session.headers.update(self._build_headers())
            logger.warning("AlfaGen OAuth access token refreshed")
            return True
        except Exception as exc:
            logger.error(f"AlfaGen OAuth token refresh failed: {exc}")
            return False

    def chat_sync(
        self,
        messages: List[Dict],
        temperature: float = 0.0,
        max_tokens: int = 1000,
        request_timeout: float = REQUEST_TIMEOUT,
        timeout_retries: int = REQUEST_TIMEOUT_RETRIES,
    ) -> Tuple[Optional[str], Dict, float]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": 42,
        }
        
        start_time = time.time()
        
        try:
            rate_limit_retries = 0
            timeout_failures = 0
            auth_refreshed = False
            while True:
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
                self._throttle_sync()

                try:
                    response = self.session.post(
                        self.endpoint,
                        json=payload,
                        timeout=request_timeout,
                        verify=self.verify_ssl,
                    )
                except requests.Timeout:
                    timeout_failures += 1
                    if timeout_failures <= timeout_retries:
                        wait_s = min(RATE_LIMIT_BACKOFF_BASE * (2 ** (timeout_failures - 1)), 30.0)
                        logger.warning(
                            f"Таймаут запроса через {request_timeout:.0f} с; повтор через {wait_s:.1f} с "
                            f"({timeout_failures}/{timeout_retries})"
                        )
                        time.sleep(wait_s)
                        continue
                    latency = time.time() - start_time
                    logger.error(f"Таймаут ({latency:.3f} с)")
                    return None, {"error": "timeout"}, latency

                if response.status_code == 401 and not auth_refreshed and self._refresh_token_if_needed():
                    auth_refreshed = True
                    continue

                if response.status_code == 429 and rate_limit_retries < RATE_LIMIT_MAX_RETRIES:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait_s = float(retry_after)
                    else:
                        wait_s = RATE_LIMIT_BACKOFF_BASE * (2 ** rate_limit_retries)
                    rate_limit_retries += 1
                    logger.warning(
                        f"Rate limit 429, retry in {wait_s:.1f}s "
                        f"(attempt {rate_limit_retries}/{RATE_LIMIT_MAX_RETRIES})"
                    )
                    time.sleep(wait_s)
                    continue

                latency = time.time() - start_time

                if response.status_code == 200:
                    data = response.json()
                    content = data['choices'][0]['message']['content']
                    return content, data, latency
                else:
                    err_text = (response.text or "")[:400]
                    logger.error(f"Ошибка API {response.status_code}: {err_text}")
                    return None, {"status_code": response.status_code, "error": response.text}, latency
                
        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"Исключение: {e}")
            return None, {"error": str(e)}, latency
    
    async def chat_async(
        self,
        messages: List[Dict],
        temperature: float = 0.0,
        max_tokens: int = 1000,
        request_timeout: float = REQUEST_TIMEOUT,
        timeout_retries: int = REQUEST_TIMEOUT_RETRIES,
    ) -> Tuple[Optional[str], Dict, float]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": 42,
        }
        
        headers = self._build_headers()
        
        start_time = time.time()
        
        try:
            timeout = aiohttp.ClientTimeout(total=request_timeout)
            session = await self._get_async_session()
            rate_limit_retries = 0
            timeout_failures = 0
            auth_refreshed = False
            while True:
                if self.request_delay > 0:
                    await asyncio.sleep(self.request_delay)
                await self._throttle_async()

                try:
                    async with session.post(
                        self.endpoint,
                        json=payload,
                        headers=headers,
                        timeout=timeout,
                    ) as response:
                        if response.status == 401 and not auth_refreshed and self._refresh_token_if_needed():
                            auth_refreshed = True
                            headers = self._build_headers()
                            continue
                        if response.status == 429 and rate_limit_retries < RATE_LIMIT_MAX_RETRIES:
                            retry_after = response.headers.get("Retry-After")
                            wait_s = (
                                float(retry_after)
                                if (retry_after and retry_after.isdigit())
                                else RATE_LIMIT_BACKOFF_BASE * (2 ** rate_limit_retries)
                            )
                            rate_limit_retries += 1
                            logger.warning(
                                f"Rate limit 429, retry in {wait_s:.1f}s "
                                f"(attempt {rate_limit_retries}/{RATE_LIMIT_MAX_RETRIES})"
                            )
                            await asyncio.sleep(wait_s)
                            continue

                        latency = time.time() - start_time
                        if response.status == 200:
                            data = await response.json()
                            content = data['choices'][0]['message']['content']
                            return content, data, latency
                        text = await response.text()
                        logger.error(f"API error {response.status}: {text[:400]}")
                        return None, {"status_code": response.status, "error": text}, latency
                except asyncio.TimeoutError:
                    timeout_failures += 1
                    if timeout_failures <= timeout_retries:
                        wait_s = min(RATE_LIMIT_BACKOFF_BASE * (2 ** (timeout_failures - 1)), 30.0)
                        logger.warning(
                            f"Таймаут запроса через {request_timeout:.0f} с; повтор через {wait_s:.1f} с "
                            f"({timeout_failures}/{timeout_retries})"
                        )
                        await asyncio.sleep(wait_s)
                        continue
                    latency = time.time() - start_time
                    logger.error(f"Таймаут ({latency:.3f} с)")
                    return None, {"error": "timeout"}, latency

        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"Исключение: {e}")
            return None, {"error": str(e)}, latency

# ЗАГРУЗЧИК ПРОМПТОВ

class PromptLoader:
    def __init__(self):
        self.translation_prompts = filter_translation_prompts(TRANSLATION_PROMPTS)
        self.evaluation_prompts = EVALUATION_PROMPTS
        self.language_names = LANGUAGE_NAMES
        self.language_names_ru = LANGUAGE_NAMES_RU
        
        logger.info(f"✓ Загружено {len(self.translation_prompts)} промптов для перевода")
        logger.info(f"✓ Загружено {len(self.evaluation_prompts)} промптов для оценки")
    
    def get_translation_prompts(self) -> List[Dict]:
        return self.translation_prompts
    
    def build_translation_messages(self, prompt_config: Dict, text: str, source_lang: str, target_lang: str) -> List[Dict]:
        target_lang_ru = self.language_names_ru.get(target_lang, target_lang)
        
        system_content = prompt_config['system'].format(
            source_lang=source_lang,
            target_lang=target_lang,
            target_lang_ru=target_lang_ru
        )
        
        user_template = prompt_config['user_template']
        
        if '{text_escaped}' in user_template:
            escaped_text = escape_for_json(text)
            user_content = user_template.format(
                text_escaped=escaped_text,
                source_lang=source_lang,
                target_lang=target_lang
            )
        else:
            user_content = user_template.format(
                text=text,
                source_lang=source_lang,
                target_lang=target_lang
            )
        
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
    
    def build_evaluation_messages(self, eval_type: str, **kwargs) -> List[Dict]:
        prompt_config = self.evaluation_prompts[eval_type]
        
        system_content = prompt_config['system'].format(**kwargs)
        user_content = prompt_config['user_template'].format(**kwargs)
        
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
    
    def parse_translation_response(self, prompt_config: Dict, response_text: str) -> str:
        if not prompt_config['expects_json']:
            return normalize_translation_output(response_text)
        
        parse_key = prompt_config.get('parse_json_key')
        if not parse_key:
            return normalize_translation_output(response_text)
        
        data = safe_parse_json(response_text, {})
        parsed_value = data.get(parse_key, response_text.strip())
        if isinstance(parsed_value, list):
            # Keep textual content only; most prompts expect a single translation string.
            parsed_value = "\n".join(str(x) for x in parsed_value if x is not None)
        return normalize_translation_output(str(parsed_value))

# LLM EVALUATOR

class LLMEvaluator:
    def __init__(
        self,
        client: LLMClient,
        prompt_loader: PromptLoader,
        use_async: bool = False,
        fallback_client: Optional[LLMClient] = None,
        max_retries: int = 1,
    ):
        self.client = client
        self.prompt_loader = prompt_loader
        self.use_async = use_async
        self.fallback_client = fallback_client
        self.max_retries = max(0, int(max_retries))
        logger.info(f"✓ Инициализирован LLMEvaluator (async={use_async})")

    async def _eval_chat_async(self, messages: List[Dict], max_tokens: int = 500) -> Tuple[Optional[str], Dict, float]:
        total_latency = 0.0
        last_raw: Dict = {}
        for _ in range(self.max_retries + 1):
            response, raw, latency = await self.client.chat_async(messages, temperature=0.0, max_tokens=max_tokens)
            total_latency += latency
            if response:
                return response, raw, total_latency
            last_raw = raw if isinstance(raw, dict) else {"error": str(raw)}

        if self.fallback_client:
            logger.warning(
                f"Judge '{self.client.model}' недоступен для оценки; fallback на '{self.fallback_client.model}'"
            )
            response, raw, latency = await self.fallback_client.chat_async(messages, temperature=0.0, max_tokens=max_tokens)
            total_latency += latency
            if response:
                return response, raw, total_latency
            last_raw = raw if isinstance(raw, dict) else {"error": str(raw)}

        return None, last_raw, total_latency

    def _eval_chat_sync(self, messages: List[Dict], max_tokens: int = 500) -> Tuple[Optional[str], Dict, float]:
        total_latency = 0.0
        last_raw: Dict = {}
        for _ in range(self.max_retries + 1):
            response, raw, latency = self.client.chat_sync(messages, temperature=0.0, max_tokens=max_tokens)
            total_latency += latency
            if response:
                return response, raw, total_latency
            last_raw = raw if isinstance(raw, dict) else {"error": str(raw)}

        if self.fallback_client:
            logger.warning(
                f"Judge '{self.client.model}' недоступен для оценки; fallback на '{self.fallback_client.model}'"
            )
            response, raw, latency = self.fallback_client.chat_sync(messages, temperature=0.0, max_tokens=max_tokens)
            total_latency += latency
            if response:
                return response, raw, total_latency
            last_raw = raw if isinstance(raw, dict) else {"error": str(raw)}

        return None, last_raw, total_latency

    def normalize_error_detection(
        self,
        detection: ErrorDetection,
        translation: str,
        quality_scores: Optional[QualityScores] = None,
    ) -> ErrorDetection:
        """Clamp obviously contradictory flags from LLM-judge output."""
        txt = (translation or "").strip()

        # If we clearly have output text, it is not "no translation".
        if txt and detection.has_no_translation:
            detection.has_no_translation = False
            if not detection.error_explanation:
                detection.error_explanation = "Output text exists; 'no_translation' flag was normalized."

        # If quality is high enough, avoid severe wrong-language false positives.
        if quality_scores is not None and detection.has_wrong_language:
            if quality_scores.accuracy >= 70 and quality_scores.overall_quality >= 65:
                detection.has_wrong_language = False
                if not detection.error_explanation:
                    detection.error_explanation = "Wrong-language flag normalized due to high semantic quality."

        # Recompute severity from normalized flags.
        if detection.has_execution_error:
            detection.severity = "critical"
        elif detection.has_no_translation:
            detection.severity = "major"
        elif detection.has_wrong_language:
            detection.severity = "major"
        elif detection.has_hallucination or detection.has_assistant_mode:
            detection.severity = "minor"
        else:
            detection.severity = "none"

        return detection
    
    async def evaluate_quality_async(self, source_text: str, translation: str, source_lang: str, target_lang: str) -> Tuple[QualityScores, float]:
        if not ENABLE_QUALITY_EVAL:
            return QualityScores(), 0.0
        
        messages = self.prompt_loader.build_evaluation_messages(
            'quality_evaluation',
            source_text=source_text,
            translation=translation,
            source_lang=source_lang,
            target_lang=target_lang
        )
        
        response, raw, latency = await self._eval_chat_async(messages, max_tokens=500)
        
        if not response:
            return QualityScores(raw_response=f"ERROR: {json.dumps(raw, ensure_ascii=False)}"), latency
        
        data = safe_parse_json(response, {
            'accuracy': 50, 'fluency': 50, 'completeness': 50,
            'terminology': 50, 'format_preservation': 50, 'overall_quality': 50,
            'issues': [], 'strengths': []
        })
        
        try:
            scores = QualityScores(
                accuracy=float(data.get('accuracy', 50)),
                fluency=float(data.get('fluency', 50)),
                completeness=float(data.get('completeness', 50)),
                terminology=float(data.get('terminology', 50)),
                format_preservation=float(data.get('format_preservation', 50)),
                overall_quality=float(data.get('overall_quality', 50)),
                issues=data.get('issues', []),
                strengths=data.get('strengths', []),
                raw_response=response  # Сохраняем RAW ответ
            )
            return scores, latency
        except Exception as e:
            logger.debug(f"Ошибка создания QualityScores: {e}")
            return QualityScores(raw_response=response), latency
    
    def evaluate_quality_sync(self, source_text: str, translation: str, source_lang: str, target_lang: str) -> Tuple[QualityScores, float]:
        if not ENABLE_QUALITY_EVAL:
            return QualityScores(), 0.0
        
        messages = self.prompt_loader.build_evaluation_messages(
            'quality_evaluation',
            source_text=source_text,
            translation=translation,
            source_lang=source_lang,
            target_lang=target_lang
        )
        
        response, raw, latency = self._eval_chat_sync(messages, max_tokens=500)
        
        if not response:
            return QualityScores(raw_response=f"ERROR: {json.dumps(raw, ensure_ascii=False)}"), latency
        
        data = safe_parse_json(response, {
            'accuracy': 50, 'fluency': 50, 'completeness': 50,
            'terminology': 50, 'format_preservation': 50, 'overall_quality': 50,
            'issues': [], 'strengths': []
        })
        
        try:
            scores = QualityScores(
                accuracy=float(data.get('accuracy', 50)),
                fluency=float(data.get('fluency', 50)),
                completeness=float(data.get('completeness', 50)),
                terminology=float(data.get('terminology', 50)),
                format_preservation=float(data.get('format_preservation', 50)),
                overall_quality=float(data.get('overall_quality', 50)),
                issues=data.get('issues', []),
                strengths=data.get('strengths', []),
                raw_response=response
            )
            return scores, latency
        except Exception as e:
            logger.debug(f"Ошибка создания QualityScores: {e}")
            return QualityScores(raw_response=response), latency
    
    async def detect_errors_async(self, source_text: str, translation: str, source_lang: str, target_lang: str) -> Tuple[ErrorDetection, float]:
        if not ENABLE_ERROR_DETECTION:
            return ErrorDetection(), 0.0
        
        messages = self.prompt_loader.build_evaluation_messages(
            'error_detection',
            source_text=source_text,
            translation=translation,
            source_lang=source_lang,
            target_lang=target_lang
        )
        
        response, raw, latency = await self._eval_chat_async(messages, max_tokens=500)
        
        if not response:
            return ErrorDetection(raw_response=f"ERROR: {json.dumps(raw, ensure_ascii=False)}"), latency
        
        data = safe_parse_json(response, {
            'has_execution_error': False, 'has_hallucination': False,
            'has_assistant_mode': False, 'has_no_translation': False,
            'has_wrong_language': False, 'error_explanation': '', 'severity': 'none'
        })
        
        try:
            detection = ErrorDetection(
                has_execution_error=bool(data.get('has_execution_error', False)),
                has_hallucination=bool(data.get('has_hallucination', False)),
                has_assistant_mode=bool(data.get('has_assistant_mode', False)),
                has_no_translation=bool(data.get('has_no_translation', False)),
                has_wrong_language=bool(data.get('has_wrong_language', False)),
                error_explanation=str(data.get('error_explanation', '')),
                severity=str(data.get('severity', 'none')),
                raw_response=response
            )
            return detection, latency
        except Exception as e:
            logger.debug(f"Ошибка создания ErrorDetection: {e}")
            return ErrorDetection(raw_response=response), latency
    
    def detect_errors_sync(self, source_text: str, translation: str, source_lang: str, target_lang: str) -> Tuple[ErrorDetection, float]:
        if not ENABLE_ERROR_DETECTION:
            return ErrorDetection(), 0.0
        
        messages = self.prompt_loader.build_evaluation_messages(
            'error_detection',
            source_text=source_text,
            translation=translation,
            source_lang=source_lang,
            target_lang=target_lang
        )
        
        response, raw, latency = self._eval_chat_sync(messages, max_tokens=500)
        
        if not response:
            return ErrorDetection(raw_response=f"ERROR: {json.dumps(raw, ensure_ascii=False)}"), latency
        
        data = safe_parse_json(response, {
            'has_execution_error': False, 'has_hallucination': False,
            'has_assistant_mode': False, 'has_no_translation': False,
            'has_wrong_language': False, 'error_explanation': '', 'severity': 'none'
        })
        
        try:
            detection = ErrorDetection(
                has_execution_error=bool(data.get('has_execution_error', False)),
                has_hallucination=bool(data.get('has_hallucination', False)),
                has_assistant_mode=bool(data.get('has_assistant_mode', False)),
                has_no_translation=bool(data.get('has_no_translation', False)),
                has_wrong_language=bool(data.get('has_wrong_language', False)),
                error_explanation=str(data.get('error_explanation', '')),
                severity=str(data.get('severity', 'none')),
                raw_response=response
            )
            return detection, latency
        except Exception as e:
            logger.debug(f"Ошибка создания ErrorDetection: {e}")
            return ErrorDetection(raw_response=response), latency

# ТЕСТЕР

class TranslationTester:
    def __init__(self, client: LLMClient, prompt_loader: PromptLoader, evaluator: LLMEvaluator, use_async: bool = False):
        self.client = client
        self.prompt_loader = prompt_loader
        self.evaluator = evaluator
        self.use_async = use_async
        self.results: List[TranslationResult] = []
        
        logger.info(f"✓ Инициализирован TranslationTester (async={use_async})")

    @staticmethod
    def _is_transport_failure(result: TranslationResult) -> bool:
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        status = raw.get("status_code")
        return (
            not result.output_text
            and "error" in raw
            and (
                status is None
                or status in {408, 425, 429}
                or (isinstance(status, int) and status >= 500)
            )
        )
    
    async def test_single_async(self, test_id: str, prompt_config: Dict, text: str, source_lang: str,
                                target_lang: str, category: str, enable_back_trans: bool) -> TranslationResult:
        
        messages = self.prompt_loader.build_translation_messages(prompt_config, text, source_lang, target_lang)
        output, raw_response, trans_latency = await self.client.chat_async(messages, temperature=0.0, max_tokens=500)
        
        if not output:
            return TranslationResult(
                test_id=test_id, prompt_name=prompt_config['name'], category=category,
                source_lang=source_lang,
                target_lang=target_lang, input_text=text, output_text="",
                translation_latency=trans_latency, evaluation_latency=0.0, total_latency=trans_latency,
                input_tokens=0, output_tokens=0, quality_scores=QualityScores(),
                error_detection=ErrorDetection(has_no_translation=True, severity='critical'),
                back_translation=None, success=False, has_critical_errors=True,
                timestamp=datetime.now().isoformat(), raw_response=raw_response
            )
        
        translation = self.prompt_loader.parse_translation_response(prompt_config, output)
        
        quality_task = self.evaluator.evaluate_quality_async(text, translation, source_lang, target_lang)
        error_task = self.evaluator.detect_errors_async(text, translation, source_lang, target_lang)
        
        (quality_scores, quality_lat), (error_detection, error_lat) = await asyncio.gather(quality_task, error_task)
        error_detection = self.evaluator.normalize_error_detection(error_detection, translation, quality_scores)
        
        usage = raw_response.get('usage', {})
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        
        has_critical_errors = error_detection.severity in ['critical', 'major']
        if not ENABLE_QUALITY_EVAL and not ENABLE_ERROR_DETECTION:
            success = True
            has_critical_errors = False
        else:
            success = (
                not has_critical_errors and
                quality_scores.overall_quality >= THRESHOLDS['min_overall_quality'] and
                quality_scores.accuracy >= THRESHOLDS['min_accuracy']
            )
        
        eval_latency = quality_lat + error_lat
        total_latency = trans_latency + eval_latency
        
        result = TranslationResult(
            test_id=test_id, prompt_name=prompt_config['name'], category=category,
            source_lang=source_lang,
            target_lang=target_lang, input_text=text, output_text=translation,
            translation_latency=trans_latency, evaluation_latency=eval_latency, total_latency=total_latency,
            input_tokens=input_tokens, output_tokens=output_tokens, quality_scores=quality_scores,
            error_detection=error_detection, back_translation=None, success=success,
            has_critical_errors=has_critical_errors, timestamp=datetime.now().isoformat(),
            raw_response=raw_response
        )
        
        return result
    
    def test_single_sync(self, test_id: str, prompt_config: Dict, text: str, source_lang: str,
                        target_lang: str, category: str, enable_back_trans: bool) -> TranslationResult:
        
        messages = self.prompt_loader.build_translation_messages(prompt_config, text, source_lang, target_lang)
        output, raw_response, trans_latency = self.client.chat_sync(messages, temperature=0.0, max_tokens=500)
        
        if not output:
            return TranslationResult(
                test_id=test_id, prompt_name=prompt_config['name'], category=category,
                source_lang=source_lang,
                target_lang=target_lang, input_text=text, output_text="",
                translation_latency=trans_latency, evaluation_latency=0.0, total_latency=trans_latency,
                input_tokens=0, output_tokens=0, quality_scores=QualityScores(),
                error_detection=ErrorDetection(has_no_translation=True, severity='critical'),
                back_translation=None, success=False, has_critical_errors=True,
                timestamp=datetime.now().isoformat(), raw_response=raw_response
            )
        
        translation = self.prompt_loader.parse_translation_response(prompt_config, output)
        
        quality_scores, quality_lat = self.evaluator.evaluate_quality_sync(text, translation, source_lang, target_lang)
        error_detection, error_lat = self.evaluator.detect_errors_sync(text, translation, source_lang, target_lang)
        error_detection = self.evaluator.normalize_error_detection(error_detection, translation, quality_scores)
        
        usage = raw_response.get('usage', {})
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        
        has_critical_errors = error_detection.severity in ['critical', 'major']
        if not ENABLE_QUALITY_EVAL and not ENABLE_ERROR_DETECTION:
            success = True
            has_critical_errors = False
        else:
            success = (
                not has_critical_errors and
                quality_scores.overall_quality >= THRESHOLDS['min_overall_quality'] and
                quality_scores.accuracy >= THRESHOLDS['min_accuracy']
            )
        
        eval_latency = quality_lat + error_lat
        total_latency = trans_latency + eval_latency
        
        result = TranslationResult(
            test_id=test_id, prompt_name=prompt_config['name'], category=category,
            source_lang=source_lang,
            target_lang=target_lang, input_text=text, output_text=translation,
            translation_latency=trans_latency, evaluation_latency=eval_latency, total_latency=total_latency,
            input_tokens=input_tokens, output_tokens=output_tokens, quality_scores=quality_scores,
            error_detection=error_detection, back_translation=None, success=success,
            has_critical_errors=has_critical_errors, timestamp=datetime.now().isoformat(),
            raw_response=raw_response
        )
        
        return result
    
    async def test_prompt_on_dataset_async(self, prompt_config: Dict, dataset: pd.DataFrame, overall_bar=None) -> List[TranslationResult]:
        results = []
        prompt_name = prompt_config['name']
        
        logger.info(f"{'='*70}")
        logger.info(f"Тестирование промпта: {prompt_name} (асинхронно)")
        logger.info(f"{'='*70}")
        
        print(f"\nТестирование промпта: {prompt_name}")
        
        total_rows = len(dataset)
        
        own_bar = overall_bar is None
        pbar = overall_bar if overall_bar is not None else tqdm(
            total=total_rows, desc=f"  {prompt_name}", colour="green", bar_format=PROGRESS_BAR_FORMAT
        )
        try:
            for batch_start in range(0, total_rows, ASYNC_BATCH_SIZE):
                batch_end = min(batch_start + ASYNC_BATCH_SIZE, total_rows)
                batch = dataset.iloc[batch_start:batch_end]
                
                tasks = []
                for idx, row in batch.iterrows():
                    test_id = f"{prompt_name}_{row['id']}"
                    enable_back_trans = False
                    source_text, source_lang = get_source_text_and_lang(row)
                    target_lang = normalize_language_code(row.get('target_language_code', 'ru'))
                    
                    task = asyncio.create_task(
                        self.test_single_async(
                            test_id, prompt_config, source_text, source_lang,
                            target_lang, row['category'], enable_back_trans
                        )
                    )
                    tasks.append(task)
                
                batch_results = []
                consecutive_transport_failures = 0
                try:
                    for completed in asyncio.as_completed(tasks):
                        result = await completed
                        batch_results.append(result)
                        results.append(result)
                        self.results.append(result)
                        pbar.update(1)
                        if self._is_transport_failure(result):
                            consecutive_transport_failures += 1
                        else:
                            consecutive_transport_failures = 0
                        if consecutive_transport_failures >= MAX_CONSECUTIVE_TRANSPORT_FAILURES:
                            await self.client.close_async()
                            if self.evaluator.client is not self.client:
                                await self.evaluator.client.close_async()
                            raise RuntimeError(
                                "Корпоративный LLM endpoint недоступен: получено "
                                f"{consecutive_transport_failures} сетевых ошибок подряд. "
                                "Проверьте VPN/VDI и доступность модели; прогон остановлен без долгого ожидания."
                            )
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.sleep(0.1)
        finally:
            if own_bar:
                pbar.close()

        logger.info(f"Завершено тестирование {prompt_name}: {len(results)} тестов")
        return results

    def test_prompt_on_dataset_sync(self, prompt_config: Dict, dataset: pd.DataFrame, overall_bar=None) -> List[TranslationResult]:
        results = []
        prompt_name = prompt_config['name']
        
        logger.info(f"{'='*70}")
        logger.info(f"Тестирование промпта: {prompt_name} (синхронно)")
        logger.info(f"{'='*70}")
        
        print(f"\nТестирование промпта: {prompt_name}")
        
        own_bar = overall_bar is None
        row_iter = tqdm(
            dataset.iterrows(), total=len(dataset), desc=f"  {prompt_name}",
            colour="green", bar_format=PROGRESS_BAR_FORMAT
        ) if own_bar else dataset.iterrows()
        for idx, row in row_iter:
            test_id = f"{prompt_name}_{row['id']}"
            enable_back_trans = False
            source_text, source_lang = get_source_text_and_lang(row)
            target_lang = normalize_language_code(row.get('target_language_code', 'ru'))
            
            result = self.test_single_sync(
                test_id, prompt_config, source_text, source_lang,
                target_lang, row['category'], enable_back_trans
            )
            
            results.append(result)
            self.results.append(result)
            if overall_bar is not None:
                overall_bar.update(1)
            time.sleep(REQUEST_DELAY)

        logger.info(f"Завершено тестирование {prompt_name}: {len(results)} тестов")
        return results
    
    def generate_report(self, results: List[TranslationResult]) -> PromptTestReport:
        if not results:
            return None
        
        prompt_name = results[0].prompt_name
        total = len(results)
        successful = sum(1 for r in results if r.success)
        
        avg_accuracy = np.mean([r.quality_scores.accuracy for r in results])
        avg_fluency = np.mean([r.quality_scores.fluency for r in results])
        avg_completeness = np.mean([r.quality_scores.completeness for r in results])
        avg_overall_quality = np.mean([r.quality_scores.overall_quality for r in results])
        
        critical_errors = sum(1 for r in results if r.error_detection.severity == 'critical')
        major_errors = sum(1 for r in results if r.error_detection.severity == 'major')
        minor_errors = sum(1 for r in results if r.error_detection.severity == 'minor')
        
        execution_errors = sum(1 for r in results if r.error_detection.has_execution_error)
        hallucination_errors = sum(1 for r in results if r.error_detection.has_hallucination)
        assistant_mode_errors = sum(1 for r in results if r.error_detection.has_assistant_mode)
        
        latencies = [r.total_latency for r in results]
        avg_translation_latency = np.mean([r.translation_latency for r in results])
        avg_evaluation_latency = np.mean([r.evaluation_latency for r in results])
        avg_total_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        
        total_input_tokens = sum(r.input_tokens for r in results)
        total_output_tokens = sum(r.output_tokens for r in results)
        
        by_category = defaultdict(lambda: {'total': 0, 'successful': 0, 'avg_quality': 0.0, 'critical_errors': 0})
        for r in results:
            cat = r.category
            by_category[cat]['total'] += 1
            if r.success:
                by_category[cat]['successful'] += 1
            by_category[cat]['avg_quality'] += r.quality_scores.overall_quality
            if r.error_detection.severity == 'critical':
                by_category[cat]['critical_errors'] += 1
        
        for cat in by_category:
            by_category[cat]['avg_quality'] /= max(by_category[cat]['total'], 1)
        
        by_language = defaultdict(lambda: {'total': 0, 'successful': 0, 'avg_quality': 0.0, 'critical_errors': 0})
        for r in results:
            lang = r.target_lang
            by_language[lang]['total'] += 1
            if r.success:
                by_language[lang]['successful'] += 1
            by_language[lang]['avg_quality'] += r.quality_scores.overall_quality
            if r.error_detection.severity == 'critical':
                by_language[lang]['critical_errors'] += 1
        
        for lang in by_language:
            by_language[lang]['avg_quality'] /= max(by_language[lang]['total'], 1)
        
        final_score = self._calculate_final_score(
            avg_overall_quality, avg_accuracy, avg_fluency,
            critical_errors, major_errors, minor_errors,
            avg_total_latency, total
        )
        
        logger.info(f"Отчет {prompt_name}: Успех={successful}/{total}, Скор={final_score:.2f}")
        
        return PromptTestReport(
            prompt_name=prompt_name, total_tests=total, successful_tests=successful,
            avg_accuracy=avg_accuracy, avg_fluency=avg_fluency, avg_completeness=avg_completeness,
            avg_overall_quality=avg_overall_quality, critical_errors=critical_errors,
            major_errors=major_errors, minor_errors=minor_errors, execution_errors=execution_errors,
            hallucination_errors=hallucination_errors, assistant_mode_errors=assistant_mode_errors,
            avg_translation_latency=avg_translation_latency, avg_evaluation_latency=avg_evaluation_latency,
            avg_total_latency=avg_total_latency, p95_latency=p95_latency,
            avg_semantic_similarity=0.0, total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens, final_score=final_score,
            by_category=dict(by_category), by_language=dict(by_language)
        )
    
    def _calculate_final_score(self, avg_overall_quality: float, avg_accuracy: float, avg_fluency: float,
                               critical_errors: int, major_errors: int, minor_errors: int,
                               avg_latency: float, total: int) -> float:
        score = (
            SCORING_WEIGHTS['quality_weight'] * (avg_overall_quality / 100) +
            SCORING_WEIGHTS['accuracy_weight'] * (avg_accuracy / 100) +
            SCORING_WEIGHTS['fluency_weight'] * (avg_fluency / 100) +
            SCORING_WEIGHTS['critical_error_penalty'] * (critical_errors / max(total, 1)) +
            SCORING_WEIGHTS['major_error_penalty'] * (major_errors / max(total, 1)) +
            SCORING_WEIGHTS['minor_error_penalty'] * (minor_errors / max(total, 1)) +
            SCORING_WEIGHTS['latency_penalty'] * avg_latency
        )
        return score

# ГЕНЕРАТОР ОТЧЕТОВ (РАСШИРЕННЫЙ)

class ReportGenerator:
    @staticmethod
    def generate_excel_report(all_results: List[TranslationResult], reports: List[PromptTestReport], output_file: str):
        logger.info(f"Генерация Excel отчета: {output_file}")
        print(f"\n{'='*70}")
        print("ГЕНЕРАЦИЯ ОТЧЕТА")
        print(f"{'='*70}\n")

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            summary_data = []
            # In two-stage mode (quality eval off) these are placeholders, so label them.
            score_col = "Скор" if ENABLE_QUALITY_EVAL else "Скор (скорость)"
            for report in sorted(reports, key=lambda x: x.final_score, reverse=True):
                summary_data.append({
                    "Ранг": len(summary_data) + 1,
                    "Промпт": report.prompt_name,
                    score_col: round(report.final_score, 2),
                    "Успех %": round(report.successful_tests / report.total_tests * 100, 1),
                    "Критич.": report.critical_errors,
                    "Выполн.": report.execution_errors,
                    "Галлюц.": report.hallucination_errors,
                })
            pd.DataFrame(summary_data).to_excel(writer, sheet_name="Сводка", index=False)

            detailed_data = []
            for r in all_results:
                detailed_data.append({
                    "ID": r.test_id,
                    "Промпт": r.prompt_name,
                    "Категория": r.category,
                    "Исх. Язык": r.source_lang,
                    "Цел. Язык": r.target_lang,
                    "Успех": "Да" if r.success else "Нет",
                    "Вход": r.input_text,
                    "Выход": r.output_text,
                    "Severity": r.error_detection.severity,
                    "Проблемы": "; ".join(r.quality_scores.issues[:3]) if r.quality_scores.issues else "",
                    "Сильные стороны": "; ".join(r.quality_scores.strengths[:2]) if r.quality_scores.strengths else "",
                    "Объяснение ошибки": r.error_detection.error_explanation[:200],
                    "Латентность": round(r.total_latency, 2),
                })
            pd.DataFrame(detailed_data).to_excel(writer, sheet_name="Детали", index=False)

            quality_eval_data = []
            for r in all_results:
                if r.quality_scores.raw_response:
                    quality_eval_data.append({
                        "ID": r.test_id,
                        "Промпт": r.prompt_name,
                        "Исх. Язык": r.source_lang,
                        "Цел. Язык": r.target_lang,
                        "Вход": r.input_text,
                        "Перевод": r.output_text,
                        "RAW ОТВЕТ LLM (Quality Eval)": r.quality_scores.raw_response,
                        "Точность": r.quality_scores.accuracy,
                        "Беглость": r.quality_scores.fluency,
                        "Полнота": r.quality_scores.completeness,
                        "Терминология": r.quality_scores.terminology,
                        "Формат": r.quality_scores.format_preservation,
                        "Общее качество": r.quality_scores.overall_quality,
                        "Проблемы": "\n".join(r.quality_scores.issues),
                        "Сильные стороны": "\n".join(r.quality_scores.strengths),
                    })
            if quality_eval_data:
                pd.DataFrame(quality_eval_data).to_excel(writer, sheet_name="LLM Quality Eval", index=False)

            error_detect_data = []
            for r in all_results:
                if r.error_detection.raw_response:
                    error_detect_data.append({
                        "ID": r.test_id,
                        "Промпт": r.prompt_name,
                        "Исх. Язык": r.source_lang,
                        "Цел. Язык": r.target_lang,
                        "Вход": r.input_text,
                        "Перевод": r.output_text,
                        "RAW ОТВЕТ LLM (Error Detection)": r.error_detection.raw_response,
                        "Severity": r.error_detection.severity,
                        "Execution Error": r.error_detection.has_execution_error,
                        "Hallucination": r.error_detection.has_hallucination,
                        "Assistant Mode": r.error_detection.has_assistant_mode,
                        "No Translation": r.error_detection.has_no_translation,
                        "Wrong Language": r.error_detection.has_wrong_language,
                        "Объяснение": r.error_detection.error_explanation,
                    })
            if error_detect_data:
                pd.DataFrame(error_detect_data).to_excel(writer, sheet_name="LLM Error Detection", index=False)

            failed_data = []
            for r in all_results:
                if not r.success:
                    failed_data.append({
                        "ID": r.test_id,
                        "Промпт": r.prompt_name,
                        "Категория": r.category,
                        "Исх. Язык": r.source_lang,
                        "Цел. Язык": r.target_lang,
                        "Вход": r.input_text,
                        "Выход": r.output_text,
                        "Severity": r.error_detection.severity,
                        "Объяснение ошибки": r.error_detection.error_explanation,
                        "Проблемы качества": "\n".join(r.quality_scores.issues),
                        "Качество": r.quality_scores.overall_quality,
                        "RAW Quality Response": r.quality_scores.raw_response[:500],
                        "RAW Error Response": r.error_detection.raw_response[:500],
                    })
            if failed_data:
                pd.DataFrame(failed_data).to_excel(writer, sheet_name="Провалы", index=False)

            best_data = sorted(
                [
                    {
                        "Промпт": r.prompt_name,
                        "Категория": r.category,
                        "Исх. Язык": r.source_lang,
                        "Цел. Язык": r.target_lang,
                        "Вход": r.input_text,
                        "Выход": r.output_text,
                        "Качество": r.quality_scores.overall_quality,
                        "Сильные стороны": "; ".join(r.quality_scores.strengths),
                    }
                    for r in all_results if r.success and r.quality_scores.overall_quality > 85
                ],
                key=lambda x: x["Качество"],
                reverse=True,
            )[:100]
            if best_data:
                pd.DataFrame(best_data).to_excel(writer, sheet_name="Лучшие кейсы", index=False)

        logger.info(f"✓ Отчет сохранен: {output_file}")
        print(f"✓ Отчет сохранен: {output_file}")
        print("   Листы: Сводка, Детали, LLM Quality Eval, LLM Error Detection, Провалы, Лучшие кейсы")

# ГЛАВНАЯ ФУНКЦИЯ

async def main_async_for_model(model_name: str):
    global API_KEY, SYSTEM_ID
    log_file = setup_logging()
    
    print("\n" + "="*70)
    print("ТЕСТИРОВАНИЕ ПРОМПТОВ С LLM-ОЦЕНКОЙ")
    print("="*70)
    print(f"Модель: {model_name}")
    print(f"Профиль промптов: {PROMPT_PROFILE} ({len(TRANSLATION_PROMPTS)} промптов)")
    print(f"Первичная LLM-оценка: {'включена' if ENABLE_QUALITY_EVAL or ENABLE_ERROR_DETECTION else 'отключена (быстрый режим)'}")
    print(f"Endpoint: {API_ENDPOINT}")
    print(f"Лог: {log_file}")
    print("="*70 + "\n")
    
    try:
        prompt_loader = PromptLoader()
        prompts = prompt_loader.get_translation_prompts()
        print(f"✓ Загружено {len(prompts)} промптов\n")
    except Exception as e:
        print(f"✗ Ошибка загрузки промптов: {e}")
        logger.exception("Ошибка загрузки промптов")
        raise RuntimeError(f"Не удалось загрузить промпты: {e}") from e
    
    print("📂 Загрузка датасета...")
    import glob
    dataset_files = glob.glob(INPUT_DATASET)
    if not dataset_files:
        print("✗ Датасет не найден")
        return
    
    dataset_file = sorted(dataset_files)[-1]
    df_dataset = read_dataset_excel(dataset_file, sheet_name='Dataset')
    df_dataset = apply_legacy_benchmark_filter(df_dataset)
    
    if SAMPLE_SIZE and SAMPLE_SIZE < len(df_dataset):
        print(f"   Сэмплирование {SAMPLE_SIZE} записей...")
        df_dataset = df_dataset.sample(n=SAMPLE_SIZE, random_state=42)
    
    print(f"✓ Загружено {len(df_dataset)} тестов\n")
    
    selected_client: Optional[LLMClient] = None
    auth_candidates = resolve_model_auth_candidates(model_name)
    last_reason = ""
    for endpoint, key, sid, auth_mode, refresh_fn, label in auth_candidates:
        candidate_client = LLMClient(
            endpoint,
            key,
            sid,
            model_name,
            request_delay=REQUEST_DELAY,
            extra_headers=EXTRA_HEADERS,
            verify_ssl=VERIFY_SSL,
            auth_mode=auth_mode,
            token_refresh_fn=refresh_fn,
        )
        ok, reason, transient = await preflight_model_access_async(candidate_client)
        if ok or (transient and PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR):
            selected_client = candidate_client
            API_KEY = key
            SYSTEM_ID = sid
            if ok:
                print(f"✓ Доступ к модели подтвержден ({label}) @ {endpoint}")
            else:
                print(f"⚠️ Preflight временно недоступен ({reason}). Продолжаем с повторами рабочих запросов.")
            break
        last_reason = reason
        print(f"⚠️ Preflight не прошел ({label}): {reason}")
        await candidate_client.close_async()
    if selected_client is None:
        print(f"✗ Модель недоступна: {last_reason}")
        if "401 Unauthorized" in last_reason:
            print("  Подсказка: корпоративный API отклонил авторизацию. Проверьте UUID-токен или OAuth client_id/client_secret.")
        else:
            print("  Подсказка: проверьте VPN/VDI, endpoint и доступ к выбранной корпоративной модели.")
        raise RuntimeError(
            f"Модель недоступна: {last_reason}. Проверьте VPN/VDI и факт раскатки модели. "
            "Статус модели в Sandbox API не относится к доступности AlfaGen API."
        )
    client = selected_client
    eval_client = client
    fallback_eval_client: Optional[LLMClient] = None
    if USE_SEPARATE_JUDGE and JUDGE_MODEL == model_name:
        print(f"✓ Judge использует ту же модель без повторного preflight: {JUDGE_MODEL}")
    elif USE_SEPARATE_JUDGE:
        judge_client: Optional[LLMClient] = None
        judge_last_reason = ""
        for endpoint, key, sid, auth_mode, refresh_fn, label in resolve_model_auth_candidates(JUDGE_MODEL):
            candidate_judge = LLMClient(
                endpoint,
                key,
                sid,
                JUDGE_MODEL,
                request_delay=JUDGE_REQUEST_DELAY,
                extra_headers=EXTRA_HEADERS,
                verify_ssl=VERIFY_SSL,
                auth_mode=auth_mode,
                token_refresh_fn=refresh_fn,
            )
            ok, reason, transient = await preflight_model_access_async(candidate_judge)
            if transient and PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR:
                ok = True
            if ok:
                judge_client = candidate_judge
                print(f"🧪 Judge-модель для оценки: {JUDGE_MODEL} ({label}) @ {endpoint}")
                break
            judge_last_reason = reason
            print(f"⚠️ Judge preflight не прошел ({label}): {reason}")
            await candidate_judge.close_async()
        if judge_client:
            eval_client = judge_client
            fallback_eval_client = client
        else:
            print(f"⚠️ Judge недоступен ({judge_last_reason}). Оценка будет на модели перевода: {model_name}")
    evaluator = LLMEvaluator(
        eval_client,
        prompt_loader,
        use_async=True,
        fallback_client=fallback_eval_client,
        max_retries=JUDGE_RETRY_ON_FAILURE,
    )
    tester = TranslationTester(client, prompt_loader, evaluator, use_async=True)
    
    all_reports = []
    overall_total = len(prompts) * len(df_dataset)
    overall_bar = OverallProgress(overall_total)
    overall_bar.announce_stages(len(prompts))
    try:
        for prompt_config in prompts:
            overall_bar.stage(f"перевод промптом «{prompt_config['name']}»")
            results = await tester.test_prompt_on_dataset_async(prompt_config, df_dataset, overall_bar)
            report = tester.generate_report(results)
            all_reports.append(report)

            overall_bar.write(f"   📊 {prompt_config['name']}: "
                              f"успех {report.successful_tests}/{report.total_tests} "
                              f"({report.successful_tests/report.total_tests*100:.1f}%), "
                              f"{stage1_summary_tail(report)}")
    finally:
        overall_bar.close()
    
    print(f"\n{'='*70}")
    print("ГЕНЕРАЦИЯ ОТЧЕТОВ")
    print(f"{'='*70}\n")
    
    output_report, output_json = build_output_paths(model_name)
    ReportGenerator.generate_excel_report(tester.results, all_reports, output_report)
    
    json_data = {
        'metadata': {
            'model': model_name,
            'prompt_profile': PROMPT_PROFILE,
            'endpoint': API_ENDPOINT,
            'timestamp': datetime.now().isoformat(),
            'total_tests': len(tester.results)
        },
        'reports': [asdict(r) for r in all_reports],
    }
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON сохранен: {output_json}")
    
    print(f"\n{'='*70}")
    print("ИТОГИ")
    print(f"{'='*70}\n")
    
    sorted_reports = sorted(all_reports, key=lambda x: x.final_score, reverse=True)
    print("🏆 РЕЙТИНГ ПРОМПТОВ:")
    if STAGE1_PLACEHOLDER_NOTE:
        print(STAGE1_PLACEHOLDER_NOTE)
    print()
    for idx, report in enumerate(sorted_reports, 1):
        print(f"{idx}. {report.prompt_name:20s} | Скор: {report.final_score:7.2f}")
    
    best = sorted_reports[0]
    winner_label = "🥇 ПОБЕДИТЕЛЬ" if ENABLE_QUALITY_EVAL else "🥇 Лидер этапа 1 (по скорости, не по качеству)"
    print(f"\n{winner_label}: {best.prompt_name}")
    print(f"   Скор: {best.final_score:.2f}" + ("" if ENABLE_QUALITY_EVAL else " (только скорость)"))
    print(f"   Успех: {best.successful_tests/best.total_tests*100:.1f}%")
    print(f"\n{'='*70}\n")
    await client.close_async()
    if eval_client is not client:
        await eval_client.close_async()

def main_sync_for_model(model_name: str):
    global API_KEY, SYSTEM_ID
    log_file = setup_logging()
    
    print("\n" + "="*70)
    print("ТЕСТИРОВАНИЕ ПРОМПТОВ С LLM-ОЦЕНКОЙ (СИНХРОННЫЙ РЕЖИМ)")
    print("="*70)
    print(f"Модель: {model_name}")
    print(f"Профиль промптов: {PROMPT_PROFILE} ({len(TRANSLATION_PROMPTS)} промптов)")
    print(f"Первичная LLM-оценка: {'включена' if ENABLE_QUALITY_EVAL or ENABLE_ERROR_DETECTION else 'отключена (быстрый режим)'}")
    print(f"Endpoint: {API_ENDPOINT}")
    print(f"Лог: {log_file}")
    print("="*70 + "\n")
    
    try:
        prompt_loader = PromptLoader()
        prompts = prompt_loader.get_translation_prompts()
        print(f"✓ Загружено {len(prompts)} промптов\n")
    except Exception as e:
        print(f"✗ Ошибка загрузки промптов: {e}")
        logger.exception("Ошибка загрузки промптов")
        raise RuntimeError(f"Не удалось загрузить промпты: {e}") from e
    
    print("📂 Загрузка датасета...")
    import glob
    dataset_files = glob.glob(INPUT_DATASET)
    if not dataset_files:
        print("✗ Датасет не найден")
        return
    
    dataset_file = sorted(dataset_files)[-1]
    df_dataset = read_dataset_excel(dataset_file, sheet_name='Dataset')
    df_dataset = apply_legacy_benchmark_filter(df_dataset)
    
    if SAMPLE_SIZE and SAMPLE_SIZE < len(df_dataset):
        print(f"   Сэмплирование {SAMPLE_SIZE} записей...")
        df_dataset = df_dataset.sample(n=SAMPLE_SIZE, random_state=42)
    
    print(f"✓ Загружено {len(df_dataset)} тестов\n")
    
    selected_client: Optional[LLMClient] = None
    auth_candidates = resolve_model_auth_candidates(model_name)
    last_reason = ""
    for endpoint, key, sid, auth_mode, refresh_fn, label in auth_candidates:
        candidate_client = LLMClient(
            endpoint,
            key,
            sid,
            model_name,
            request_delay=REQUEST_DELAY,
            extra_headers=EXTRA_HEADERS,
            verify_ssl=VERIFY_SSL,
            auth_mode=auth_mode,
            token_refresh_fn=refresh_fn,
        )
        ok, reason, transient = preflight_model_access_sync(candidate_client)
        if ok or (transient and PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR):
            selected_client = candidate_client
            API_KEY = key
            SYSTEM_ID = sid
            if ok:
                print(f"✓ Доступ к модели подтвержден ({label}) @ {endpoint}")
            else:
                print(f"⚠️ Preflight временно недоступен ({reason}). Продолжаем с повторами рабочих запросов.")
            break
        last_reason = reason
        print(f"⚠️ Preflight не прошел ({label}): {reason}")
    if selected_client is None:
        print(f"✗ Модель недоступна: {last_reason}")
        if "401 Unauthorized" in last_reason:
            print("  Подсказка: корпоративный API отклонил авторизацию. Проверьте UUID-токен или OAuth client_id/client_secret.")
        else:
            print("  Подсказка: проверьте VPN/VDI, endpoint и доступ к выбранной корпоративной модели.")
        raise RuntimeError(
            f"Модель недоступна: {last_reason}. Проверьте VPN/VDI и факт раскатки модели. "
            "Статус модели в Sandbox API не относится к доступности AlfaGen API."
        )
    client = selected_client
    eval_client = client
    fallback_eval_client: Optional[LLMClient] = None
    if USE_SEPARATE_JUDGE and JUDGE_MODEL == model_name:
        print(f"✓ Judge использует ту же модель без повторного preflight: {JUDGE_MODEL}")
    elif USE_SEPARATE_JUDGE:
        judge_client: Optional[LLMClient] = None
        judge_last_reason = ""
        for endpoint, key, sid, auth_mode, refresh_fn, label in resolve_model_auth_candidates(JUDGE_MODEL):
            candidate_judge = LLMClient(
                endpoint,
                key,
                sid,
                JUDGE_MODEL,
                request_delay=JUDGE_REQUEST_DELAY,
                extra_headers=EXTRA_HEADERS,
                verify_ssl=VERIFY_SSL,
                auth_mode=auth_mode,
                token_refresh_fn=refresh_fn,
            )
            ok, reason, transient = preflight_model_access_sync(candidate_judge)
            if transient and PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR:
                ok = True
            if ok:
                judge_client = candidate_judge
                print(f"🧪 Judge-модель для оценки: {JUDGE_MODEL} ({label}) @ {endpoint}")
                break
            judge_last_reason = reason
            print(f"⚠️ Judge preflight не прошел ({label}): {reason}")
        if judge_client:
            eval_client = judge_client
            fallback_eval_client = client
        else:
            print(f"⚠️ Judge недоступен ({judge_last_reason}). Оценка будет на модели перевода: {model_name}")
    evaluator = LLMEvaluator(
        eval_client,
        prompt_loader,
        use_async=False,
        fallback_client=fallback_eval_client,
        max_retries=JUDGE_RETRY_ON_FAILURE,
    )
    tester = TranslationTester(client, prompt_loader, evaluator, use_async=False)
    
    all_reports = []
    overall_total = len(prompts) * len(df_dataset)
    overall_bar = OverallProgress(overall_total)
    overall_bar.announce_stages(len(prompts))
    try:
        for prompt_config in prompts:
            overall_bar.stage(f"перевод промптом «{prompt_config['name']}»")
            results = tester.test_prompt_on_dataset_sync(prompt_config, df_dataset, overall_bar)
            report = tester.generate_report(results)
            all_reports.append(report)

            overall_bar.write(f"   📊 {prompt_config['name']}: "
                              f"успех {report.successful_tests}/{report.total_tests} "
                              f"({report.successful_tests/report.total_tests*100:.1f}%), "
                              f"{stage1_summary_tail(report)}")
    finally:
        overall_bar.close()
    
    print(f"\n{'='*70}")
    print("ГЕНЕРАЦИЯ ОТЧЕТОВ")
    print(f"{'='*70}\n")
    
    output_report, output_json = build_output_paths(model_name)
    ReportGenerator.generate_excel_report(tester.results, all_reports, output_report)
    
    json_data = {
        'metadata': {
            'model': model_name,
            'prompt_profile': PROMPT_PROFILE,
            'endpoint': API_ENDPOINT,
            'timestamp': datetime.now().isoformat(),
            'total_tests': len(tester.results)
        },
        'reports': [asdict(r) for r in all_reports],
    }
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON сохранен: {output_json}")
    
    print(f"\n{'='*70}")
    print("ИТОГИ")
    print(f"{'='*70}\n")
    
    sorted_reports = sorted(all_reports, key=lambda x: x.final_score, reverse=True)
    print("🏆 РЕЙТИНГ ПРОМПТОВ:")
    if STAGE1_PLACEHOLDER_NOTE:
        print(STAGE1_PLACEHOLDER_NOTE)
    print()
    for idx, report in enumerate(sorted_reports, 1):
        print(f"{idx}. {report.prompt_name:20s} | Скор: {report.final_score:7.2f}")
    
    best = sorted_reports[0]
    winner_label = "🥇 ПОБЕДИТЕЛЬ" if ENABLE_QUALITY_EVAL else "🥇 Лидер этапа 1 (по скорости, не по качеству)"
    print(f"\n{winner_label}: {best.prompt_name}")
    print(f"   Скор: {best.final_score:.2f}" + ("" if ENABLE_QUALITY_EVAL else " (только скорость)"))
    print(f"   Успех: {best.successful_tests/best.total_tests*100:.1f}%")
    print(f"\n{'='*70}\n")

def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Тестирование промптов перевода через корпоративный LLM API")
    parser.add_argument(
        "--models",
        nargs="*",
        help="Модели или алиасы (gpt, gemma, llama), через пробел или запятую",
    )
    parser.add_argument(
        "--no-model-prompt",
        action="store_true",
        help="Не показывать интерактивный выбор моделей",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Запустить в синхронном режиме",
    )
    return parser.parse_args()

def pick_models(args: argparse.Namespace) -> List[str]:
    if args.models:
        return resolve_models(args.models)
    if args.no_model_prompt or not sys.stdin.isatty():
        return [MODEL_NAME]
    return prompt_models_interactive()

if __name__ == "__main__":
    cli_args = parse_cli_args()
    selected_models = pick_models(cli_args)
    print(f"\nВыбрано моделей: {len(selected_models)} -> {selected_models}\n")
    use_async_runtime = USE_ASYNC and not cli_args.sync

    try:
        for selected_model in selected_models:
            if use_async_runtime:
                asyncio.run(main_async_for_model(selected_model))
            else:
                main_sync_for_model(selected_model)
    except RuntimeError as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
