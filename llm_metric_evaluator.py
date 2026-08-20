import argparse
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock, local
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET

import pandas as pd
import requests
from tqdm import tqdm


DOCX_DEFAULT = "описание метрик.docx"
REPORT_GLOB = "translation_test_llm_report_*.xlsx"
# v5 makes the judge source-language-aware (source is no longer hardcoded as
# Russian), so reverse-direction rows are judged correctly. Bumping re-judges
# instead of reusing older cache entries.
PROMPT_VERSION = "v5_source_and_target_language"

# Code -> Russian language name, so the judge is told exactly which language the
# Russian source must be translated into.
try:
    from prompts_legacy import LANGUAGE_NAMES_RU as TARGET_LANG_NAMES_RU
except Exception:  # pragma: no cover - fallback if prompts module is unavailable
    TARGET_LANG_NAMES_RU = {
        "uz": "узбекский", "tg": "таджикский", "ky": "киргизский", "ru": "русский",
        "en": "английский", "ka": "грузинский", "es": "испанский", "hy": "армянский",
    }


def target_lang_label(code) -> str:
    code = str(code).strip()
    name = TARGET_LANG_NAMES_RU.get(code.lower())
    return f"{name} ({code})" if name else code
SANDBOX_MODELS = ["google/gemma-4-26B-A4B-it", "/models/llama-3.3", "gpt-oss-120b"]

# When launched by run_pipeline.py with UNIFIED_PROGRESS=1, hide this stage's own
# bar and report progress via ##PROG markers so the parent draws ONE bar for both
# stages.
UNIFIED_PROGRESS = os.getenv("UNIFIED_PROGRESS", "").strip().lower() in {"1", "true", "yes"}

# tqdm format that spells out the ETA (remaining time) instead of the bare "<time".
PROGRESS_BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
    "[прошло {elapsed} · ETA {remaining} · {rate_fmt}]{postfix}"
)


class ProgressReporter:
    """Judge-stage progress bar (green). In unified mode it stays hidden and
    reports progress via ##PROG markers to the parent process."""

    def __init__(self, total, initial=0, desc="", unit="кейс"):
        self.bar = tqdm(
            total=total, initial=initial, desc=desc, unit=unit,
            dynamic_ncols=True, colour="green", disable=UNIFIED_PROGRESS,
            bar_format=PROGRESS_BAR_FORMAT,
        )
        if UNIFIED_PROGRESS:
            pending = max((total or 0) - (initial or 0), 0)
            print(f"##PROG_TOTAL {pending}", flush=True)

    def set_postfix_str(self, text):
        self.bar.set_postfix_str(text)

    def stage(self, desc):
        """Start a named stage (parent shows 'Этап k/N — <desc>')."""
        if UNIFIED_PROGRESS:
            print(f"##PROG_STAGE {desc}", flush=True)
        else:
            self.bar.set_postfix_str(desc)

    def update(self, n=1):
        self.bar.update(n)
        if UNIFIED_PROGRESS:
            for _ in range(n):
                print("##PROG_TICK", flush=True)

    def write(self, text):
        if UNIFIED_PROGRESS:
            print(text, flush=True)
        else:
            self.bar.write(text)

    def close(self):
        self.bar.close()


_OAUTH_TOKEN_LOCK = Lock()
_OAUTH_ACCESS_TOKEN = ""
_OAUTH_TOKEN_EXPIRES_AT = 0.0
_METRIC_RATE_LOCK = Lock()
_METRIC_LAST_CALL = 0.0
_HTTP_THREAD_LOCAL = local()

W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
NUMERIC_TOKEN_RE = re.compile(
    r"(?:\d{1,4}[./-]\d{1,2}(?:[./-]\d{1,4})?"
    r"|\d+(?:[.,]\d+)?\s*(?:%|₽|руб\.?|RUB|USD|EUR|тыс\.?|млн|млрд)?"
    r"|\d+[A-Za-zА-Яа-я]+)"
)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate translation reports with a corporate LLM judge using metrics from a DOCX methodology."
    )
    parser.add_argument("--input-dir", default=".", help="Directory with report xlsx files")
    parser.add_argument("--report-glob", default=REPORT_GLOB, help="Glob pattern for report xlsx files")
    parser.add_argument("--metrics-docx", default=DOCX_DEFAULT, help="DOCX file with metric methodology")
    parser.add_argument("--cache-file", default=None, help="Optional JSONL cache path for per-case LLM responses")
    parser.add_argument("--reuse-cache", action="store_true", help="Reuse an existing cache file instead of calling LLM again")
    parser.add_argument("--output-xlsx", default=None, help="Output Excel path")
    parser.add_argument("--output-json", default=None, help="Output JSON path")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional limit for a smoke test")
    parser.add_argument("--model-name", default=None, help="Exact translation model name to show in reports (overrides filename inference; use for a single-model run)")
    parser.add_argument("--leaderboard", default=None, help="Path to the persistent leaderboard xlsx (default: <project>/leaderboard.xlsx). Empty string disables it.")
    parser.add_argument("--sleep-seconds", type=float, default=5.0, help="Delay between API calls (Sandbox limit: 0.2 RPS)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel judge requests; use more than 1 only for OAuth")
    parser.add_argument("--max-retries", type=int, default=2, help="Retries for transient judge request failures")
    parser.add_argument(
        "--fail-on-judge-errors",
        action="store_true",
        help="Save partial outputs, then return an error if any judge cases remain incomplete",
    )
    return parser.parse_args()


def extract_docx_text(path: Path) -> str:
    lines: List[str] = []
    with zipfile.ZipFile(path, "r") as docx:
        xml_bytes = docx.read("word/document.xml")
    root = ET.fromstring(xml_bytes)

    for node in root.find("w:body", W_NS):
        local_name = node.tag.split("}", 1)[-1]
        if local_name == "p":
            text = "".join(t.text or "" for t in node.findall(".//w:t", W_NS)).strip()
            if text:
                lines.append(text)
        elif local_name == "tbl":
            for tr in node.findall(".//w:tr", W_NS):
                cells = []
                for tc in tr.findall("./w:tc", W_NS):
                    text = "".join(t.text or "" for t in tc.findall(".//w:t", W_NS)).strip()
                    if text:
                        cells.append(text)
                if cells:
                    lines.append("[TABLE] " + " | ".join(cells))
    return "\n".join(lines)


_REPORT_PREFIX = "translation_test_llm_report_"
_REPORT_TS_RE = re.compile(r"_\d{8}_\d{6}$")


def infer_model_name(path: Path) -> str:
    """Recover the translation model name from a report filename such as
    'translation_test_llm_report_<model>_<YYYYMMDD>_<HHMMSS>.xlsx'. The model slug
    may itself contain underscores, so strip the known prefix and trailing
    timestamp rather than splitting on '_'."""
    stem = path.stem
    if stem.startswith(_REPORT_PREFIX):
        stem = stem[len(_REPORT_PREFIX):]
    stem = _REPORT_TS_RE.sub("", stem).strip("_")
    if stem and not re.fullmatch(r"[\d_]+", stem):
        return stem
    # Fallback for older/model-less filenames.
    low = path.stem.lower()
    for candidate in ("gigachat", "gpt", "llama", "gemma", "qwen", "mistral", "deepseek"):
        if candidate in low:
            return candidate
    return stem or path.stem


def extract_numeric_tokens(text: str) -> List[str]:
    if text is None:
        return []
    try:
        return [m.group(0).strip() for m in NUMERIC_TOKEN_RE.finditer(str(text))]
    except re.error:
        return re.findall(r"\d+(?:[.,]\d+)?", str(text))

def _fix_mojibake_text(value):
    if not isinstance(value, str):
        return value
    for enc in ("latin1", "cp1251"):
        try:
            fixed = value.encode(enc).decode("utf-8")
            if fixed != value:
                return fixed
        except Exception:
            pass
    return value


def resolve_metrics_docx_path(input_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = input_dir / candidate
    if candidate.exists():
        return candidate

    # Try to repair mojibake name from CLI/default argument.
    fixed_name = _fix_mojibake_text(raw_path)
    if fixed_name and fixed_name != raw_path:
        repaired = Path(fixed_name)
        if not repaired.is_absolute():
            repaired = input_dir / repaired
        if repaired.exists():
            return repaired

    # Fallback: pick the most probable .docx in input directory.
    docx_files = sorted(input_dir.glob("*.docx"))
    if not docx_files:
        raise FileNotFoundError(
            f"Metrics DOCX not found: {raw_path!r}. No .docx files in {input_dir}"
        )

    preferred: List[Path] = []
    for p in docx_files:
        low = p.name.lower()
        if "метрик" in low or "metric" in low:
            preferred.append(p)
    if preferred:
        return preferred[-1]
    return docx_files[-1]

def _canonicalize_frame_text(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [_fix_mojibake_text(c) for c in frame.columns]
    for col in frame.columns:
        if pd.api.types.is_object_dtype(frame[col]):
            frame[col] = frame[col].map(_fix_mojibake_text)
    return frame

def _find_details_sheet(path: Path) -> str:
    xl = pd.ExcelFile(path)
    fixed_names = [_fix_mojibake_text(n) for n in xl.sheet_names]
    for idx, name in enumerate(fixed_names):
        if str(name).strip().lower() == "детали":
            return xl.sheet_names[idx]
    # Fallback: second sheet is usually details in generated reports.
    if len(xl.sheet_names) >= 2:
        return xl.sheet_names[1]
    return xl.sheet_names[0]


def load_report_cases(path: Path, model_name: str) -> pd.DataFrame:
    details_sheet = _find_details_sheet(path)
    details = pd.read_excel(path, sheet_name=details_sheet).copy()
    details = _canonicalize_frame_text(details)
    details["model"] = model_name
    prompt_col = "Промпт"
    details["case_key"] = details["ID"].astype(str) + "::" + details[prompt_col].astype(str)
    rename_map = {
        "Вход": "source_text",
        "Выход": "translation_text",
        "Язык": "target_lang",
        "Категория": "category",
        "Промпт": "prompt_name",
        "Латентность": "latency",
    }
    if "Цел. Язык" in details.columns:
        rename_map["Цел. Язык"] = "target_lang"
    if "Исх. Язык" in details.columns:
        rename_map["Исх. Язык"] = "source_lang"
    details = details.rename(columns=rename_map)
    if "source_lang" not in details.columns:
        details["source_lang"] = "ru"
    return details[
        [
            "ID",
            "case_key",
            "prompt_name",
            "category",
            "target_lang",
            "source_lang",
            "source_text",
            "translation_text",
            "latency",
            "model",
        ]
    ].copy()


def build_cases(input_dir: Path, report_glob: str, max_cases: int = None, model_name_override: str = None) -> Tuple[List[str], Dict[str, Dict]]:
    report_paths = sorted(input_dir.glob(report_glob))
    if not report_paths:
        raise FileNotFoundError(f"No files matched {report_glob!r} in {input_dir}")

    model_names: List[str] = []
    by_case: Dict[str, Dict] = {}
    for path in report_paths:
        model_name = model_name_override or infer_model_name(path)
        model_names.append(model_name)
        frame = load_report_cases(path, model_name)
        for row in frame.to_dict(orient="records"):
            case_key = row["case_key"]
            case = by_case.setdefault(
                case_key,
                {
                    "id": row["ID"],
                    "prompt_name": row["prompt_name"],
                    "category": row["category"],
                    "target_lang": row["target_lang"],
                    "source_lang": row.get("source_lang", "ru"),
                    "source_text": row["source_text"],
                    "translations": {},
                    "latencies": {},
                },
            )
            case["translations"][model_name] = row["translation_text"]
            case["latencies"][model_name] = row.get("latency")

    ordered_keys = sorted(by_case.keys())
    if max_cases is not None:
        ordered_keys = ordered_keys[:max_cases]
        by_case = {key: by_case[key] for key in ordered_keys}
    return sorted(set(model_names)), by_case


def load_cache(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    cache: Dict[str, Dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item.get("prompt_version") == PROMPT_VERSION:
            cache[item["case_key"]] = item
    return cache


def append_cache(path: Path, record: Dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_cache_path(args: argparse.Namespace) -> Path:
    if args.cache_file:
        return Path(args.cache_file)
    if args.reuse_cache:
        return Path(f"llm_metric_evaluations_cache_{PROMPT_VERSION}.jsonl")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"llm_metric_evaluations_run_{PROMPT_VERSION}_{timestamp}.jsonl")


def resolve_output_paths(args: argparse.Namespace) -> Tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_xlsx = Path(args.output_xlsx) if args.output_xlsx else Path(f"llm_metric_judgement_{timestamp}.xlsx")
    output_json = Path(args.output_json) if args.output_json else Path(f"llm_metric_judgement_{timestamp}.json")
    return output_xlsx, output_json


def build_prompt(methodology_text: str, case: Dict, model_names: List[str]) -> List[Dict]:
    translations = {name: case["translations"].get(name, "") for name in model_names}
    numeric_hints = {
        "source_numeric_tokens": extract_numeric_tokens(case["source_text"]),
        "translations_numeric_tokens": {
            name: extract_numeric_tokens(translations.get(name, ""))
            for name in model_names
        },
    }
    target_label = target_lang_label(case["target_lang"])
    source_label = target_lang_label(case.get("source_lang", "ru"))
    user_payload = {
        "task": (
            f"Исходный текст на языке {source_label} (source_text) должен быть переведён на {target_label}. "
            "Оцени каждый перевод строго по методологии из документа и строго разделяй текстовые ошибки и ошибки в числах."
        ),
        "rules": [
            f"Языки: исходный — {source_label}, целевой — {target_label}. Проверяй перевод именно как перевод текста с {source_label} на {target_label}.",
            f"critical_errors_metric = 0, если перевод выполнен не на {target_label} (на другом языке или остался на языке оригинала {source_label}), либо не является корректным и полным переводом смысла исходного текста.",
            "Метрика 'Наличие критических ошибок' должна оценивать только текстовую смысловую часть перевода.",
            "В critical_errors_metric запрещено учитывать ошибки в цифрах, датах, процентах, суммах, лимитах, номерах карт и любом числовом формате. Даже если ошибка в числе влияет на смысл, ее нужно учитывать только в numeric_information_metric.",
            "critical_errors_metric = 1, только если в переводе нет текстовых критических ошибок: нет текстовых искажений, добавлений или пропусков условий, влияющих на возможность действия, обязательства, ограничения, лимиты, предупреждения.",
            "Если проблема только в числе или формате числа, то critical_errors_metric должен быть 1, а numeric_information_metric должен быть 0.",
            "Метрика 'Корректность передачи числовой информации' должна оценивать только числа и их формат.",
            "В numeric_information_metric нужно учитывать ошибки в датах, сроках, числах, процентах, денежных суммах, лимитах, диапазонах, номерах карт и других числовых обозначениях.",
            "numeric_information_metric = 1, только если все числовые значения и их формат сохранены корректно. Если в исходном тексте нет чисел или числовых форматов, выставляй 1.",
            "Если в источнике есть числовые токены, а в переводе они отсутствуют, изменены, перепутаны или переформатированы, то numeric_information_metric должен быть 0.",
            "Опирайся не только на текст целиком, но и на приложенные numeric token hints.",
            "Метрика 'Результирующая метрика' = 1, только если обе предыдущие метрики равны 1. Иначе 0.",
            "Оценивай каждую модель независимо.",
            "Комментарии тоже должны быть разделены: в critical_errors_comment пиши только про текстовые ошибки; в numeric_information_comment пиши только про ошибки в числах и форматах.",
            "Ответ верни строго JSON без markdown."
        ],
        "methodology_docx_text": methodology_text,
        "case": {
            "id": case["id"],
            "prompt_name": case["prompt_name"],
            "category": case["category"],
            "source_lang": source_label,
            "target_lang": target_label,
            "source_text": case["source_text"],
            "translations_by_model": translations,
        },
        "numeric_token_hints": numeric_hints,
        "response_schema": {
            "case_id": case["id"],
            "evaluations": {
                "model_name": {
                    "critical_errors_metric": 1,
                    "critical_errors_comment": "short explanation",
                    "numeric_information_metric": 1,
                    "numeric_information_comment": "short explanation",
                    "result_metric": 1,
                }
            }
        },
    }

    return [
        {
            "role": "system",
            "content": (
                "Ты эксперт по оценке банковских переводов и следуешь методологии из документа. "
                "Ты не придумываешь новые критерии и не объясняешь ничего вне JSON. "
                "Главное правило: текстовые смысловые ошибки и числовые ошибки нельзя смешивать между метриками."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, indent=2),
        },
    ]


def parse_json_response(text: str) -> Dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start:end + 1]
    return json.loads(text)


def _is_gemma_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return "gemma" in low


def _is_llama_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return "llama" in low


def _is_gpt_model(model_name: str) -> bool:
    low = str(model_name).lower()
    return "gpt" in low


def _resolve_sandbox_model_name(model_name: str) -> str:
    """Map friendly model aliases to Sandbox API model ids."""
    raw = str(model_name).strip()
    if _is_llama_model(raw):
        return os.getenv("SANDBOX_LLAMA_MODEL", "/models/llama-3.3")
    if _is_gpt_model(raw):
        return os.getenv("SANDBOX_GPT_MODEL", "gpt-oss-120b")
    if _is_gemma_model(raw):
        return os.getenv("SANDBOX_GEMMA_MODEL", "google/gemma-4-26B-A4B-it")
    return raw


def _get_alfagen_oauth_token(force_refresh: bool = False) -> str:
    global _OAUTH_ACCESS_TOKEN, _OAUTH_TOKEN_EXPIRES_AT

    client_id = os.getenv("CORPORATE_CLIENT_ID", "translator_api").strip()
    client_secret = os.getenv("CORPORATE_CLIENT_SECRET", "").strip()
    if not client_secret:
        raise ValueError(
            "CORPORATE_CLIENT_SECRET is empty. AlfaGen OAuth requires client_id and client_secret."
        )
    auth_url = os.getenv(
        "CORPORATE_AUTH_URL",
        "https://idp-api-test.alfaintra.net/auth/realms/alfagen-rm/protocol/openid-connect/token",
    )
    verify_ssl = os.getenv("CORPORATE_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"}
    now = time.time()
    if not force_refresh and _OAUTH_ACCESS_TOKEN and now < _OAUTH_TOKEN_EXPIRES_AT:
        return _OAUTH_ACCESS_TOKEN

    with _OAUTH_TOKEN_LOCK:
        now = time.time()
        if not force_refresh and _OAUTH_ACCESS_TOKEN and now < _OAUTH_TOKEN_EXPIRES_AT:
            return _OAUTH_ACCESS_TOKEN
        response = requests.post(
            auth_url,
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=30,
            verify=verify_ssl,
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


def _metric_access_mode() -> str:
    """Judge/metric-stage provider. METRIC_ACCESS_MODE lets the final evaluation
    use a different provider than the translation stage (e.g. local translations
    judged by the DeepSeek API)."""
    mode = (os.getenv("METRIC_ACCESS_MODE") or os.getenv("API_ACCESS_MODE", "sandbox")).strip().lower()
    if mode not in {"sandbox", "oauth", "local", "deepseek"}:
        raise ValueError(
            "METRIC_ACCESS_MODE/API_ACCESS_MODE must be 'sandbox', 'oauth', 'local', or 'deepseek'."
        )
    return mode


def _build_sandbox_config(model: str) -> Dict:
    access_mode = _metric_access_mode()

    if access_mode == "deepseek":
        token = str(os.getenv("DEEPSEEK_API_KEY", "")).strip()
        if not token:
            raise ValueError("DEEPSEEK_API_KEY is empty. Add your DeepSeek API key to .env.")
        return {
            "endpoint": os.getenv(
                "DEEPSEEK_API_ENDPOINT", "https://api.deepseek.com/v1/chat/completions"
            ),
            "token": token,
            "system_id": "",
            "verify_ssl": os.getenv("DEEPSEEK_VERIFY_SSL", "true").strip().lower() in {"1", "true", "yes"},
            "timeout": float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "120")),
            "model": model,
            "auth_mode": "deepseek",
        }

    if access_mode == "local":
        return {
            "endpoint": os.getenv(
                "LOCAL_API_ENDPOINT", "http://localhost:1234/v1/chat/completions"
            ),
            "token": str(os.getenv("LOCAL_API_KEY", "")).strip(),
            "system_id": str(os.getenv("LOCAL_SYSTEM_ID", "")).strip(),
            "verify_ssl": os.getenv("LOCAL_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"},
            "timeout": float(os.getenv("LOCAL_TIMEOUT_SECONDS", os.getenv("CORPORATE_TIMEOUT_SECONDS", "120"))),
            "model": model,
            "auth_mode": "local",
        }

    if access_mode == "oauth":
        return {
            "endpoint": os.getenv(
                "CORPORATE_OAUTH_API_ENDPOINT",
                "https://agenapit.moscow.alfaintra.net/internal/llm/v1/chat/completions",
            ),
            "token": _get_alfagen_oauth_token(),
            "system_id": os.getenv("CORPORATE_OAUTH_SYSTEM_ID", "translator_api"),
            "verify_ssl": os.getenv("CORPORATE_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"},
            "timeout": float(os.getenv("CORPORATE_TIMEOUT_SECONDS", "120")),
            "model": model,
            "auth_mode": "oauth",
        }

    endpoint = os.getenv(
        "SANDBOX_API_ENDPOINT",
        "https://agenapisandbox.moscow.alfaintra.net/internal/llm/v1/chat/completions",
    )
    token = os.getenv("SANDBOX_API_KEY") or os.getenv("CORPORATE_API_KEY")
    if not token:
        raise ValueError(
            "SANDBOX_API_KEY is empty. Add the UUID token issued for Sandbox API to .env."
        )
    token = str(token).strip().strip('"').strip("'")
    token = re.sub(r"^Bearer\s+", "", token, flags=re.IGNORECASE).strip()
    if token.startswith("{") and token.endswith("}"):
        token = token[1:-1].strip()
    return {
        "endpoint": endpoint,
        "token": token,
        "system_id": os.getenv("SANDBOX_SYSTEM_ID", "sanduser"),
        "verify_ssl": os.getenv("SANDBOX_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"},
        "timeout": float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "120")),
        "model": model,
        "auth_mode": "sandbox",
    }


def _call_sandbox_once(messages: List[Dict], model: str, cfg: Dict) -> requests.Response:
    global _METRIC_LAST_CALL

    requested_rps = max(float(os.getenv("METRIC_GLOBAL_RPS", "0.2")), 0.0)
    if cfg.get("auth_mode") == "sandbox":
        max_rps = 0.2
    elif cfg.get("auth_mode") in ("local", "deepseek"):
        max_rps = float("inf")  # local server / own DeepSeek key: no external rate limit
    else:
        max_rps = 2.0
    effective_rps = min(requested_rps, max_rps)
    if effective_rps > 0:
        min_interval = 1.0 / effective_rps
        with _METRIC_RATE_LOCK:
            now = time.monotonic()
            wait_seconds = (_METRIC_LAST_CALL + min_interval) - now
            if wait_seconds > 0:
                time.sleep(wait_seconds)
                now = time.monotonic()
            _METRIC_LAST_CALL = now

    headers = {
        "Content-Type": "application/json",
    }
    if cfg.get("token"):
        headers["Authorization"] = f"Bearer {cfg['token']}"
    if cfg.get("system_id"):
        headers["systemId"] = cfg["system_id"]

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    # requests.Session is not thread-safe, so each judge worker keeps its own
    # persistent connection pool instead of reconnecting for every case.
    session = getattr(_HTTP_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _HTTP_THREAD_LOCAL.session = session

    response = session.post(
        cfg["endpoint"],
        headers=headers,
        json=payload,
        timeout=cfg["timeout"],
        verify=cfg["verify_ssl"],
    )
    if response.status_code in (400, 422):
        payload.pop("response_format", None)
        response = session.post(
            cfg["endpoint"],
            headers=headers,
            json=payload,
            timeout=cfg["timeout"],
            verify=cfg["verify_ssl"],
        )
    return response


def call_sandbox_api(messages: List[Dict]) -> Dict:
    if _metric_access_mode() == "deepseek":
        requested_model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        model = requested_model
    else:
        requested_model = os.getenv("SANDBOX_MODEL") or os.getenv(
            "CORPORATE_MODEL", "google/gemma-4-26B-A4B-it"
        )
        model = _resolve_sandbox_model_name(requested_model)
    cfg = _build_sandbox_config(model)
    response = _call_sandbox_once(messages, model, cfg)
    if response.status_code == 401 and cfg["auth_mode"] == "oauth":
        cfg["token"] = _get_alfagen_oauth_token(force_refresh=True)
        response = _call_sandbox_once(messages, model, cfg)
    if response.status_code >= 400:
        auth_hint = " Данные авторизации отклонены или срок доступа истёк." if response.status_code == 401 else ""
        raise requests.HTTPError(
            f"Corporate LLM judge call failed for model '{requested_model}' (resolved as '{model}'): "
            f"{response.status_code}: {(response.text or '')[:300]}{auth_hint}",
            response=response,
        )

    data = response.json()
    content = data["choices"][0]["message"]["content"]
    parsed = parse_json_response(content)
    return {
        "provider": "alfagen_oauth" if cfg["auth_mode"] == "oauth" else cfg["auth_mode"],
        "model": model,
        "requested_model": requested_model,
        "endpoint": cfg["endpoint"],
        "raw_response": data,
        "parsed": parsed,
    }


def call_llm_api(messages: List[Dict]) -> Dict:
    return call_sandbox_api(messages)


def call_llm_api_with_retry(messages: List[Dict], max_retries: int) -> Dict:
    attempts = max(max_retries, 0) + 1
    last_error = None
    for attempt in range(attempts):
        try:
            return call_llm_api(messages)
        except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= attempts - 1:
                break
            wait_seconds = min(5.0 * (2 ** attempt), 60.0)
            print(
                f"Judge request failed ({attempt + 1}/{attempts}): {exc}. "
                f"Retry in {wait_seconds:.0f}s."
            )
            time.sleep(wait_seconds)
    raise RuntimeError(f"Judge request failed after {attempts} attempts: {last_error}")


def normalize_metric(value) -> int:
    return 1 if str(value).strip() in {"1", "1.0", "true", "True"} else 0


def collect_rows(
    model_names: List[str],
    cases: Dict[str, Dict],
    cache: Dict[str, Dict],
    failures: Dict[str, str] = None,
) -> pd.DataFrame:
    failures = failures or {}
    rows = []
    for case_key, case in cases.items():
        record = cache.get(case_key)
        evaluations = record.get("parsed", {}).get("evaluations", {}) if record else {}
        for model_name in model_names:
            item = evaluations.get(model_name, {})
            required_metrics = (
                "critical_errors_metric",
                "numeric_information_metric",
                "result_metric",
            )
            judge_completed = bool(item) and all(metric in item for metric in required_metrics)
            if judge_completed:
                judge_status = "Выполнено"
                judge_error = ""
            elif record:
                judge_status = "Не выполнено"
                judge_error = "Judge не вернул полный набор метрик для модели"
            else:
                judge_status = "Не выполнено"
                judge_error = failures.get(case_key, "Оценка отсутствует в кэше")
            rows.append(
                {
                    "case_key": case_key,
                    "ID": case["id"],
                    "prompt_name": case["prompt_name"],
                    "category": case["category"],
                    "target_lang": case["target_lang"],
                    "source_text": case["source_text"],
                    "model": model_name,
                    "language_pair": f"ru->{case['target_lang']}",
                    "translation_text": case["translations"].get(model_name, ""),
                    "latency": case["latencies"].get(model_name),
                    "judge_completed": judge_completed,
                    "judge_status": judge_status,
                    "judge_error": judge_error,
                    "critical_errors_metric": normalize_metric(item["critical_errors_metric"]) if judge_completed else float("nan"),
                    "critical_errors_comment": item.get("critical_errors_comment", ""),
                    "numeric_information_metric": normalize_metric(item["numeric_information_metric"]) if judge_completed else float("nan"),
                    "numeric_information_comment": item.get("numeric_information_comment", ""),
                    "result_metric": normalize_metric(item["result_metric"]) if judge_completed else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _metrics_to_error_percent(df: pd.DataFrame) -> pd.DataFrame:
    """Display transform of the aggregated metric means:
    - `Крит. ошибки, %` / `Числовые ошибки, %` = доля кейсов С ошибками (меньше = лучше);
    - `Результирующая, %` = доля полностью корректных переводов (больше = лучше)."""
    df["critical_errors_metric_mean"] = ((1.0 - df["critical_errors_metric_mean"]) * 100.0).round(2)
    df["numeric_information_metric_mean"] = ((1.0 - df["numeric_information_metric_mean"]) * 100.0).round(2)
    df["result_metric_mean"] = (df["result_metric_mean"] * 100.0).round(2)
    return df.rename(
        columns={
            "critical_errors_metric_mean": "Крит. ошибки, %",
            "numeric_information_metric_mean": "Числовые ошибки, %",
            "result_metric_mean": "Результирующая, %",
        }
    )


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["prompt_name", "model"], dropna=False)
        .agg(
            total_count=("case_key", "count"),
            judged_count=("judge_completed", "sum"),
            critical_errors_metric_mean=("critical_errors_metric", "mean"),
            numeric_information_metric_mean=("numeric_information_metric", "mean"),
            result_metric_mean=("result_metric", "mean"),
        )
        .reset_index()
    )
    summary = summary.sort_values(
        ["result_metric_mean", "critical_errors_metric_mean", "numeric_information_metric_mean"],
        ascending=False,
    ).reset_index(drop=True)
    summary.insert(0, "Ранг", range(1, len(summary) + 1))
    summary["not_judged_count"] = summary["total_count"] - summary["judged_count"]
    summary["judge_coverage"] = (
        summary["judged_count"] / summary["total_count"].clip(lower=1) * 100.0
    ).round(2)
    summary = _metrics_to_error_percent(summary)
    return summary.rename(
        columns={
            "prompt_name": "Промпт",
            "model": "Модель",
            "total_count": "Всего",
            "judged_count": "Оценено judge",
            "not_judged_count": "Не оценено",
            "judge_coverage": "Покрытие judge, %",
        }
    )


def build_language_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    output = (
        df.groupby(["prompt_name", "model", "target_lang"], dropna=False)
        .agg(
            total_count=("case_key", "count"),
            judged_count=("judge_completed", "sum"),
            critical_errors_metric_mean=("critical_errors_metric", "mean"),
            numeric_information_metric_mean=("numeric_information_metric", "mean"),
            result_metric_mean=("result_metric", "mean"),
        )
        .reset_index()
    )
    output = output.sort_values(
        ["result_metric_mean", "critical_errors_metric_mean", "numeric_information_metric_mean"],
        ascending=False,
    ).reset_index(drop=True)
    output.insert(0, "Ранг", range(1, len(output) + 1))
    output["not_judged_count"] = output["total_count"] - output["judged_count"]
    output["judge_coverage"] = (
        output["judged_count"] / output["total_count"].clip(lower=1) * 100.0
    ).round(2)
    output = _metrics_to_error_percent(output)
    return output.rename(
        columns={
            "prompt_name": "Промпт",
            "model": "Модель",
            "target_lang": "Целевой язык",
            "total_count": "Всего",
            "judged_count": "Оценено judge",
            "not_judged_count": "Не оценено",
            "judge_coverage": "Покрытие judge, %",
        }
    )


def build_model_summary(df: pd.DataFrame) -> pd.DataFrame:
    output = (
        df.groupby("model", dropna=False)
        .agg(
            total_count=("case_key", "count"),
            judged_count=("judge_completed", "sum"),
            critical_errors_metric_mean=("critical_errors_metric", "mean"),
            numeric_information_metric_mean=("numeric_information_metric", "mean"),
            result_metric_mean=("result_metric", "mean"),
        )
        .reset_index()
    )
    output = output.sort_values(
        ["result_metric_mean", "critical_errors_metric_mean", "numeric_information_metric_mean"],
        ascending=False,
    ).reset_index(drop=True)
    output.insert(0, "Ранг", range(1, len(output) + 1))
    output["not_judged_count"] = output["total_count"] - output["judged_count"]
    output["judge_coverage"] = (
        output["judged_count"] / output["total_count"].clip(lower=1) * 100.0
    ).round(2)
    output = _metrics_to_error_percent(output)
    return output.rename(
        columns={
            "model": "Модель",
            "total_count": "Всего",
            "judged_count": "Оценено judge",
            "not_judged_count": "Не оценено",
            "judge_coverage": "Покрытие judge, %",
        }
    )


def build_case_pivot(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot_table(
        index=["ID", "prompt_name", "category", "target_lang"],
        columns="model",
        values="result_metric",
        aggfunc="first",
    ).reset_index()
    return pivot


def build_details_sheet(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "prompt_name": "Промпт",
            "model": "Модель",
            "language_pair": "Язык",
            "source_text": "Вход",
            "translation_text": "Выход",
            "judge_status": "Статус judge",
            "judge_error": "Ошибка judge",
            "critical_errors_metric": "Крит. ошибки",
            "critical_errors_comment": "Объяснение (крит.)",
            "numeric_information_metric": "Числовые данные",
            "numeric_information_comment": "Объяснение (числ.)",
            "result_metric": "Результирующая",
            "latency": "Латентность",
            "target_lang": "Целевой язык",
        }
    )[
        [
            "ID",
            "Промпт",
            "Модель",
            "Язык",
            "Вход",
            "Выход",
            "Статус judge",
            "Ошибка judge",
            "Крит. ошибки",
            "Объяснение (крит.)",
            "Числовые данные",
            "Объяснение (числ.)",
            "Результирующая",
            "Латентность",
            "Целевой язык",
        ]
    ].copy()


def build_correct_by_language_matrix(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Readable table behind the pie charts: rows = target language, columns =
    prompt, cells = number of fully-correct (Результирующая=1) translations, plus
    a 'Всего' total row and column."""
    if raw_df.empty or "result_metric" not in raw_df.columns:
        return pd.DataFrame(columns=["Целевой язык"])
    metric = pd.to_numeric(raw_df["result_metric"], errors="coerce").fillna(0)
    tmp = raw_df.assign(_correct=(metric == 1).astype(int))
    mat = tmp.pivot_table(
        index="target_lang",
        columns="prompt_name",
        values="_correct",
        aggfunc="sum",
        fill_value=0,
    ).astype(int)
    mat = mat.sort_index()
    if not mat.empty:
        mat["Всего"] = mat.sum(axis=1)
        mat.loc["Всего"] = mat.sum(axis=0)
    mat = mat.reset_index().rename(columns={"target_lang": "Целевой язык"})
    mat.columns.name = None
    return mat


def add_language_pie_charts(book, raw_df: pd.DataFrame) -> None:
    """One pie chart per prompt on a dedicated sheet: each slice is a target
    language, sized by the number of fully-correct (Результирующая=1) translations."""
    try:
        from openpyxl.chart import PieChart, Reference
        from openpyxl.chart.label import DataLabelList
    except Exception:
        return
    if raw_df.empty or "result_metric" not in raw_df.columns:
        return

    metric = pd.to_numeric(raw_df["result_metric"], errors="coerce").fillna(0)
    correct = (
        raw_df.assign(_correct=(metric == 1).astype(int))
        .groupby(["prompt_name", "target_lang"], dropna=False)["_correct"]
        .sum()
        .reset_index()
    )
    correct = correct[correct["_correct"] > 0]
    if correct.empty:
        return

    ws = book.create_sheet("Диаграммы по языкам")
    ws["A1"] = "Правильные переводы по языкам (Результирующая = 1) — по одной круговой диаграмме на промпт"
    row = 3
    for prompt in sorted(correct["prompt_name"].astype(str).unique()):
        block = (
            correct[correct["prompt_name"].astype(str) == prompt]
            .sort_values("_correct", ascending=False)
        )
        header_row = row
        ws.cell(row=header_row, column=1, value="Язык")
        ws.cell(row=header_row, column=2, value=f"«{prompt}» правильных")
        first_data = header_row + 1
        for i, (_, rec) in enumerate(block.iterrows()):
            ws.cell(row=first_data + i, column=1, value=str(rec["target_lang"]))
            ws.cell(row=first_data + i, column=2, value=int(rec["_correct"]))
        last_data = first_data + len(block) - 1

        chart = PieChart()
        chart.title = f"«{prompt}» — правильные переводы по языкам"
        data = Reference(ws, min_col=2, min_row=header_row, max_row=last_data)
        cats = Reference(ws, min_col=1, min_row=first_data, max_row=last_data)
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        chart.dataLabels = DataLabelList()
        chart.dataLabels.showPercent = True
        chart.height = 8
        chart.width = 14
        ws.add_chart(chart, f"D{header_row}")

        row = max(last_data + 3, header_row + 17)  # leave vertical room for the chart


def write_outputs(summary_df: pd.DataFrame, benchmark_df: pd.DataFrame, model_summary_df: pd.DataFrame, raw_df: pd.DataFrame, case_pivot_df: pd.DataFrame, output_xlsx: Path, output_json: Path) -> None:
    summary_df = _canonicalize_frame_text(summary_df)
    benchmark_df = _canonicalize_frame_text(benchmark_df)
    model_summary_df = _canonicalize_frame_text(model_summary_df)
    correct_matrix_df = _canonicalize_frame_text(build_correct_by_language_matrix(raw_df))
    details_df = _canonicalize_frame_text(build_details_sheet(raw_df))
    errors_df = details_df[details_df["Результирующая"] == 0].copy()
    incomplete_df = details_df[details_df["Статус judge"] != "Выполнено"].copy()

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Сводка", index=False)
        benchmark_df.to_excel(writer, sheet_name="Бенчмарк по языкам", index=False)
        correct_matrix_df.to_excel(writer, sheet_name="Правильные по языкам", index=False)
        model_summary_df.to_excel(writer, sheet_name="Сравнение моделей", index=False)
        details_df.to_excel(writer, sheet_name="Детали", index=False)
        errors_df.to_excel(writer, sheet_name="Ошибки", index=False)
        incomplete_df.to_excel(writer, sheet_name="Не оценено", index=False)
        add_language_pie_charts(writer.book, raw_df)

    def json_records(frame: pd.DataFrame) -> List[Dict]:
        clean_frame = frame.astype(object).where(pd.notna(frame), None)
        return clean_frame.to_dict(orient="records")

    payload = {
        "summary": json_records(summary_df),
        "language_benchmark": json_records(benchmark_df),
        "correct_by_language": json_records(correct_matrix_df),
        "model_summary": json_records(model_summary_df),
        "raw_rows": json_records(raw_df),
        "case_pivot": json_records(case_pivot_df),
    }
    output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def print_final_verdict(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    """Final resolution: rank prompts by the judge's «Результирующая, %», name the
    winner, and summarise what the judge found (dominant failure reason)."""
    result_col, crit_col, num_col = "Результирующая, %", "Крит. ошибки, %", "Числовые ошибки, %"
    if summary_df.empty or result_col not in summary_df.columns:
        return
    ranked = summary_df.sort_values(result_col, ascending=False, na_position="last").reset_index(drop=True)
    valid = ranked[ranked[result_col].notna()]
    winner = str(valid.iloc[0]["Промпт"]) if not valid.empty else None

    print()
    print("=" * 72)
    print("🏁 ИТОГ ПО ОЦЕНКЕ JUDGE (этап 2): какой промпт переводит лучше")
    print("=" * 72)
    for i, row in ranked.iterrows():
        mark = " 🏆" if str(row["Промпт"]) == winner else "   "
        judged = f"{int(row['Оценено judge'])}/{int(row['Всего'])}"
        if pd.isna(row[result_col]):
            print(f"{mark} {i + 1}. {str(row['Промпт']):16s} | корректных:   —   (нет оценённых кейсов) | оценено judge: {judged}")
        else:
            print(
                f"{mark} {i + 1}. {str(row['Промпт']):16s} "
                f"| корректных: {row[result_col]:5.1f}%  "
                f"(крит. ошибки: {row[crit_col]:5.1f}%, числовые ошибки: {row[num_col]:5.1f}%)  "
                f"| оценено judge: {judged}"
            )

    print()
    if winner is None:
        print("⚠️ Нет оценённых judge кейсов — победителя определить нельзя.")
        print("=" * 72)
        return
    best = valid.iloc[0]
    print(
        f"🏆 Победитель: {best['Промпт']} — {best[result_col]:.1f}% полностью корректных "
        f"переводов (без критических смысловых/языковых ошибок и с верными числами)."
    )
    if int(best["Оценено judge"]) < int(best["Всего"]):
        print("   ⚠️ Оценена только часть кейсов — для честного сравнения дождитесь полного покрытия judge.")

    judged = raw_df[raw_df["judge_completed"] == True] if "judge_completed" in raw_df.columns else raw_df
    if len(judged):
        crit_fail = int((pd.to_numeric(judged["critical_errors_metric"], errors="coerce") == 0).sum())
        num_fail = int((pd.to_numeric(judged["numeric_information_metric"], errors="coerce") == 0).sum())
        if crit_fail or num_fail:
            worse = (
                "смысловые/языковые ошибки (в т.ч. текст не на целевом языке)"
                if crit_fail >= num_fail
                else "ошибки в числах, датах и суммах"
            )
            print(
                f"   По мнению judge, главная причина провалов — {worse}: "
                f"критические ошибки в {crit_fail}/{len(judged)} кейсах, "
                f"ошибки в числах — в {num_fail}/{len(judged)}."
            )
    print("Полная разбивка — в llm_metric_judgement.xlsx (листы Сводка, Бенчмарк по языкам, Диаграммы по языкам).")
    print("=" * 72)


def _lang_name(code) -> str:
    code = str(code)
    return TARGET_LANG_NAMES_RU.get(code.lower(), code)


def summarize_run(raw_df: pd.DataFrame):
    """Overall correct rate and best/worst target languages across ALL judged
    cases (all prompts) of the run. Best and worst language sets never overlap.
    Returns (overall_pct, best_names, worst_names) or None."""
    if raw_df.empty or "result_metric" not in raw_df.columns or "target_lang" not in raw_df.columns:
        return None
    df = raw_df.copy()
    if "judge_completed" in df.columns:
        df = df[df["judge_completed"] == True]
    df["result_metric"] = pd.to_numeric(df["result_metric"], errors="coerce")
    df = df.dropna(subset=["result_metric"])
    if df.empty:
        return None
    overall = round(df["result_metric"].mean() * 100, 1)
    by_lang = df.groupby("target_lang")["result_metric"].mean().sort_values(ascending=False)
    ranked = [str(x) for x in by_lang.index]
    n = len(ranked)
    if n == 1:
        best, worst = [ranked[0]], []
    else:
        best = ranked[: min(2, n - 1)]           # leave at least one language for «worst»
        worst = [l for l in reversed(ranked) if l not in best][:2]
    best_names = ", ".join(_lang_name(l) for l in best)
    worst_names = ", ".join(_lang_name(l) for l in worst) if worst else "—"
    return overall, best_names, worst_names


def update_leaderboard(summary_df: pd.DataFrame, raw_df: pd.DataFrame, judge_model: str, leaderboard_path: Path) -> None:
    """Append this run's winning prompt plus a testing summary to a persistent
    leaderboard xlsx in the project directory."""
    result_col = "Результирующая, %"
    if summary_df.empty or result_col not in summary_df.columns:
        return
    valid = summary_df[summary_df[result_col].notna()].sort_values(result_col, ascending=False)
    if valid.empty:
        return
    best = valid.iloc[0]
    overall_pct, best_langs, worst_langs = summarize_run(raw_df) or (float("nan"), "—", "—")
    row = {
        "Дата": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Модель": str(best.get("Модель", "")),
        "Фраз в тесте": int(best["Всего"]),
        "Промпт-победитель": str(best["Промпт"]),
        "Результирующая, % (победитель)": float(best[result_col]),
        "Общая корректность, %": overall_pct,
        "Лучшие языки": best_langs,
        "Языки с ошибками (топ-2)": worst_langs,
        "Крит. ошибки, % (победитель)": float(best.get("Крит. ошибки, %", float("nan"))),
        "Числовые ошибки, % (победитель)": float(best.get("Числовые ошибки, %", float("nan"))),
        "Оценено judge": int(best["Оценено judge"]),
        "Judge-модель": judge_model,
    }
    new_row = pd.DataFrame([row])
    try:
        if leaderboard_path.exists():
            existing = pd.read_excel(leaderboard_path)
            combined = pd.concat([existing, new_row], ignore_index=True)
        else:
            combined = new_row
        with pd.ExcelWriter(leaderboard_path, engine="openpyxl") as writer:
            combined.to_excel(writer, sheet_name="Лидерборд", index=False)
        print(f"Лидерборд обновлён: {leaderboard_path} (строк: {len(combined)})")
    except Exception as exc:
        print(f"WARNING: не удалось обновить лидерборд ({leaderboard_path}): {exc}")


def main() -> None:
    load_local_env()
    args = parse_args()

    input_dir = Path(args.input_dir)
    metrics_docx_path = resolve_metrics_docx_path(input_dir, args.metrics_docx)
    methodology_text = extract_docx_text(metrics_docx_path)
    model_names, cases = build_cases(input_dir, args.report_glob, max_cases=args.max_cases, model_name_override=args.model_name)
    cache_path = resolve_cache_path(args)
    output_xlsx_path, output_json_path = resolve_output_paths(args)
    cache = load_cache(cache_path) if args.reuse_cache or args.cache_file else {}
    reused_cases = 0
    access_mode = _metric_access_mode()
    if access_mode == "deepseek":
        active_model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        resolved_model = active_model
        endpoint = os.getenv("DEEPSEEK_API_ENDPOINT", "https://api.deepseek.com/v1/chat/completions")
    else:
        active_model = os.getenv("SANDBOX_MODEL") or os.getenv(
            "CORPORATE_MODEL", "google/gemma-4-26B-A4B-it"
        )
        resolved_model = _resolve_sandbox_model_name(active_model)
        endpoint = ""

    print(f"LLM judge provider: {access_mode}")
    print(f"LLM judge model: {active_model} -> {resolved_model}")
    if endpoint:
        print(f"LLM judge endpoint: {endpoint}")

    pending_cases = [(key, case) for key, case in cases.items() if key not in cache]
    reused_cases = len(cases) - len(pending_cases)
    workers = max(int(args.workers), 1)
    if access_mode == "sandbox":
        workers = 1
    print(f"Judge workers: {workers}")

    def evaluate_case(case_key: str, case: Dict) -> Dict:
        messages = build_prompt(methodology_text, case, model_names)
        result = call_llm_api_with_retry(messages, args.max_retries)
        return {
            "case_key": case_key,
            "case_id": case["id"],
            "prompt_version": PROMPT_VERSION,
            "provider": result.get("provider"),
            "parsed": result["parsed"],
            "llm_model": result["model"],
            "raw_response": result["raw_response"],
        }

    progress = ProgressReporter(
        total=len(cases),
        initial=reused_cases,
        desc="Итоговая LLM-оценка",
    )
    progress.stage("итоговая оценка judge")
    failures: Dict[str, str] = {}
    if workers == 1:
        for case_key, case in pending_cases:
            progress.set_postfix_str(str(case_key)[:36])
            try:
                record = evaluate_case(case_key, case)
                cache[case_key] = record
                append_cache(cache_path, record)
            except Exception as exc:
                failures[case_key] = str(exc)
            progress.update(1)
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(evaluate_case, case_key, case): case_key
                for case_key, case in pending_cases
            }
            consecutive_failures = 0
            for future in as_completed(future_map):
                case_key = future_map[future]
                progress.set_postfix_str(str(case_key)[:36])
                try:
                    record = future.result()
                    cache[case_key] = record
                    append_cache(cache_path, record)
                    consecutive_failures = 0
                except Exception as exc:
                    failures[case_key] = str(exc)
                    consecutive_failures += 1
                progress.update(1)
                if consecutive_failures >= workers:
                    for pending_future in future_map:
                        if not pending_future.done():
                            pending_future.cancel()
                    print(
                        f"Stopping after {consecutive_failures} consecutive failures; "
                        "completed cases remain in cache."
                    )
                    executor.shutdown(wait=True, cancel_futures=True)
                    break
    progress.close()

    for case_key in cases:
        if case_key not in cache:
            failures.setdefault(case_key, "Judge evaluation was not completed")

    raw_df = collect_rows(model_names, cases, cache, failures)
    incomplete_case_keys = set(
        raw_df.loc[~raw_df["judge_completed"], "case_key"].astype(str)
    )
    for case_key in incomplete_case_keys:
        failures.setdefault(case_key, "Judge evaluation is incomplete")
    summary_df = build_summary(raw_df)
    benchmark_df = build_language_benchmark(raw_df)
    model_summary_df = build_model_summary(raw_df)
    case_pivot_df = build_case_pivot(raw_df)

    write_outputs(
        summary_df,
        benchmark_df,
        model_summary_df,
        raw_df.sort_values(["ID", "model"]),
        case_pivot_df,
        output_xlsx_path,
        output_json_path,
    )

    print(f"Cache file: {cache_path.resolve()}")
    print(f"Reused cached cases: {reused_cases}")
    successful_new_cases = sum(1 for key, _ in pending_cases if key in cache)
    completed_cases = len(cases) - len(incomplete_case_keys)
    print(f"Evaluated with LLM this run: {successful_new_cases}")
    print(f"Processed {len(raw_df)} model rows across {len(cases)} cases")
    print(f"Judge completed: {completed_cases}/{len(cases)} cases")
    print(f"Saved Excel: {output_xlsx_path.resolve()}")
    print(f"Saved JSON: {output_json_path.resolve()}")
    if failures:
        sample = "; ".join(f"{key}: {value}" for key, value in list(failures.items())[:3])
        print(
            f"WARNING: {len(failures)} judge cases remain incomplete. "
            f"Partial results were saved; restart with the same cache to resume. Examples: {sample}"
        )
    print()
    print(summary_df.to_string(index=False))
    print_final_verdict(summary_df, raw_df)

    if args.leaderboard != "":
        leaderboard_path = (
            Path(args.leaderboard) if args.leaderboard
            else Path(__file__).resolve().parent / "leaderboard.xlsx"
        )
        update_leaderboard(summary_df, raw_df, resolved_model, leaderboard_path)

    if failures and args.fail_on_judge_errors:
        raise RuntimeError(
            f"{len(failures)} judge cases remain incomplete. Partial outputs were saved."
        )


if __name__ == "__main__":
    main()
