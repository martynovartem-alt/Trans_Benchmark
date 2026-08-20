import os
import re
from pathlib import Path

import requests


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


def main() -> None:
    load_local_env()
    base_url = os.getenv("SANDBOX_BASE_URL", "https://agenapisandbox.moscow.alfaintra.net")
    token = os.getenv("SANDBOX_API_KEY") or os.getenv("CORPORATE_API_KEY")
    if not token:
        raise ValueError("SANDBOX_API_KEY is empty. Add the UUID Sandbox token to .env.")
    token = str(token).strip().strip('"').strip("'")
    token = re.sub(r"^Bearer\s+", "", token, flags=re.IGNORECASE).strip()
    if token.startswith("{") and token.endswith("}"):
        token = token[1:-1].strip()

    response = requests.get(
        f"{base_url.rstrip('/')}/v1/models",
        headers={
            "Authorization": f"Bearer {token}",
            "systemId": os.getenv("SANDBOX_SYSTEM_ID", "sanduser"),
        },
        timeout=float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "120")),
        verify=os.getenv("SANDBOX_VERIFY_SSL", "false").strip().lower() in {"1", "true", "yes"},
    )
    if response.status_code == 401:
        raise RuntimeError("Sandbox API rejected the UUID token (401). Check the token or renew access.")
    response.raise_for_status()
    print(response.text)


if __name__ == "__main__":
    main()
