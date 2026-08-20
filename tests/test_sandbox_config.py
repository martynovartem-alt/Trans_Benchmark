import importlib.util
import os
import sys
import unittest
import asyncio
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_GEMMA = "google/gemma-4-26B-A4B-it"
EXPECTED_ENDPOINT = "https://agenapisandbox.moscow.alfaintra.net/internal/llm/v1/chat/completions"


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class SandboxConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["API_ACCESS_MODE"] = "sandbox"
        os.environ["SANDBOX_API_KEY"] = "offline-test-token"
        os.environ["SANDBOX_API_ENDPOINT"] = EXPECTED_ENDPOINT
        os.environ["SANDBOX_SYSTEM_ID"] = "sanduser"
        os.environ["SANDBOX_MODEL"] = EXPECTED_GEMMA
        os.environ["SANDBOX_GEMMA_MODEL"] = EXPECTED_GEMMA
        os.environ["GLOBAL_RPS"] = "0.8"
        cls.prompts = load_module("test_prompts_2_offline", ROOT / "test-prompts_2.py")
        cls.evaluator = load_module("llm_metric_evaluator_offline", ROOT / "llm_metric_evaluator.py")

    def test_translation_model_alias(self):
        self.assertEqual(self.prompts.resolve_models(["gemma"]), [EXPECTED_GEMMA])

    def test_legacy_prompt_profile_matches_previous_gemma_run(self):
        self.assertEqual(
            [item["name"] for item in self.prompts.TRANSLATION_PROMPTS],
            [
                "original_broken",
                "json_contract",
                "structured_text",
                "few_shot",
                "minimal",
                "markdown",
                "enhanced_json",
            ],
        )

    def test_current_prompt_profile_is_still_available(self):
        self.assertEqual(
            [item["name"] for item in self.prompts.current_prompts.TRANSLATION_PROMPTS],
            [
                "BASELINE_LONG_RU",
                "structured_text",
                "minimal_json_schema",
                "array_optimized",
            ],
        )

    def test_translation_accepts_new_sandbox_model_id(self):
        model_id = "vendor/future-sandbox-model"
        self.assertEqual(self.prompts.resolve_models([model_id]), [model_id])

    def test_sandbox_rps_is_capped(self):
        self.assertEqual(self.prompts.GLOBAL_RPS, 0.2)

    def test_translation_sandbox_route(self):
        candidates = self.prompts.resolve_model_auth_candidates(EXPECTED_GEMMA)
        self.assertEqual(len(candidates), 1)
        endpoint, token, system_id, auth_mode, refresh_fn, label = candidates[0]
        self.assertEqual(endpoint, EXPECTED_ENDPOINT)
        self.assertEqual(token, "offline-test-token")
        self.assertEqual(system_id, "sanduser")
        self.assertEqual(auth_mode, "static")
        self.assertIsNone(refresh_fn)
        self.assertEqual(label, "sandbox")

    def test_translation_headers(self):
        client = self.prompts.LLMClient(
            EXPECTED_ENDPOINT,
            "offline-test-token",
            "sanduser",
            EXPECTED_GEMMA,
            request_delay=0,
            verify_ssl=False,
        )
        headers = client._build_headers()
        self.assertEqual(headers["Authorization"], "Bearer offline-test-token")
        self.assertEqual(headers["systemId"], "sanduser")

    def test_async_client_reuses_persistent_session(self):
        async def run_case():
            client = self.prompts.LLMClient(
                EXPECTED_ENDPOINT,
                "offline-test-token",
                "sanduser",
                EXPECTED_GEMMA,
                request_delay=0,
                verify_ssl=False,
            )
            first = await client._get_async_session()
            second = await client._get_async_session()
            self.assertIs(first, second)
            await client.close_async()
            self.assertTrue(first.closed)

        asyncio.run(run_case())

    def test_translation_request_retries_timeout_once(self):
        client = self.prompts.LLMClient(
            EXPECTED_ENDPOINT,
            "offline-test-token",
            "sanduser",
            EXPECTED_GEMMA,
            request_delay=0,
            verify_ssl=False,
        )
        response = mock.Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "OK"}}]
        }
        with mock.patch.object(
            client.session,
            "post",
            side_effect=[self.prompts.requests.Timeout("offline timeout"), response],
        ) as post:
            with mock.patch.object(client, "_throttle_sync"):
                with mock.patch.object(self.prompts.time, "sleep"):
                    content, raw, _ = client.chat_sync(
                        [{"role": "user", "content": "OK"}],
                        request_timeout=0.1,
                        timeout_retries=1,
                    )
        self.assertEqual(content, "OK")
        self.assertIn("choices", raw)
        self.assertEqual(post.call_count, 2)

    def test_fast_mode_uses_one_llm_call_per_translation(self):
        async def run_case():
            client = mock.Mock(model=EXPECTED_GEMMA)
            client.chat_async = mock.AsyncMock(
                return_value=("Готовый перевод", {"usage": {}}, 0.1)
            )
            loader = self.prompts.PromptLoader()
            evaluator = self.prompts.LLMEvaluator(client, loader, use_async=True)
            tester = self.prompts.TranslationTester(
                client, loader, evaluator, use_async=True
            )
            result = await tester.test_single_async(
                "case-1",
                loader.get_translation_prompts()[0],
                "Исходный текст",
                "ru",
                "en",
                "general",
                False,
            )
            return client, result

        self.assertFalse(self.prompts.ENABLE_QUALITY_EVAL)
        self.assertFalse(self.prompts.ENABLE_ERROR_DETECTION)
        client, result = asyncio.run(run_case())
        self.assertEqual(client.chat_async.await_count, 1)
        self.assertTrue(result.success)

    def test_transport_failure_detection(self):
        failed = mock.Mock(output_text="", raw_response={"error": "network unavailable"})
        successful = mock.Mock(output_text="translation", raw_response={})
        self.assertTrue(self.prompts.TranslationTester._is_transport_failure(failed))
        self.assertFalse(self.prompts.TranslationTester._is_transport_failure(successful))

    def test_preflight_timeout_is_transient_but_auth_error_is_not(self):
        client = mock.Mock(model=EXPECTED_GEMMA)
        timeout_result = self.prompts._preflight_result(
            client, None, {"error": "timeout"}
        )
        unauthorized_result = self.prompts._preflight_result(
            client, None, {"status_code": 401, "error": "unauthorized"}
        )
        self.assertEqual(timeout_result, (
            False,
            f"Preflight failed for model '{EXPECTED_GEMMA}': timeout",
            True,
        ))
        self.assertFalse(unauthorized_result[0])
        self.assertFalse(unauthorized_result[2])
        self.assertFalse(self.prompts.PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR)

    def test_console_messages_are_valid_utf8_text(self):
        source = (ROOT / "test-prompts_2.py").read_text(encoding="utf-8")
        self.assertIn("Выбрано моделей", source)
        self.assertIn("Таймаут запроса", source)
        self.assertFalse(any(0x80 <= ord(char) <= 0x9F for char in source))

    def test_metric_evaluator_sandbox_route(self):
        model = self.evaluator._resolve_sandbox_model_name("gemma")
        config = self.evaluator._build_sandbox_config(model)
        self.assertEqual(model, EXPECTED_GEMMA)
        self.assertEqual(config["endpoint"], EXPECTED_ENDPOINT)
        self.assertEqual(config["token"], "offline-test-token")
        self.assertEqual(config["system_id"], "sanduser")
        self.assertEqual(config["auth_mode"], "sandbox")

    def test_alfagen_oauth_route_and_token_request(self):
        response = mock.Mock()
        response.json.return_value = {"access_token": "oauth-test-token", "expires_in": 300}
        response.raise_for_status.return_value = None
        self.prompts.API_ACCESS_MODE = "oauth"
        self.prompts.ALFAGEN_CLIENT_SECRET = "offline-secret"
        self.prompts._OAUTH_ACCESS_TOKEN = ""
        self.prompts._OAUTH_TOKEN_EXPIRES_AT = 0.0
        try:
            with mock.patch.object(self.prompts.requests, "post", return_value=response) as post:
                candidate = self.prompts.resolve_model_auth_candidates(EXPECTED_GEMMA)[0]
            endpoint, token, system_id, auth_mode, refresh_fn, label = candidate
            self.assertEqual(endpoint, self.prompts.ALFAGEN_OAUTH_API_ENDPOINT)
            self.assertEqual(token, "oauth-test-token")
            self.assertEqual(system_id, "translator_api")
            self.assertEqual(auth_mode, "alfagen_oauth")
            self.assertTrue(callable(refresh_fn))
            self.assertEqual(label, "alfagen-oauth")
            self.assertEqual(post.call_args.kwargs["data"]["grant_type"], "client_credentials")
            self.assertEqual(post.call_args.kwargs["data"]["client_secret"], "offline-secret")
        finally:
            self.prompts.API_ACCESS_MODE = "sandbox"

    def test_metric_evaluator_alfagen_oauth_route(self):
        response = mock.Mock()
        response.json.return_value = {"access_token": "judge-oauth-token", "expires_in": 300}
        response.raise_for_status.return_value = None
        self.evaluator._OAUTH_ACCESS_TOKEN = ""
        self.evaluator._OAUTH_TOKEN_EXPIRES_AT = 0.0
        oauth_env = {
            "API_ACCESS_MODE": "oauth",
            "CORPORATE_CLIENT_ID": "translator_api",
            "CORPORATE_CLIENT_SECRET": "offline-secret",
        }
        with mock.patch.dict(os.environ, oauth_env, clear=False):
            with mock.patch.object(self.evaluator.requests, "post", return_value=response):
                config = self.evaluator._build_sandbox_config(EXPECTED_GEMMA)
        self.assertEqual(config["auth_mode"], "oauth")
        self.assertEqual(config["token"], "judge-oauth-token")
        self.assertEqual(config["system_id"], "translator_api")
        self.assertIn("agenapit.moscow.alfaintra.net", config["endpoint"])

    def test_metric_evaluator_retries_transient_timeout(self):
        expected = {"parsed": {"ok": True}}
        with mock.patch.object(
            self.evaluator,
            "call_llm_api",
            side_effect=[self.evaluator.requests.Timeout("offline timeout"), expected],
        ) as call:
            with mock.patch.object(self.evaluator.time, "sleep"):
                result = self.evaluator.call_llm_api_with_retry([], max_retries=1)
        self.assertEqual(result, expected)
        self.assertEqual(call.call_count, 2)

    def test_metric_evaluator_reuses_session_per_worker(self):
        response = mock.Mock(status_code=200)
        session = mock.Mock()
        session.post.return_value = response
        if hasattr(self.evaluator._HTTP_THREAD_LOCAL, "session"):
            del self.evaluator._HTTP_THREAD_LOCAL.session
        cfg = {
            "endpoint": EXPECTED_ENDPOINT,
            "token": "offline-test-token",
            "system_id": "sanduser",
            "verify_ssl": False,
            "timeout": 1,
            "auth_mode": "oauth",
        }
        with mock.patch.dict(os.environ, {"METRIC_GLOBAL_RPS": "0"}, clear=False):
            with mock.patch.object(self.evaluator.requests, "Session", return_value=session) as factory:
                self.evaluator._call_sandbox_once([], EXPECTED_GEMMA, cfg)
                self.evaluator._call_sandbox_once([], EXPECTED_GEMMA, cfg)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(session.post.call_count, 2)

    def test_removed_routes_are_absent(self):
        forbidden = (
            "open" + "router",
            "proxy" + "api",
            "gemma3-" + "27b-it",
        )
        for path in (ROOT / "test-prompts_2.py", ROOT / "llm_metric_evaluator.py"):
            source = path.read_text(encoding="utf-8")
            for marker in forbidden:
                self.assertNotIn(marker, source, f"{marker} remains in {path.name}")


if __name__ == "__main__":
    unittest.main()
