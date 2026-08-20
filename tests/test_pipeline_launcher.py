import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_pipeline


class PipelineLauncherTest(unittest.TestCase):
    def test_token_normalization(self):
        token = "12345678-1234-1234-1234-1234567890ab"
        self.assertEqual(run_pipeline.normalize_sandbox_token(token), token)
        self.assertEqual(run_pipeline.normalize_sandbox_token(f"Bearer {token}"), token)
        self.assertEqual(run_pipeline.normalize_sandbox_token(f"'{{{token}}}'"), token)

    def test_invalid_token_is_rejected_before_run(self):
        with self.assertRaises(run_pipeline.PipelineError):
            run_pipeline.normalize_sandbox_token("not-a-sandbox-uuid")

    def test_model_aliases_and_custom_ids(self):
        self.assertEqual(
            run_pipeline.parse_models("gemma, vendor/custom-model, gemma"),
            [run_pipeline.DEFAULT_MODEL, "vendor/custom-model"],
        )

    def test_all_models_expands_to_sandbox_ids(self):
        self.assertEqual(
            run_pipeline.parse_models("all"),
            list(run_pipeline.MODEL_ALIASES.values()),
        )

    def test_sample_size(self):
        self.assertEqual(run_pipeline.normalize_sample_size("все"), "all")
        self.assertEqual(run_pipeline.normalize_sample_size("12"), "12")
        with self.assertRaises(run_pipeline.PipelineError):
            run_pipeline.normalize_sample_size("0")

    def test_child_env_uses_only_sandbox_token(self):
        with mock.patch.dict(os.environ, {"CORPORATE_API_KEY": "old-token"}, clear=False):
            env = run_pipeline.build_child_env(
                "sandbox-token",
                [run_pipeline.DEFAULT_MODEL],
                run_pipeline.DEFAULT_MODEL,
                Path("dataset.xlsx"),
                "all",
                {"SANDBOX_VERIFY_SSL": "false"},
            )
        self.assertEqual(env["SANDBOX_API_KEY"], "sandbox-token")
        self.assertNotIn("CORPORATE_API_KEY", env)
        self.assertEqual(env["API_ACCESS_MODE"], "sandbox")
        self.assertEqual(env["GLOBAL_RPS"], "0.2")
        self.assertEqual(env["ASYNC_BATCH_SIZE"], "1")

    def test_child_env_supports_oauth_without_sandbox_token(self):
        env = run_pipeline.build_child_env(
            None,
            [run_pipeline.DEFAULT_MODEL],
            run_pipeline.DEFAULT_MODEL,
            Path("dataset.xlsx"),
            "5",
            {},
            access_mode="oauth",
            oauth_client_id="translator_api",
            oauth_client_secret="offline-secret",
            prompt_profile="legacy",
            speed_profile="fast",
            enable_inline_evaluation=False,
        )
        self.assertEqual(env["API_ACCESS_MODE"], "oauth")
        self.assertEqual(env["CORPORATE_CLIENT_ID"], "translator_api")
        self.assertEqual(env["CORPORATE_CLIENT_SECRET"], "offline-secret")
        self.assertEqual(env["CORPORATE_MODEL"], run_pipeline.DEFAULT_MODEL)
        self.assertEqual(env["PROMPT_PROFILE"], "legacy")
        self.assertEqual(env["GLOBAL_RPS"], "1.0")
        self.assertEqual(env["ASYNC_BATCH_SIZE"], "2")
        self.assertEqual(env["REQUEST_TIMEOUT"], "120")
        self.assertEqual(env["REQUEST_TIMEOUT_RETRIES"], "0")
        self.assertEqual(env["PREFLIGHT_REQUEST_TIMEOUT"], "30")
        self.assertEqual(env["PREFLIGHT_CONTINUE_ON_TRANSIENT_ERROR"], "false")
        self.assertEqual(env["ENABLE_QUALITY_EVAL"], "false")
        self.assertEqual(env["ENABLE_ERROR_DETECTION"], "false")
        self.assertEqual(env["PIPELINE_METRIC_WORKERS"], "2")
        self.assertEqual(env["PIPELINE_METRIC_MAX_RETRIES"], "0")
        self.assertNotIn("SANDBOX_API_KEY", env)

    def test_saved_config_contains_no_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            config = {
                "created_at": "2026-07-30T12:00:00",
                "dataset": Path("dataset.xlsx"),
                "metrics_docx": Path("metrics.docx"),
                "models": [run_pipeline.DEFAULT_MODEL],
                "judge_model": run_pipeline.DEFAULT_MODEL,
                "sample_size": "5",
                "run_metrics": True,
                "inline_evaluation": False,
                "run_dir": run_dir,
                "access_mode": "oauth",
                "oauth_client_id": "translator_api",
                "api_endpoint": "https://oauth.example/api",
            }
            run_pipeline.save_run_config(config, "completed")
            raw = (run_dir / "run_config.json").read_text(encoding="utf-8")
            payload = json.loads(raw)
            self.assertEqual(payload["status"], "completed")
            self.assertFalse(payload["inline_evaluation"])
            self.assertNotIn("token", raw.lower())
            self.assertNotIn("api_key", raw.lower())

    def test_execute_pipeline_runs_both_stages_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            run_dir = root / "results" / "run_test"
            project.mkdir()
            run_dir.mkdir(parents=True)
            dataset = root / "dataset.xlsx"
            metrics = root / "metrics.docx"
            dataset.write_bytes(b"offline dataset placeholder")
            metrics.write_bytes(b"offline metrics placeholder")

            (project / "test-prompts_2.py").write_text(
                "from pathlib import Path\n"
                "Path('translation_test_llm_report_fake.xlsx').write_text('ok', encoding='utf-8')\n"
                "Path('translation_test_llm_results_fake.json').write_text('{}', encoding='utf-8')\n"
                "print('stage one complete')\n",
                encoding="utf-8",
            )
            (project / "llm_metric_evaluator.py").write_text(
                "import argparse\n"
                "from pathlib import Path\n"
                "p=argparse.ArgumentParser()\n"
                "p.add_argument('--input-dir'); p.add_argument('--report-glob')\n"
                "p.add_argument('--metrics-docx'); p.add_argument('--cache-file')\n"
                "p.add_argument('--output-xlsx'); p.add_argument('--output-json')\n"
                "p.add_argument('--sleep-seconds'); p.add_argument('--workers')\n"
                "p.add_argument('--max-retries'); a=p.parse_args()\n"
                "Path(a.output_xlsx).write_text('ok', encoding='utf-8')\n"
                "Path(a.output_json).write_text('{}', encoding='utf-8')\n"
                "Path(a.cache_file).write_text('{}', encoding='utf-8')\n"
                "print('stage two complete')\n",
                encoding="utf-8",
            )

            config = {
                "dataset": dataset,
                "metrics_docx": metrics,
                "models": [run_pipeline.DEFAULT_MODEL],
                "judge_model": run_pipeline.DEFAULT_MODEL,
                "sample_size": "2",
                "run_metrics": True,
                "run_dir": run_dir,
                "access_mode": "oauth",
                "oauth_client_id": "translator_api",
            }
            with mock.patch.object(run_pipeline, "PROJECT_DIR", project):
                run_pipeline.execute_pipeline(config, None, {}, "offline-secret")

            self.assertTrue((run_dir / "translation_test_llm_report_fake.xlsx").exists())
            self.assertTrue((run_dir / "llm_metric_judgement.xlsx").exists())
            self.assertTrue((run_dir / "llm_metric_judgement.json").exists())
            log_text = (run_dir / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("stage one complete", log_text)
            self.assertIn("stage two complete", log_text)
            self.assertNotIn("offline-secret", log_text)


if __name__ == "__main__":
    unittest.main()
