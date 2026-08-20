import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class ReportResilienceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["API_ACCESS_MODE"] = "sandbox"
        os.environ["SANDBOX_API_KEY"] = "offline-test-token"
        cls.prompts = load_module("test_prompts_2_report_test", ROOT / "test-prompts_2.py")
        cls.evaluator = load_module("llm_metric_evaluator_report_test", ROOT / "llm_metric_evaluator.py")

    def test_translation_report_keeps_full_source_and_output(self):
        source = "Длинный исходный текст: " + "А" * 180
        output = "Длинный перевод: " + "Б" * 190
        result = self.prompts.TranslationResult(
            test_id="case_1",
            prompt_name="few_shot",
            category="long",
            source_lang="ru",
            target_lang="tg",
            input_text=source,
            output_text=output,
            translation_latency=1.0,
            evaluation_latency=0.0,
            total_latency=1.0,
            input_tokens=10,
            output_tokens=10,
            quality_scores=self.prompts.QualityScores(),
            error_detection=self.prompts.ErrorDetection(),
            back_translation=None,
            success=True,
            has_critical_errors=False,
            timestamp="2026-08-07T00:00:00",
            raw_response={},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "translation_report.xlsx"
            self.prompts.ReportGenerator.generate_excel_report([result], [], str(output_path))
            details = pd.read_excel(output_path, sheet_name="Детали")

        self.assertEqual(details.loc[0, "Вход"], source)
        self.assertEqual(details.loc[0, "Выход"], output)

    def test_partial_judge_results_are_saved_and_excluded_from_average(self):
        model = "gemma"
        cases = {
            "case_1::few_shot": {
                "id": "case_1",
                "prompt_name": "few_shot",
                "category": "questions",
                "target_lang": "tg",
                "source_text": "Первый исходный текст",
                "translations": {model: "Первый перевод"},
                "latencies": {model: 1.0},
            },
            "case_2::few_shot": {
                "id": "case_2",
                "prompt_name": "few_shot",
                "category": "questions",
                "target_lang": "tg",
                "source_text": "Второй исходный текст",
                "translations": {model: "Второй перевод"},
                "latencies": {model: 2.0},
            },
        }
        cache = {
            "case_1::few_shot": {
                "parsed": {
                    "evaluations": {
                        model: {
                            "critical_errors_metric": 1,
                            "critical_errors_comment": "",
                            "numeric_information_metric": 1,
                            "numeric_information_comment": "",
                            "result_metric": 1,
                        }
                    }
                }
            }
        }
        failures = {"case_2::few_shot": "offline timeout"}

        raw = self.evaluator.collect_rows([model], cases, cache, failures)
        summary = self.evaluator.build_summary(raw)
        benchmark = self.evaluator.build_language_benchmark(raw)
        model_summary = self.evaluator.build_model_summary(raw)
        pivot = self.evaluator.build_case_pivot(raw)

        self.assertEqual(int(summary.loc[0, "Всего"]), 2)
        self.assertEqual(int(summary.loc[0, "Оценено judge"]), 1)
        self.assertEqual(float(summary.loc[0, "Покрытие judge, %"]), 50.0)
        self.assertEqual(float(summary.loc[0, "Результирующая (ср.)"]), 1.0)

        with tempfile.TemporaryDirectory() as temp_dir:
            xlsx_path = Path(temp_dir) / "partial.xlsx"
            json_path = Path(temp_dir) / "partial.json"
            self.evaluator.write_outputs(
                summary,
                benchmark,
                model_summary,
                raw,
                pivot,
                xlsx_path,
                json_path,
            )
            incomplete = pd.read_excel(xlsx_path, sheet_name="Не оценено")
            payload = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertEqual(len(incomplete), 1)
        self.assertEqual(incomplete.loc[0, "Статус judge"], "Не выполнено")
        self.assertEqual(incomplete.loc[0, "Ошибка judge"], "offline timeout")
        self.assertIsNone(payload["raw_rows"][1]["result_metric"])


if __name__ == "__main__":
    unittest.main()
