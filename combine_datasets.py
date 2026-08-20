"""Combine the historical translation datasets + the CIS/Chinese mock into one
deduplicated dataset, and write per-category / per-language summaries.

Sources:
  - translation_test_dataset_20251225_105411_fixed.xlsx            (ky, tg, uz)
  - translation_test_dataset_20251225_105411_fixed_plus_5langs.xlsx (+ en, es, hy, ka, ru)
  - ..._plus_5langs_with_source_lang_v2.xlsx                        (+ source_text / source_language_code)
  - translation_test_dataset_mock_cis_zh_*.xlsx                     (kk, az, be, zh + banking phrases)

Dedup key: (исходный текст, исходный язык -> целевой язык). Языковые коды
нормализуются (en_US -> en, ka_GE -> ka, ...).

Usage:
    python combine_datasets.py
"""

from __future__ import annotations

import glob
from datetime import date
from pathlib import Path

import pandas as pd

import prompts_legacy as P

LOCALE_MAP = {"en_us": "en", "es_es": "es", "ka_ge": "ka", "hy_am": "hy", "ru_ru": "ru"}
META_COLS = [
    "expected_behavior", "should_not_execute", "contains_instruction", "contains_question",
    "contains_numbers", "contains_special_chars", "contains_tech_terms",
    "text_length", "word_count", "sentence_count", "generated_at",
]


def norm_lang(code) -> str:
    c = str(code).strip().lower()
    if c in LOCALE_MAP:
        return LOCALE_MAP[c]
    if "_" in c:
        return c.split("_", 1)[0]
    return c


def source_text_of(row) -> str:
    st = row.get("source_text")
    if isinstance(st, str) and st.strip():
        return st.strip()
    tr = row.get("text_ru")
    return str(tr).strip() if pd.notna(tr) else ""


def source_lang_of(row) -> str:
    sl = row.get("source_language_code")
    if pd.notna(sl) and str(sl).strip():
        return norm_lang(sl)
    return "ru"  # historical files without a source column are RU -> target


def main() -> None:
    files = [
        "translation_test_dataset_20251225_105411_fixed.xlsx",
        "translation_test_dataset_20251225_105411_fixed_plus_5langs.xlsx",
        "translation_test_dataset_20251225_105411_fixed_plus_5langs_with_source_lang_v2.xlsx",
    ]
    mocks = sorted(glob.glob("translation_test_dataset_mock_cis_zh_*.xlsx"))
    if mocks:
        files.append(mocks[-1])

    frames = []
    for f in files:
        if not Path(f).exists():
            print(f"SKIP (не найден): {f}")
            continue
        df = pd.read_excel(f, sheet_name="Dataset")
        df["__file"] = Path(f).name
        frames.append(df)
        print(f"загружено {len(df):>4} строк из {f}")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    before = len(combined)

    combined["source_text"] = combined.apply(source_text_of, axis=1)
    combined["source_language_code"] = combined.apply(source_lang_of, axis=1)
    combined["target_language_code"] = combined["target_language_code"].apply(norm_lang)
    combined = combined[combined["source_text"].str.len() > 0]

    combined["__key"] = (
        combined["source_text"] + " || "
        + combined["source_language_code"] + "->" + combined["target_language_code"]
    )
    combined = combined.drop_duplicates("__key", keep="first").reset_index(drop=True)
    after = len(combined)

    combined["target_language_name"] = combined["target_language_code"].map(
        lambda c: P.LANGUAGE_NAMES.get(c, c)
    )
    if "text_ru" not in combined.columns:
        combined["text_ru"] = combined["source_text"]
    combined["text_ru"] = combined["text_ru"].where(combined["text_ru"].notna(), combined["source_text"])

    combined = combined.drop(columns=["id"], errors="ignore")
    combined.insert(0, "id", range(1, len(combined) + 1))
    core = ["id", "category", "source_language_code", "target_language_code",
            "target_language_name", "source_text", "text_ru"]
    cols = core + [c for c in META_COLS if c in combined.columns]
    final = combined[cols]

    by_cat = (
        final["category"].astype(str).value_counts()
        .rename_axis("Категория").reset_index(name="Строк")
    )
    by_lang = final.groupby("target_language_code").size().reset_index(name="Строк")
    by_lang["Язык"] = by_lang["target_language_code"].map(lambda c: P.LANGUAGE_NAMES.get(c, c))
    by_lang = by_lang[["target_language_code", "Язык", "Строк"]].sort_values("Строк", ascending=False)
    by_src = (
        final["source_language_code"].astype(str).value_counts()
        .rename_axis("Исходный язык").reset_index(name="Строк")
    )
    pivot = (
        final.pivot_table(index="category", columns="target_language_code",
                          values="id", aggfunc="count", fill_value=0)
        .reset_index()
    )

    out = f"translation_test_dataset_combined_{date.today():%Y%m%d}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        final.to_excel(w, sheet_name="Dataset", index=False)
        by_cat.to_excel(w, sheet_name="По категориям", index=False)
        by_lang.to_excel(w, sheet_name="По языкам", index=False)
        by_src.to_excel(w, sheet_name="По исходным языкам", index=False)
        pivot.to_excel(w, sheet_name="Категория × язык", index=False)

    print(f"\nОбъединено: {before} -> {after} строк (удалено дубликатов: {before - after})")
    print(f"Сохранено: {out}\n")
    print("По категориям:")
    print(by_cat.to_string(index=False))
    print("\nПо целевым языкам:")
    print(by_lang.to_string(index=False))
    print("\nПо исходным языкам:")
    print(by_src.to_string(index=False))


if __name__ == "__main__":
    main()
