"""
Dataset Builder — конвертує raw.json у валідний JSONL-датасет
з форматом messages (System, User, Assistant) та виконує валідацію.
"""

import json
import os
import sys

RAW_FILE = "raw.json"
OUTPUT_FILE = "valid_dataset.jsonl"
REQUIRED_ROLES = ("system", "user", "assistant")
MIN_ASSISTANT_WORDS = 5


def validate_item(index: int, item: dict) -> list[str]:
    """Перевіряє один діалог. Повертає список помилок."""
    errors = []

    if not isinstance(item, dict):
        return [f"Рядок {index}: елемент не є об'єктом JSON."]

    # Перевірка наявності всіх трьох ролей
    missing = [role for role in REQUIRED_ROLES if not item.get(role)]
    if missing:
        errors.append(
            f"Рядок {index}: відсутні або порожні ролі: {', '.join(missing)}."
        )

    # Перевірка довжини відповіді асистента
    assistant_text = item.get("assistant") or ""
    word_count = len(assistant_text.split())
    if assistant_text and word_count < MIN_ASSISTANT_WORDS:
        # Вимога завдання: саме такий формат попередження
        print(f"Warning: Занадто коротка відповідь у рядку {index}")

    return errors


def main():
    if not os.path.exists(RAW_FILE):
        sys.exit(f"Помилка: файл {RAW_FILE} не знайдено.")

    with open(RAW_FILE, "r", encoding="utf-8") as fh:
        raw_data = json.load(fh)

    if not isinstance(raw_data, list):
        sys.exit("Помилка: raw.json має містити масив діалогів.")

    valid_lines = []
    errors_total = 0

    for idx, item in enumerate(raw_data, start=1):
        errors = validate_item(idx, item)
        if errors:
            errors_total += len(errors)
            for err in errors:
                print(f"Error: {err}")
            # Невалідні записи не потрапляють у фінальний датасет
            continue

        messages = [
            {"role": role, "content": item[role].strip()}
            for role in REQUIRED_ROLES
        ]
        valid_lines.append({"messages": messages})

    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        for record in valid_lines:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n=== РЕЗУЛЬТАТ ВАЛІДАЦІЇ ===")
    print(f"Всього діалогів у {RAW_FILE}: {len(raw_data)}")
    print(f"Валідних записів: {len(valid_lines)}")
    print(f"Помилок структури: {errors_total}")
    print(f"Створено файл: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
