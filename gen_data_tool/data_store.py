import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "dataset" / "dpo_annotated.jsonl"


def load_annotated():
    records = []
    if DATA_FILE.exists():
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return records


def add_annotation(prompt, chosen_answer, rejected_answer):
    record = {
        "chosen": [
            {"content": prompt, "role": "user"},
            {"content": chosen_answer, "role": "assistant"}
        ],
        "rejected": [
            {"content": prompt, "role": "user"},
            {"content": rejected_answer, "role": "assistant"}
        ]
    }
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def export_dpo(records):
    lines = []
    for r in records:
        lines.append(json.dumps(r, ensure_ascii=False))
    return "\n".join(lines)


def clear_annotated():
    if DATA_FILE.exists():
        DATA_FILE.write_text("", encoding="utf-8")
