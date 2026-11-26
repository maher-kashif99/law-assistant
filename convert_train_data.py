"""Convert train_0.jsonl into the prompt/completion format expected by train.py.

train.py tokenize_example() reads example["prompt"] and example["completion"].
train_0.jsonl uses richer fields (enhanced_prompt / enhanced_completion), so we
map those -> prompt/completion, falling back to prompt/answer.
"""
import json
from pathlib import Path

SRC = Path("train_0.jsonl")
OUT = Path("data") / "training_data_law_qa.jsonl"


def convert():
    if not SRC.exists():
        raise FileNotFoundError(f"{SRC} not found")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with SRC.open("r", encoding="utf-8") as fin, OUT.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            prompt = ex.get("enhanced_prompt") or ex.get("prompt", "")
            completion = ex.get("enhanced_completion") or ex.get("answer", "")

            if not prompt or not completion:
                skipped += 1
                continue

            fout.write(json.dumps({"prompt": prompt, "completion": completion}, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} records to {OUT} (skipped {skipped})")


if __name__ == "__main__":
    convert()
