# data_prep.py
import argparse
import json
import random
from datasets import load_dataset
from pathlib import Path


def format_mbpp(record):
    prompt = record.get('prompt') or record.get('question') or ''
    tests = record.get('test') or record.get('tests') or []
    if isinstance(tests, str):
        tests = [ln.strip() for ln in tests.split('\n') if ln.strip()]
    return {
        'id': record.get('task_id') or record.get('id'),
        'prompt': prompt,
        'tests': tests,
        'reference': record.get('canonical_solution') or record.get('code')
    }


def main(out_dir, split_ratio=0.9):
    possible_ids = [
        ('google/mbpp', None),
        ('mbpp', None),
        ('code_rag_bench/mbpp', None)
    ]
    ds = None
    for did, _ in possible_ids:
        try:
            ds = load_dataset(did, split='train')
            print('Loaded dataset:', did)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Could not load MBPP dataset. Please download it manually.")

    items = [format_mbpp(r) for r in ds]
    random.shuffle(items)

    split_idx = int(len(items) * split_ratio)
    train_items = items[:split_idx]
    valid_items = items[split_idx:]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(out_path / "mbpp_train.jsonl", "w") as f:
        for it in train_items:
            json.dump(it, f)
            f.write("\n")

    with open(out_path / "mbpp_valid.jsonl", "w") as f:
        for it in valid_items:
            json.dump(it, f)
            f.write("\n")

    print(f"Wrote {len(train_items)} train and {len(valid_items)} valid examples to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--split_ratio", type=float, default=0.9, help="Train split ratio")
    args = parser.parse_args()
    main(args.out_dir, args.split_ratio)
