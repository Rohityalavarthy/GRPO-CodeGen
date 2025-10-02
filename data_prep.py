import argparse
import json
from datasets import load_dataset
from pathlib import Path


def format_mbpp(record):
    # MBPP records often have `prompt`, `canonical_solution`, `test` fields.
    prompt = record.get('prompt') or record.get('question') or ''
    tests = record.get('test') or record.get('tests') or []
    # Some MBPP variants put tests as a single string; normalize to list of assert lines.
    if isinstance(tests, str):
        tests = [ln.strip() for ln in tests.split('') if ln.strip()]
    return {'id': record.get('task_id') or record.get('id') or None,
            'prompt': prompt,
            'tests': tests,
            'reference': record.get('canonical_solution') or record.get('code')}


def main(output, split_ratio=0.9):
    # Prefer official MBPP variants; try multiple ids to be robust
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
        raise RuntimeError('Could not load MBPP dataset automatically. Please download MBPP and provide a local JSON.')

    items = [format_mbpp(r) for r in ds]
    # write all to a single jsonl (you can split externally)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        for it in items:
            json.dump(it, f)
            f.write('')
    print(f'Wrote {len(items)} examples to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    main(args.out)   