import argparse
import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset
from reward_fn import reward_unit_tests
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    return Dataset.from_list(lines)

def create_prompt_from_code(reference_code):
    """Generate a basic prompt from the reference function name."""
    match = re.search(r"def (\w+)\(", reference_code)
    if match:
        fn = match.group(1)
        return f"Write a Python function named {fn} that satisfies the provided tests."
    return "Write a Python function to satisfy the provided tests."

def make_prompt(example):
    prompt = example.get("prompt", "").strip()
    if not prompt:
        prompt = create_prompt_from_code(example.get("reference", ""))
    return prompt

def main(args):
    ds = load_jsonl(args.eval_data)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model     = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True)

    successes = 0
    total = 0

    for i, ex in enumerate(ds):
        prompt = make_prompt(ex)
        if not prompt:
            print(f"Skipping empty prompt at index {i}")
            continue

        # Tokenize with attention mask
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask

        # Generate
        outs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=256,
            num_return_sequences=args.n,
            do_sample=True,
            temperature=0.7,
        )

        # Decode completions
        prompt_len = input_ids.shape[-1]
        completions = [
            tokenizer.decode(o[prompt_len:], skip_special_tokens=True).strip()
            for o in outs
        ]

        # Score with unit tests
        tests = ex.get("tests", [])
        scores = reward_unit_tests(completions, tests, timeout=3)
        if not isinstance(scores, (list, tuple)):
            print(f"Warning: reward_unit_tests return invalid scores at index {i}")
            continue

        best = max(scores)
        if best == len(tests):
            successes += 1
        total += 1

    if total == 0:
        print("No valid examples to evaluate.")
    else:
        rate = successes / total
        print(f"Solve rate: {successes} / {total} => {rate:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True,
                        help="Path to local model/tokenizer dir")
    parser.add_argument("--eval_data", required=True,
                        help="Path to JSONL evaluation data")
    parser.add_argument("--n", type=int, default=8,
                        help="Number of generations per prompt")
    args = parser.parse_args()
    main(args)
