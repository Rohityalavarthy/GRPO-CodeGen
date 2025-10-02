import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig
import re

def create_prompt_from_code(reference_code):
    """Create a natural language prompt from reference code"""
    # Extract function name
    func_match = re.search(r'def (\w+)\(', reference_code)
    if func_match:
        func_name = func_match.group(1)
        # Create a basic prompt
        return f"Write a Python function named {func_name} that implements the required functionality."
    else:
        return "Write a Python function to solve the given problem."

def fix_dataset(dataset):
    """Fix the dataset by adding proper prompts"""
    def add_prompts(examples):
        prompts = []
        for ref in examples['reference']:
            prompt = create_prompt_from_code(ref)
            prompts.append(prompt)
        examples['prompt'] = prompts
        return examples
    
    return dataset.map(add_prompts, batched=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    # Load dataset
    dataset = load_dataset("json", data_files=args.train_data, split="train")
    
    # FIX: Add proper prompts to the dataset
    dataset = fix_dataset(dataset)
    
    # Filter out empty prompts or references (now should have valid prompts)
    dataset = dataset.filter(lambda x: x["prompt"].strip() != "" and x["reference"].strip() != "")
    
    print(f"Dataset size after fixing and filtering: {len(dataset)}")
    print(f"Sample prompt: {dataset[0]['prompt']}")
    print(f"Sample reference: {dataset[0]['reference'][:100]}...")
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty after processing!")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    # Reward function
    def reward_fn(completions, prompts=None, **kwargs):
        rewards = []
        batch = kwargs.get('batch', {})
        references = batch.get('reference', [])
        
        for i, completion in enumerate(completions):
            if isinstance(completion, dict):
                generated_text = completion.get('content', completion.get('text', str(completion)))
            else:
                generated_text = str(completion)
            
            if i < len(references):
                ref_text = references[i]
                # Simple exact match reward
                reward = 1.0 if generated_text.strip() == ref_text.strip() else 0.0
            else:
                reward = 0.0
                
            rewards.append(reward)
        
        return rewards

    # GRPO configuration
    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,  # Start small
        learning_rate=5e-5,
        logging_steps=10,
        save_strategy="steps",
        save_steps=50,
        max_steps=50,
        remove_unused_columns=False,
        max_completion_length=128,
        max_prompt_length=128,
        num_generations=2,  # Reduced for faster training
        gradient_accumulation_steps=2,
    )

    # Create trainer
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # Train
    print("Starting GRPO training...")
    trainer.train()

    # Save
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Training completed! Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()
