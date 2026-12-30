import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np
import json
import os
import math
import time

# Protocol Configuration
MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B"
]
PRECISIONS = ["fp16", "int8", "int4"]
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
CONTEXT_LENGTH = 2048
STRIDE = 512
SEED = 42

def setup_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(model_name, precision):
    print(f"\n--- Loading {model_name} in {precision.upper()} precision ---")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    kwargs = {"device_map": "auto"}
    if precision == "fp16":
        kwargs["torch_dtype"] = torch.float16
    elif precision == "int8":
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        except ImportError:
            kwargs["load_in_8bit"] = True
    elif precision == "int4":
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
        except ImportError:
            kwargs["load_in_4bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer

def evaluate_perplexity(model, tokenizer, encodings, num_bytes):
    """
    Evaluates perplexity using sliding window protocol (stride=512, max_length=2048).
    """
    max_length = CONTEXT_LENGTH
    stride = STRIDE
    seq_len = encodings.input_ids.size(1)

    nll_sum = 0.0
    total_tokens = 0
    prev_end_loc = 0

    device = next(model.parameters()).device

    print(f"Evaluating sequence length: {seq_len} tokens with stride {stride}...")

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # exact number of new tokens to score (no overlap)

        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        # Exact count of tokens included in Hugging Face's internally shifted CE mean
        valid_tokens = (target_ids[:, 1:] != -100).sum().item()
        if valid_tokens == 0:
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
            continue

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            nll_sum += outputs.loss.item() * valid_tokens

        total_tokens += valid_tokens
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    cross_entropy = nll_sum / total_tokens
    perplexity = math.exp(cross_entropy)
    bits_per_byte = (nll_sum / math.log(2)) / num_bytes

    return {
        "cross_entropy": cross_entropy,
        "perplexity": perplexity,
        "bits_per_byte": bits_per_byte,
        "total_tokens": total_tokens
    }

def main():
    setup_seed(SEED)

    # 1. Load Dataset
    print("Loading WikiText-2 raw test dataset...")
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="test")
    text = "\n\n".join(dataset["text"])
    num_bytes = len(text.encode("utf-8"))

    results = []

    # 2. Evaluation Matrix
    for model_name in MODELS:
        for precision in PRECISIONS:
            try:
                start_time = time.time()
                model, tokenizer = load_model_and_tokenizer(model_name, precision)

                # Tokenize text
                encodings = tokenizer(text, return_tensors="pt")

                metrics = evaluate_perplexity(model, tokenizer, encodings, num_bytes)
                elapsed = time.time() - start_time

                result_entry = {
                    "model": model_name,
                    "precision": precision,
                    "cross_entropy": metrics["cross_entropy"],
                    "perplexity": metrics["perplexity"],
                    "bits_per_byte": metrics["bits_per_byte"],
                    "total_tokens": metrics["total_tokens"],
                    "evaluation_time_sec": elapsed
                }
                results.append(result_entry)
                print(f"Results for {model_name} ({precision}): PPL = {metrics['perplexity']:.4f}, CE = {metrics['cross_entropy']:.4f}, BPB = {metrics['bits_per_byte']:.4f}")

                # Cleanup VRAM
                del model
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error evaluating {model_name} at {precision}: {e}")
                results.append({
                    "model": model_name,
                    "precision": precision,
                    "error": str(e)
                })

    # Save results
    os.makedirs("result", exist_ok=True)
    output_path = "result/perplexity_audit_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\nEvaluation complete! Results saved to {output_path}")

if __name__ == "__main__":
    main()
