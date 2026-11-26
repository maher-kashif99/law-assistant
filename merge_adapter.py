"""Merge a trained LoRA adapter into the base Qwen model for standalone use."""
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH = Path("trained_models/qwen_law_finetune_v2")  # <- adapter from Colab
OUTPUT_PATH = Path("trained_models/qwen_law_merged")         # <- merged output

print("Loading base model + tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)

print(f"Loading LoRA adapter from: {ADAPTER_PATH}")
if not ADAPTER_PATH.exists():
    raise FileNotFoundError(f"Adapter not found: {ADAPTER_PATH}. Download it from Colab first.")

model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))

print("Merging adapter weights into base model...")
model = model.merge_and_unload()

print(f"Saving merged model to: {OUTPUT_PATH}")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(OUTPUT_PATH))
tokenizer.save_pretrained(str(OUTPUT_PATH))
print("Merge complete. You can now convert to GGUF and load into LM Studio.")
