from pathlib import Path

from src.config import PROJECT_ROOT, DATA_DIR

# Training dataset and output locations
DEFAULT_TRAINING_DATASET = "Combined Legal Sections"
TRAINING_DATA_DIR = DATA_DIR
TRAINING_OUTPUT_DIR = PROJECT_ROOT / "trained_models"

# Base model for fine-tuning.
# If you want to train a real local model, change this to a valid model identifier
# or local folder path containing a Transformers-compatible model.
# Example: --base-model gpt2
# Example: --base-model C:/path/to/local/model
BASE_MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Default training hyperparameters and optimizer configuration
TRAINING_ARGS = {
    "output_dir": str(TRAINING_OUTPUT_DIR / "qwen_law_finetune"),
    "overwrite_output_dir": True,
    "num_train_epochs": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_steps": 50,
    "logging_steps": 20,
    "save_steps": 200,
    "save_total_limit": 2,
    "evaluation_strategy": "no",
    "fp16": True,
    "optim": "adamw_torch",
    "report_to": "none",
    "gradient_checkpointing": True,
    "dataloader_num_workers": 2,
    "bf16": False,
}

# LoRA adapter configuration for parameter-efficient fine-tuning.
# Set use_lora=False in the training script to skip LoRA.
LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "bias": "none",
    # These target modules are commonly used in Qwen-like transformer blocks.
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}

# Maximum token length for the combined prompt + completion sequence.
MAX_SEQ_LENGTH = 1024
