
import argparse
import inspect
from pathlib import Path
from src.law_database import save_training_corpus
from src.training_config import (
    BASE_MODEL_NAME,
    DEFAULT_TRAINING_DATASET,
    LORA_CONFIG,
    MAX_SEQ_LENGTH,
    TRAINING_ARGS,
    TRAINING_DATA_DIR,
    TRAINING_OUTPUT_DIR,
)


def _require_package(package_name: str, install_hint: str = "pip install -r requirements-training.txt"):
    try:
        __import__(package_name)
    except ImportError as exc:
        raise ImportError(
            f"Missing required package '{package_name}'. Install dependencies with: {install_hint}"
        ) from exc


def _import_torch():
    _require_package("torch")
    import torch
    return torch


def _import_dataset_loader():
    _require_package("datasets")
    from datasets import load_dataset
    return load_dataset


def _import_transformers():
    _require_package("transformers")
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        TrainingArguments,
        Trainer,
    )
    return AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, TrainingArguments, Trainer


def _import_peft_helpers():
    try:
        from peft import LoraConfig, get_peft_model
        try:
            from peft import prepare_model_for_kbit_training
        except ImportError:
            from peft import prepare_model_for_int8_training as prepare_model_for_kbit_training
        return LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError:
        return None, None, None


def build_data_file(dataset_name: str) -> Path:
    safe_name = dataset_name.lower().replace(" ", "_")
    return TRAINING_DATA_DIR / f"training_data_{safe_name}.jsonl"


def prepare_training_data(dataset_name: str) -> Path:
    data_file = build_data_file(dataset_name)
    if not data_file.exists():
        print(f"Generating training JSONL for dataset '{dataset_name}'...")
        output_paths = save_training_corpus(dataset_name)
        print("Saved training data:")
        for path in output_paths:
            print(f" - {path}")
    else:
        print(f"Using existing training file: {data_file}")
    return data_file


def build_prompt(prompt_text: str, completion_text: str) -> str:
    return f"{prompt_text}{completion_text}"


def tokenize_example(example, tokenizer, max_length: int):
    prompt = example["prompt"]
    completion = example["completion"]

    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"]
    completion_max_length = max(1, max_length - len(prompt_ids) - 1)
    completion_ids = tokenizer(
        completion,
        truncation=True,
        max_length=completion_max_length,
        add_special_tokens=False,
    )["input_ids"]

    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token id.")

    input_ids = prompt_ids + completion_ids + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt_ids) + completion_ids + [tokenizer.eos_token_id]

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def prepare_dataset(data_file: Path, tokenizer, max_length: int):
    load_dataset = _import_dataset_loader()
    raw_dataset = load_dataset("json", data_files={"train": str(data_file)}, split="train")

    def preprocess(examples):
        results = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        for prompt, completion in zip(examples["prompt"], examples["completion"]):
            tokenized = tokenize_example(
                {"prompt": prompt, "completion": completion}, tokenizer, max_length
            )
            results["input_ids"].append(tokenized["input_ids"])
            results["attention_mask"].append(tokenized["attention_mask"])
            results["labels"].append(tokenized["labels"])
        return results

    tokenized_dataset = raw_dataset.map(
        preprocess,
        batched=True,
        remove_columns=raw_dataset.column_names,
    )
    return tokenized_dataset


def load_model_and_tokenizer(base_model: str, use_lora: bool, adapter_path: str | None = None):
    AutoModelForCausalLM, AutoTokenizer, _, _, _ = _import_transformers()
    torch = _import_torch()
    LoraConfig, get_peft_model, prepare_model_for_int8_training = _import_peft_helpers()

    print(f"Loading tokenizer from: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model from: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if use_lora:
        if LoraConfig is None:
            raise RuntimeError(
                "PEFT is not installed. Install with 'pip install peft' to use LoRA."
            )

        if adapter_path:
            from peft import PeftModel

            adapter_path = Path(adapter_path)
            if not adapter_path.exists():
                raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
            print(f"Loading existing LoRA adapter from: {adapter_path}")
            model = PeftModel.from_pretrained(model, str(adapter_path))
            print("Continuing fine-tuning from existing adapter.")
        else:
            print("Preparing the model for LoRA fine-tuning...")
            model = prepare_model_for_int8_training(model)
            lora_config = LoraConfig(
                r=LORA_CONFIG["r"],
                lora_alpha=LORA_CONFIG["lora_alpha"],
                target_modules=LORA_CONFIG["target_modules"],
                lora_dropout=LORA_CONFIG["lora_dropout"],
                bias=LORA_CONFIG["bias"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

    return model, tokenizer


def train(args):
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, TrainingArguments, Trainer = _import_transformers()
    torch = _import_torch()

    if args.data_file:
        data_file = Path(args.data_file)
        if not data_file.exists():
            raise FileNotFoundError(f"Training data file not found: {data_file}")
        print(f"Using training data file: {data_file}")
    else:
        data_file = prepare_training_data(args.dataset)
    model, tokenizer = load_model_and_tokenizer(args.base_model, args.use_lora, adapter_path=args.adapter)
    train_dataset = prepare_dataset(data_file, tokenizer, args.max_seq_length)

    training_kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "fp16": args.fp16 and torch.cuda.is_available(),
        "bf16": args.bf16 and torch.cuda.is_available(),
        "optim": args.optim,
        "report_to": args.report_to,
        "gradient_checkpointing": args.gradient_checkpointing,
        "dataloader_num_workers": args.dataloader_num_workers,
    }
    strategy_key = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    if "overwrite_output_dir" in inspect.signature(TrainingArguments).parameters:
        training_kwargs["overwrite_output_dir"] = args.overwrite_output_dir
    training_kwargs[strategy_key] = args.evaluation_strategy
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            label_pad_token_id=-100,
            pad_to_multiple_of=8 if torch.cuda.is_available() else None,
        ),
    )

    print("Starting training...")
    trainer.train()
    print("Saving final model...")
    trainer.save_model(args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a causal LLM on Pakistan law training data.")
    parser.add_argument("--base-model", default=BASE_MODEL_NAME, help="Base model name or local path for training.")
    parser.add_argument("--output-dir", default=str(TRAINING_OUTPUT_DIR / "qwen_law_finetune"), help="Directory where the fine-tuned model will be saved.")
    parser.add_argument("--overwrite-output-dir", action="store_true", default=TRAINING_ARGS["overwrite_output_dir"], help="Allow overwriting an existing output directory.")
    parser.add_argument("--dataset", default=DEFAULT_TRAINING_DATASET, help="Dataset name used to build training JSONL.")
    parser.add_argument("--use-lora", action="store_true", help="Use LoRA for parameter-efficient fine-tuning.")
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH, help="Maximum token length for prompt + completion.")
    parser.add_argument("--num-train-epochs", type=int, default=TRAINING_ARGS["num_train_epochs"], help="Number of training epochs.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=TRAINING_ARGS["per_device_train_batch_size"], help="Per-device batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=TRAINING_ARGS["gradient_accumulation_steps"], help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=TRAINING_ARGS["learning_rate"], help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=TRAINING_ARGS["weight_decay"], help="Weight decay.")
    parser.add_argument("--warmup-steps", type=int, default=TRAINING_ARGS["warmup_steps"], help="Warmup steps.")
    parser.add_argument("--logging-steps", type=int, default=TRAINING_ARGS["logging_steps"], help="Logging steps.")
    parser.add_argument("--save-steps", type=int, default=TRAINING_ARGS["save_steps"], help="Save checkpoint every N steps.")
    parser.add_argument("--save-total-limit", type=int, default=TRAINING_ARGS["save_total_limit"], help="Maximum number of saved checkpoints.")
    parser.add_argument("--evaluation-strategy", default=TRAINING_ARGS["evaluation_strategy"], help="Evaluation strategy during training.")
    parser.add_argument("--fp16", action="store_true", default=TRAINING_ARGS["fp16"], help="Enable fp16 training if a GPU is available.")
    parser.add_argument("--bf16", action="store_true", default=TRAINING_ARGS["bf16"], help="Enable bf16 training if a GPU is available.")
    parser.add_argument("--optim", default=TRAINING_ARGS["optim"], help="Optimizer name.")
    parser.add_argument("--report-to", default=TRAINING_ARGS["report_to"], help="Reporting destination for trainer.")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=TRAINING_ARGS["gradient_checkpointing"], help="Enable gradient checkpointing.")
    parser.add_argument("--dataloader-num-workers", type=int, default=TRAINING_ARGS["dataloader_num_workers"], help="Number of dataloader workers.")
    parser.add_argument("--generate-data", action="store_true", help="Generate the training JSONL before training.")
    parser.add_argument("--data-file", default=None, help="Path to a training JSONL file (prompt/completion). Overrides --dataset.")
    parser.add_argument("--adapter", default=None, help="Path to an existing LoRA adapter to continue fine-tuning from.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.generate_data:
        prepare_training_data(args.dataset)
    train(args)
