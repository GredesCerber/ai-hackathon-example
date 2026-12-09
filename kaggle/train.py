"""16-bit Qwen3.5 LoRA on Kaggle, with explicit supervised token boundaries."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from kaggle.prepare import write_json

HERE = Path(__file__).resolve().parent


def encode_response(example, tokenizer, max_length):
    messages = example["messages"]
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    answer = messages[-1]["content"]
    end = "<|im_end|>"
    if not full.startswith(prompt + answer + end):
        raise ValueError(f"Unexpected Qwen template for record {example['id']}")
    # Tokenize the whole string and assert the boundary. Keep EOS trainable and omit the following newline.
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(prompt + answer + end, add_special_tokens=False)
    if ids[:len(prefix)] != prefix or ids[-1] != tokenizer.convert_tokens_to_ids(end):
        raise ValueError(f"Token boundary changed for record {example['id']}")
    if len(ids) > max_length:
        raise ValueError(f"Record {example['id']} has {len(ids)} tokens, max_length={max_length}")
    return {"input_ids": ids, "completion_mask": [0] * len(prefix) + [1] * (len(ids) - len(prefix))}


def collate(features, pad_id):
    import torch

    width = max(len(record["input_ids"]) for record in features)
    input_ids, attention, labels = [], [], []
    for record in features:
        ids = record["input_ids"]
        padding = width - len(ids)
        input_ids.append(ids + [pad_id] * padding)
        attention.append([1] * len(ids) + [0] * padding)
        labels.append([token if keep else -100 for token, keep in
                       zip(ids, record["completion_mask"], strict=True)] + [-100] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Path to a Trainer checkpoint with optimizer state")
    parser.add_argument("--smoke", action="store_true", help="Two optimizer steps on a small train/validation subset")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(Path(tempfile.gettempdir()) / "ai-education-unsloth"))
    from unsloth import FastVisionModel
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU accelerator before training")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    model_path = snapshot_download(config["model"], revision=config["revision"],
                                   ignore_patterns=["*.gguf", "*.bin", "*.md"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    bf16 = torch.cuda.is_bf16_supported()
    model, _ = FastVisionModel.from_pretrained(
        model_path, max_seq_length=config["max_length"],
        dtype=torch.bfloat16 if bf16 else torch.float16,
        load_in_4bit=False, load_in_8bit=False, load_in_16bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=config["rank"], lora_alpha=config["alpha"], lora_dropout=0, bias="none",
        random_state=config["seed"], use_rslora=False,
    )
    if not isinstance(model, PeftModel) or not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("LoRA was not attached")
    model.print_trainable_parameters()

    subsets, hashes, token_counts = {}, {}, {}
    for split in ("train", "validation"):
        source = args.data / f"{split}.jsonl"
        hashes[split] = hashlib.sha256(source.read_bytes()).hexdigest()
        examples = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        if args.smoke:
            examples = examples[:16 if split == "train" else 4]
        encoded = [encode_response(example, tokenizer, config["max_length"]) for example in examples]
        subsets[split] = Dataset.from_list(encoded)
        token_counts[split] = {
            "rows": len(encoded), "max_tokens": max(len(row["input_ids"]) for row in encoded),
            "supervised_tokens": sum(sum(row["completion_mask"]) for row in encoded),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    adapter = args.out / "adapter"
    if adapter.exists():
        raise FileExistsError(f"Adapter already exists at {adapter}. Use a fresh output directory.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    run = {**config, "smoke": args.smoke, "precision": "bf16" if bf16 else "fp16",
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "git_commit": commit,
           "split_sha256": hashes, "token_counts": token_counts,
           "code_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                           for name in ("train.py", "prepare.py", "export.py", "requirements-gpu.txt")},
           "resume": str(args.resume) if args.resume else None}
    if args.resume:
        previous = json.loads((args.resume.parent.parent / "training.json").read_text(encoding="utf-8"))
        for key in (*config, "smoke", "precision", "split_sha256"):
            if previous[key] != run[key]:
                raise ValueError(f"Resume checkpoint does not match current run: {key}")
    write_json(args.out / "training.json", run)
    (args.out / "pip-freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8",
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=subsets["train"],
        eval_dataset=subsets["validation"],
        data_collator=lambda features: collate(features, tokenizer.pad_token_id),
        args=SFTConfig(
            output_dir=str(args.out / "checkpoints"), dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False, packing=False, max_length=config["max_length"],
            per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
            gradient_accumulation_steps=config["gradient_accumulation"],
            gradient_checkpointing=True, learning_rate=config["learning_rate"],
            num_train_epochs=config["epochs"], max_steps=2 if args.smoke else -1,
            warmup_ratio=.05, lr_scheduler_type="cosine", optim="adamw_torch",
            fp16=not bf16, bf16=bf16, seed=config["seed"], data_seed=config["seed"],
            save_strategy="steps", save_steps=1 if args.smoke else config["save_steps"],
            save_total_limit=2, eval_strategy="steps", eval_steps=1 if args.smoke else config["save_steps"],
            prediction_loss_only=True, logging_steps=10, report_to="none",
        ),
    )
    batch = next(iter(trainer.get_train_dataloader()))
    supervised = batch["labels"].ne(-100)
    assert supervised.any() and (~supervised & batch["attention_mask"].bool()).any()
    assert torch.equal(batch["labels"][supervised], batch["input_ids"][supervised])
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    metrics = trainer.evaluate()
    if trainer.state.global_step < 1 or not torch.isfinite(torch.tensor(metrics["eval_loss"])):
        raise RuntimeError("Training produced no usable validation loss")
    trainer.save_model(str(adapter))
    write_json(args.out / "training.json", {
        **run, "steps": trainer.state.global_step, "train_metrics": result.metrics,
        "validation_metrics": metrics, "log_history": trainer.state.log_history,
    })


if __name__ == "__main__":
    main()
