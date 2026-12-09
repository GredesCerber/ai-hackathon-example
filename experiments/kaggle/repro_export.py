"""Локальная (CPU) проверка пути LoRA → HF → GGUF из kaggle/export.py.

Зачем: GGUF v3 выдаёт бессвязный текст даже на train-записях, где PyTorch-loss был 0.02.
Режимы:
  base   — базовая модель без LoRA через тот же путь (fp32 → fp16 → save_pretrained); дальше
           convert_hf_to_gguf. Если этот GGUF тоже «сломан», виноват экспорт, а не обучение.
  merge  — то же с адаптером (как export.merge).
  gen    — генерация в PyTorch fp32: база и база+адаптер без слияния, на обучающем промпте
           и простом вопросе. Показывает, учится ли модель правильно до всякого GGUF.
Запуск: внутри контейнера на базовом образе (см. repro_export.sh). Сеть нужна для весов HF.
"""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

MODEL, REV = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
W = Path("/w")   # адаптер, примеры и результаты (папка Windows)
V = Path("/v")   # тяжёлые промежуточные файлы (Docker-том)


def base_path():
    return snapshot_download(MODEL, revision=REV, ignore_patterns=["*.gguf", "*.bin", "*.md"])


def save_roundtrip(dest: Path, adapter: Path | None):
    path = base_path()
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        model = model.merge_and_unload(safe_merge=True)
    model = model.to(dtype=torch.float16)
    model.save_pretrained(dest, safe_serialization=True)
    AutoProcessor.from_pretrained(path).save_pretrained(dest)
    print("saved", dest, flush=True)


def generate(adapter: Path | None, prompts):
    path = base_path()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    out = []
    for messages in prompts:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=120, do_sample=False)
        out.append(tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
        print("---", "lora" if adapter else "base", "\n" + out[-1], flush=True)
    return out


def main():
    mode = sys.argv[1]
    adapter = W / "adapter"
    if mode == "base":
        save_roundtrip(V / "hf_base_rt", None)
    elif mode == "merge":
        save_roundtrip(V / "hf_v3_merged", adapter)
    elif mode == "gen":
        rows = [json.loads(l) for l in (W / "train_sample.jsonl").read_text(encoding="utf-8").splitlines()]
        prompts = [r["messages"][:-1] for r in rows]
        prompts.append([{"role": "user", "content": "Объясни простыми словами, что такое дробь. Ответь в двух предложениях."}])
        result = {"reference": [r["messages"][-1]["content"] for r in rows],
                  "base": generate(None, prompts), "lora": generate(adapter, prompts)}
        (W / "gen_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
