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


def save_roundtrip(dest: Path, adapter: Path | None, scale: float = 1.0):
    path = base_path()
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    if adapter:
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        model = PeftModel.from_pretrained(model, str(adapter))
        if scale != 1.0:  # ослабление адаптера: дельта весов умножается на scale
            n = 0
            for m in model.modules():
                if isinstance(m, LoraLayer):
                    for k in m.scaling:
                        m.scaling[k] *= scale
                    n += 1
            print("scaled", n, "lora layers by", scale, flush=True)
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


def completion_loss(adapter: Path | None, rows):
    """Средний loss на токенах ответа (как в train.py: маска по prompt), стандартный HF fp32 на CPU."""
    path = base_path()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    losses = []
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        ids = tok.encode(prompt + msgs[-1]["content"] + "<|im_end|>", add_special_tokens=False)
        labels = [-100] * len(p_ids) + ids[len(p_ids):]
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]))
        losses.append(round(out.loss.item(), 4))
        print("loss", "lora" if adapter else "base", r["id"], losses[-1], flush=True)
    return losses


def scale_sweep(adapter: Path, rows, scales=(0.5, 1.0, 1.5, 2.0)):
    """H9: масштаб LoRA. Для каждого множителя к alpha/r — loss и точность argmax на токенах ответа."""
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    path = base_path()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    base_scale = {id(m): dict(m.scaling) for m in layers}
    data = []
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p = len(tok.encode(prompt, add_special_tokens=False))
        ids = tok.encode(prompt + msgs[-1]["content"] + "<|im_end|>", add_special_tokens=False)
        data.append((r["id"], p, ids))
    out = {"n_lora_layers": len(layers)}
    for s in scales:
        for m in layers:
            for k, v in base_scale[id(m)].items():
                m.scaling[k] = v * s
        res = []
        for rid, p, ids in data:
            x = torch.tensor([ids])
            labels = torch.tensor([[-100] * p + ids[p:]])
            with torch.no_grad():
                o = model(input_ids=x, labels=labels)
            pred = o.logits[0, p - 1:-1].argmax(-1)
            gold = torch.tensor(ids[p:])
            ok = (pred == gold)
            first = int((~ok).nonzero()[0]) if (~ok).any() else -1
            res.append({"id": rid, "loss": round(o.loss.item(), 4), "acc": round(ok.float().mean().item(), 3),
                        "first_miss": first, "n": len(gold)})
            print("scale", s, res[-1], flush=True)
        out[str(s)] = res
    return out


def main():
    mode = sys.argv[1]
    adapter = W / "adapter"
    if mode == "build":  # build <адаптер относительно /w> <имя> <масштаб> → /v/hf_<имя>
        save_roundtrip(V / f"hf_{sys.argv[3]}", W / sys.argv[2], float(sys.argv[4]))
        return
    if mode == "scale":
        rows = [json.loads(l) for l in (W / "train_sample.jsonl").read_text(encoding="utf-8").splitlines()]
        rows += [json.loads(l) for l in (W / "val_sample.jsonl").read_text(encoding="utf-8").splitlines()]
        (W / "scale_result.json").write_text(json.dumps(scale_sweep(adapter, rows), indent=1), encoding="utf-8")
        return
    if mode == "loss":
        rows = [json.loads(l) for l in (W / "train_sample.jsonl").read_text(encoding="utf-8").splitlines()]
        result = {"ids": [r["id"] for r in rows], "base": completion_loss(None, rows),
                  "lora": completion_loss(adapter, rows)}
        (W / "loss_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return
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
