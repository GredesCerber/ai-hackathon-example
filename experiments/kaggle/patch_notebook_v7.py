"""Собирает ноутбук v7 (финальный, его Output → релиз model.gguf) из kaggle/qwen35_tutor.ipynb.

Код Влада (kaggle/*.py) не меняется: правки — в рантайме ноутбука, как в v4–v6.
v7 (10.12.2026, Дамекер/Claude):
  - код из репозитория команды (TEAM_REPO/TEAM_COMMIT), а не из шаблона организаторов;
  - экспорт GGUF включён и починен. v4 зависла в transformers 5.2: core_model_loading грузит веса
    в ThreadPoolExecutor(4), и загрузка встала на 50% («Materializing param»). Здесь
    HF_DEACTIVATE_ASYNC_LOAD=1 (последовательная загрузка), лимит 40 мин и одна повторная попытка;
  - квантование только Q8_0 (его и сдаём; меньше времени на экспорт и проверку);
  - SHIP = "lora": обучение (EPOCHS эпох) → экспорт адаптера;
    SHIP = "base": без обучения, базовая модель тем же путём (fp32 → fp16 save_pretrained →
    convert_hf_to_gguf → llama-quantize Q8_0 → проверка llama-server).
python experiments/kaggle/patch_notebook_v7.py kaggle/qwen35_tutor.ipynb out.ipynb <lora|base> <team_commit_sha> [epochs]
"""
import json
import re
import sys

src, dst, ship, commit = sys.argv[1:5]
epochs = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
assert ship in ("lora", "base"), ship
assert re.fullmatch(r"[0-9a-f]{40}", commit), "full commit sha"
REPO = "https://github.com/GredesCerber/ai-hackathon-example.git"
nb = json.load(open(src, encoding="utf-8"))


def cell(i):
    return "".join(nb["cells"][i]["source"])


def put(i, text):
    nb["cells"][i]["source"] = text.splitlines(True)


def sub(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


c1 = cell(1)
c1 = sub(c1, 'TEAM_REPO = ""', f'TEAM_REPO = "{REPO}"')
c1 = sub(c1, 'TEAM_COMMIT = ""', f'TEAM_COMMIT = "{commit}"')
c1 = sub(c1, 'RUN_NAME = "qwen35-lora-r16-v01"', f'RUN_NAME = "qwen35-release-{ship}"\nSHIP = "{ship}"  # "lora" | "base"')
put(1, c1)

c3 = cell(3)
c3 = sub(c3, "    venv.EnvBuilder(with_pip=True).create(ENV)\n", '''    # Kaggle Python 3.13 image has no ensurepip; virtualenv bundles its own pip.
    run(sys.executable, "-m", "pip", "install", "-q", "virtualenv")
    run(sys.executable, "-m", "virtualenv", ENV)
''')
c3 = f'''# CALIGINOUS runtime patch v7 (10.12.2026, Дамекер/Claude). Не меняет репозиторий.
import json as _json
_cfg_path = SOURCE / "kaggle/config.json"
_cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
_cfg.update(epochs={epochs}, quantizations=["Q8_0"])
_cfg_path.write_text(_json.dumps(_cfg, indent=2), encoding="utf-8")
print("CALIGINOUS PATCH v7:", SHIP, {{k: _cfg[k] for k in ("epochs", "save_steps", "quantizations")}}, flush=True)

''' + c3
put(3, c3)

c5 = cell(5)
c5 = "if SHIP == \"lora\":\n" + "".join("    " + l if l.strip() else l for l in c5.splitlines(True))
put(5, c5)

put(6, r'''# CALIGINOUS v7: экспорт с последовательной загрузкой весов, лимитом времени и повтором.
EXPORT_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_DEACTIVATE_ASYNC_LOAD": "1"}
BASE_EXPORT = r"""
import json, sys, tempfile, hashlib, shutil
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoProcessor
from kaggle.export import runtime, smoke, run
from kaggle.prepare import write_json
out, cache = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads(Path("kaggle/config.json").read_text(encoding="utf-8"))
cache.mkdir(parents=True, exist_ok=True)
gguf = out / "gguf"; gguf.mkdir(parents=True, exist_ok=True)
path = snapshot_download(cfg["model"], revision=cfg["revision"])
source, server, quantize, env, version = runtime(cache, cfg["llama_tag"], cfg["llama_commit"], cfg["llama_archive_sha256"])
with tempfile.TemporaryDirectory(dir=cache) as temp:
    temp = Path(temp); hf, f16 = temp / "base", temp / "base-f16.gguf"
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"})
    model.to(dtype=torch.float16).save_pretrained(hf, safe_serialization=True)
    AutoProcessor.from_pretrained(path).save_pretrained(hf)
    del model
    run(sys.executable, str(source / "convert_hf_to_gguf.py"), str(hf), "--outtype", "f16", "--outfile", str(f16))
    results = {}
    for kind in cfg["quantizations"]:
        file = f"tutor-{kind}.gguf"; pending = temp / file
        run(str(quantize), str(f16), str(pending), kind, "4", env=env)
        evidence = smoke(server, env, pending, gguf / f"{kind}.log", 18851)
        with pending.open("rb") as s:
            digest = hashlib.file_digest(s, "sha256").hexdigest()
        size = pending.stat().st_size
        shutil.move(pending, gguf / file)
        results[kind] = {**evidence, "file": file, "bytes": size, "sha256": digest}
write_json(gguf / "manifest.json", {"base": cfg["model"], "revision": cfg["revision"], "adapter": None,
                                     "llama_version": version.strip(), "llama_commit": cfg["llama_commit"], "gguf": results})
"""
if EXPORT_GGUF:
    if SHIP == "lora":
        command = [PYTHON, "-m", "kaggle.export", "--run", OUTPUT, "--cache", TOOLS]
        if SMOKE:
            command += ["--allow-smoke-export"]
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        command = [PYTHON, "-c", BASE_EXPORT, OUTPUT, TOOLS]
    for attempt in (1, 2):
        try:
            run(*command, cwd=SOURCE, env=EXPORT_ENV, timeout=2400)
            break
        except subprocess.TimeoutExpired:
            print(f"CALIGINOUS v7: export attempt {attempt} timed out", flush=True)
            shutil.rmtree(OUTPUT / "gguf", ignore_errors=True)
            if attempt == 2:
                raise
    print((OUTPUT / "gguf/manifest.json").read_text())
''')

for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
