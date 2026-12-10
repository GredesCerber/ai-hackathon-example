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
# transformers 5.2 грузит веса в ThreadPoolExecutor(4); на Kaggle это дважды зависло навсегда:
# v4 в экспорте, v6 при загрузке базы для обучения («Loading weights 61% … Materializing param»).
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"  # наследуют все дочерние процессы (run(..., env={{**os.environ}}))
import json as _json
_cfg_path = SOURCE / "kaggle/config.json"
_cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
_cfg.update(epochs={epochs}, quantizations=["Q8_0"])
_cfg_path.write_text(_json.dumps(_cfg, indent=2), encoding="utf-8")
print("CALIGINOUS PATCH v7:", SHIP, {{k: _cfg[k] for k in ("epochs", "save_steps", "quantizations")}}, flush=True)

''' + c3
put(3, c3)

# Чистая проверка знакомых тем: 48 строк проверки + 40 их «двойников» (та же тема и тот же верный ответ)
# не попадают в обучение (experiments/JOURNAL_2026-12-10.md, 10.12 ~15:20).
EXCLUDE = ("55,149,178,245,286,290,342,351,356,374,394,439,463,549,570,610,636,671,719,723,766,791,860,"
           "1039,1049,1055,1064,1068,1086,1110,1154,1172,1181,1328,1330,1353,1391,1392,1467,1547,1587,"
           "1631,1740,1885,1932,1948,1956,1980")
TWINS = ("9,192,232,252,274,275,297,388,442,454,559,584,585,608,682,705,738,866,929,996,1043,1198,1263,"
         "1367,1386,1498,1503,1505,1530,1543,1561,1585,1614,1703,1704,1781,1804,1858,1926,1955")
n_ex = len(EXCLUDE.split(",")) + len(TWINS.split(","))
c4 = cell(4)
assert "kaggle.prepare" in c4
c4 += f'''

# CALIGINOUS v7: убрать из обучения строки чистой проверки знакомых тем и их двойников.
if SHIP == "lora":
    import json as _json
    _ex = set("{EXCLUDE},{TWINS}".split(","))
    _tp = PREPARED / "train.jsonl"
    _lines = _tp.read_text(encoding="utf-8").splitlines()
    _keep = [l for l in _lines if l and _json.loads(l)["id"] not in _ex]
    _tp.write_text(chr(10).join(_keep) + chr(10), encoding="utf-8")
    print("CALIGINOUS v7 exclude:", len(_lines), "->", len(_keep), flush=True)
    assert len(_lines) - len(_keep) == {n_ex}
'''
put(4, c4)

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
