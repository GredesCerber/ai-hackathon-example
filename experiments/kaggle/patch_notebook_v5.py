"""Собирает ноутбук v5 из kaggle/qwen35_tutor.ipynb (код Влада не меняется, правки — в рантайме).

v5 (10.12.2026, Дамекер/Claude): только обучение, экспорт локально (experiments/kaggle/repro_export.sh).
  - v4 зависла на экспорте (лог стоит на «Successfully installed gguf» > 6000 с, в v3 этот шаг ~130 с);
  - 1 эпоха, оценка и чекпоинт каждые 20 шагов, хранятся ВСЕ чекпоинты (save_total_limit=None):
    выбор делаем по сырым ответам и судье, а не по eval_loss;
  - adapter/ = лучший по eval_loss (load_best_model_at_end), как в v4.
python experiments/kaggle/patch_notebook_v5.py kaggle/qwen35_tutor.ipynb out.ipynb
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))

c1 = "".join(nb["cells"][1]["source"])
for old, new in (('RUN_NAME = "qwen35-lora-r16-v01"', 'RUN_NAME = "qwen35-lora-r16-e1ckpt"'),
                 ("EXPORT_GGUF = True", "EXPORT_GGUF = False")):
    assert c1.count(old) == 1, old
    c1 = c1.replace(old, new)

c3 = "".join(nb["cells"][3]["source"])
old = "    venv.EnvBuilder(with_pip=True).create(ENV)\n"
assert c3.count(old) == 1
c3 = c3.replace(old, '''    # Kaggle Python 3.13 image has no ensurepip; virtualenv bundles its own pip.
    run(sys.executable, "-m", "pip", "install", "-q", "virtualenv")
    run(sys.executable, "-m", "virtualenv", ENV)
''')
patch = '''# CALIGINOUS runtime patch v5 (10.12.2026, Дамекер/Claude). Не меняет репозиторий.
# v3 (2 эпохи) переобучилась; v4 (0.5 эпохи) зависла на экспорте. Здесь: 1 эпоха, все чекпоинты
# каждые 20 шагов, без экспорта (GGUF собираем локально из адаптеров).
import json as _json
_cfg_path = SOURCE / "kaggle/config.json"
_cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
_cfg.update(epochs=1, save_steps=20)
_cfg_path.write_text(_json.dumps(_cfg, indent=2), encoding="utf-8")
_train_path = SOURCE / "kaggle/train.py"
_train = _train_path.read_text(encoding="utf-8")
if "load_best_model_at_end" not in _train:
    _anchor = "prediction_loss_only=True,"
    assert _train.count(_anchor) == 1, "train.py anchor not found"
    _train = _train.replace(_anchor, _anchor + ' load_best_model_at_end=True, '
                            'metric_for_best_model="eval_loss", greater_is_better=False,')
if "save_total_limit=2," in _train:
    _train = _train.replace("save_total_limit=2,", "save_total_limit=None,")
_train_path.write_text(_train, encoding="utf-8")
_t = _train_path.read_text(encoding="utf-8")
print("CALIGINOUS PATCH v5:", {k: _cfg[k] for k in ("epochs", "save_steps")},
      "load_best" if "load_best_model_at_end" in _t else "NO_BEST",
      "keep_all" if "save_total_limit=None," in _t else "NO_KEEP_ALL", flush=True)

'''
c3 = patch + c3
nb["cells"][1]["source"] = c1.splitlines(True)
nb["cells"][3]["source"] = c3.splitlines(True)
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
