"""Собирает ноутбук v6 из kaggle/qwen35_tutor.ipynb (код Влада не меняется, правки — в рантайме).

v6 (10.12.2026, Дамекер/Claude): как v5, но 48 строк знакомых тем (выборка eval_inference --split train)
  удалены из обучения — чистая проверка «знакомая тема, невиденная задача» (на v5 они могли быть видны).
  0.6 эпохи, чекпоинты каждые 20 шагов.
Ниже — описание v5, на котором основана v6:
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
for old, new in (('RUN_NAME = "qwen35-lora-r16-v01"', 'RUN_NAME = "qwen35-lora-r16-clean06"'),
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
patch = '''# CALIGINOUS runtime patch v6 (10.12.2026, Дамекер/Claude). Не меняет репозиторий.
# v3 (2 эпохи) переобучилась; v4 (0.5 эпохи) зависла на экспорте. Здесь: 1 эпоха, все чекпоинты
# каждые 20 шагов, без экспорта (GGUF собираем локально из адаптеров).
import json as _json
_cfg_path = SOURCE / "kaggle/config.json"
_cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
_cfg.update(epochs=0.6, save_steps=20)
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
print("CALIGINOUS PATCH v6:", {k: _cfg[k] for k in ("epochs", "save_steps")},
      "load_best" if "load_best_model_at_end" in _t else "NO_BEST",
      "keep_all" if "save_total_limit=None," in _t else "NO_KEEP_ALL", flush=True)

'''
c3 = patch + c3

EXCLUDE = ("55,149,178,245,286,290,342,351,356,374,394,439,463,549,570,610,636,671,719,723,766,791,860,"
           "1039,1049,1055,1064,1068,1086,1110,1154,1172,1181,1328,1330,1353,1391,1392,1467,1547,1587,"
           "1631,1740,1885,1932,1948,1956,1980")
c4 = "".join(nb["cells"][4]["source"])
assert "kaggle.prepare" in c4
c4 += f'''

# CALIGINOUS v6: убрать из обучения строки чистой проверки знакомых тем (experiments/JOURNAL_2026-12-10.md).
import json as _json
_ex = set("{EXCLUDE}".split(","))
_tp = PREPARED / "train.jsonl"
_lines = _tp.read_text(encoding="utf-8").splitlines()
_keep = [l for l in _lines if l and _json.loads(l)["id"] not in _ex]
_tp.write_text(chr(10).join(_keep) + chr(10), encoding="utf-8")
print("CALIGINOUS v6 exclude:", len(_lines), "->", len(_keep), flush=True)
assert len(_lines) - len(_keep) == {len(EXCLUDE.split(","))}
'''
nb["cells"][4]["source"] = c4.splitlines(True)
nb["cells"][1]["source"] = c1.splitlines(True)
nb["cells"][3]["source"] = c3.splitlines(True)
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
