import json, sys
src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding='utf-8'))
c1 = ''.join(nb['cells'][1]['source'])
assert c1.count('RUN_NAME = "qwen35-lora-r16-v01"') == 1
c1 = c1.replace('RUN_NAME = "qwen35-lora-r16-v01"', 'RUN_NAME = "qwen35-lora-r16-e05best"')
c3 = ''.join(nb['cells'][3]['source'])
old = '    venv.EnvBuilder(with_pip=True).create(ENV)\n'
assert c3.count(old) == 1
c3 = c3.replace(old, '''    # Kaggle Python 3.13 image has no ensurepip; virtualenv bundles its own pip.
    run(sys.executable, "-m", "pip", "install", "-q", "virtualenv")
    run(sys.executable, "-m", "virtualenv", ENV)
''')
patch = '''# CALIGINOUS runtime patch v4 (10.12.2026, Дамекер/Claude). Не меняет репозиторий.
# Версия 3 переобучилась: eval_loss 1.516 (ep 0.24) -> 2.203 (ep 0.97), train_loss -> 0.035.
# Короткий прогон 0.5 эпохи, оценка каждые 20 шагов, в адаптер идёт лучший чекпоинт по eval_loss.
import json as _json
_cfg_path = SOURCE / "kaggle/config.json"
_cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
_cfg.update(epochs=0.5, save_steps=20)
_cfg_path.write_text(_json.dumps(_cfg, indent=2), encoding="utf-8")
_train_path = SOURCE / "kaggle/train.py"
_train = _train_path.read_text(encoding="utf-8")
if "load_best_model_at_end" not in _train:
    _anchor = "prediction_loss_only=True,"
    assert _train.count(_anchor) == 1, "train.py anchor not found"
    _train = _train.replace(_anchor, _anchor + ' load_best_model_at_end=True, '
                            'metric_for_best_model="eval_loss", greater_is_better=False,')
    _train_path.write_text(_train, encoding="utf-8")
print("CALIGINOUS PATCH v4:", {k: _cfg[k] for k in ("epochs", "save_steps")},
      "load_best" if "load_best_model_at_end" in _train_path.read_text(encoding="utf-8") else "NO_PATCH", flush=True)

'''
c3 = patch + c3
nb['cells'][1]['source'] = c1.splitlines(True)
nb['cells'][3]['source'] = c3.splitlines(True)
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = []; c['execution_count'] = None
json.dump(nb, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
