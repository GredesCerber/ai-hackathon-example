"""Audit organizer CSVs and produce conversation SFT records from train only."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from app.leak import is_same_answer, leaks_answer, normalize
from app.tutor import build_messages

SEED = 3407
KAZAKH = set("әғқңөұүһі")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def task_key(row):
    return row["subject"], row["language"], normalize(unicodedata.normalize("NFC", row["task"]))


def skeleton(row):
    # Preserve formula and punctuation structure while erasing numeric parameters.
    text = normalize(unicodedata.normalize("NFC", row["task"]))
    return row["subject"], row["language"], re.sub(r"\d+(?:[.]\d+)?", "#", text)


def family(row):
    return row["subject"], row["topic"]


def answer_key(answer):
    return normalize(answer)


def size_stats(values):
    values = sorted(values)
    return dict(min=values[0], median=statistics.median(values),
                p95=values[math.ceil(len(values) * .95) - 1], max=values[-1])


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def reference_json(row):
    # The CSV delimiter includes spaces. Bare bars are part of formulas such as |z| and |ΔH|.
    return json.dumps({
        "diagnosis": row["ref_diagnosis"].strip(),
        "hint_steps": [hint.strip() for hint in row["ref_hints"].split(" | ") if hint.strip()],
        "check_question": row["ref_check"].strip(),
    }, ensure_ascii=False)


def reference_flags(row):
    ref = json.loads(reference_json(row))
    fields = [ref["diagnosis"], *ref["hint_steps"], ref["check_question"]]
    answer = row["correct_answer"]
    flags = []
    if not 2 <= len(ref["hint_steps"]) <= 4 or not all(field.strip() for field in fields):
        flags.append("reference_format")
    if "?" not in ref["check_question"]:
        flags.append("question_punctuation")
    if bool(set(" ".join(fields).lower()) & KAZAKH) != (row["language"] == "kk"):
        flags.append("language_heuristic")
    if leaks_answer(" ".join(fields), answer, row["task"]):
        flags.append("literal_or_numeric_leak_candidate")
    if row["is_correct"] not in {"true", "false"} or (
        is_same_answer(row["student_answer"], answer) != (row["is_correct"] == "true")
    ):
        flags.append("answer_label_disagreement")
    return flags


def summarize(rows):
    references = [json.loads(reference_json(row)) for row in rows]
    return {
        "rows": len(rows),
        "subjects": Counter(row["subject"] for row in rows),
        "languages": Counter(row["language"] for row in rows),
        "subjects_languages": Counter(f"{row['subject']}/{row['language']}" for row in rows),
        "levels": Counter(row["level"] for row in rows),
        "correctness": Counter(row["is_correct"] for row in rows),
        "error_types": Counter(row["error_type"] or "(empty)" for row in rows),
        "topics_by_subject": Counter("/".join(family(row)) for row in rows),
        "length_chars": {
            field: size_stats(len(row[field]) for row in rows)
            for field in ("task", "correct_answer", "student_answer", "ref_diagnosis", "ref_hints", "ref_check")
        },
        "assistant_json_chars": size_stats(len(reference_json(row)) for row in rows),
        "hint_counts": Counter(len(ref["hint_steps"]) for ref in references),
        "unique_reference_triples": len({reference_json(row) for row in rows}),
    }


def split(rows):
    # Entire bilingual topics are held out. Also bind any numeric skeleton shared across topics.
    roots = {family(row): family(row) for row in rows}

    def root(key):
        while roots[key] != key:
            key = roots[key]
        return key

    seen = {}
    for row in rows:
        topic, signature = family(row), skeleton(row)
        roots[root(topic)] = root(seen.setdefault(signature, topic))
    groups = defaultdict(list)
    for row in rows:
        groups[root(family(row))].append(row)
    valid_groups = set()
    for subject in sorted({row["subject"] for row in rows}):
        keys = [key for key in groups if key[0] == subject]
        keys.sort(key=lambda key: hashlib.sha256(f"{SEED}|{key}".encode()).digest())
        goal = sum(len(groups[key]) for key in keys) * .20
        size = 0
        for key in keys[:-1]:
            if abs(size + len(groups[key]) - goal) >= abs(size - goal) and size:
                break
            valid_groups.add(key)
            size += len(groups[key])
    train = [row for row in rows if root(family(row)) not in valid_groups]
    valid = [row for row in rows if root(family(row)) in valid_groups]
    for key in (task_key, skeleton, family):
        assert not ({key(row) for row in train} & {key(row) for row in valid})
    assert {(row["subject"], row["language"], row["is_correct"]) for row in train} == {
        (row["subject"], row["language"], row["is_correct"]) for row in valid
    }
    return train, valid


def prepare(train_path, output):
    rows = read_csv(train_path)
    assert len({row["id"] for row in rows}) == len(rows), "duplicate row id"
    tasks = defaultdict(list)
    inputs = defaultdict(list)
    for row in rows:
        tasks[task_key(row)].append(row)
        inputs[(*task_key(row), answer_key(row["student_answer"]))].append(row)
    conflicting = {
        key for key, group in tasks.items()
        if any(not is_same_answer(row["correct_answer"], group[0]["correct_answer"]) for row in group)
    }
    conflicting_targets = [
        [row["id"] for row in group] for group in inputs.values()
        if len({reference_json(row) for row in group}) > 1
    ]
    flagged = {}
    kept = []
    processed = set()
    for row in rows:
        flags = reference_flags(row)
        if task_key(row) in conflicting:
            flags.append("conflicting_correct_answers")
        if flags:
            flagged[row["id"]] = flags
        blocking = set(flags) - {"language_heuristic", "question_punctuation"}
        if row["is_correct"] == "true":
            blocking.discard("literal_or_numeric_leak_candidate")
        if blocking:
            continue
        key = (*task_key(row), answer_key(row["correct_answer"]), answer_key(row["student_answer"]))
        if key in processed:
            flagged.setdefault(row["id"], []).append("duplicate_model_input")
            continue
        processed.add(key)
        kept.append(row)

    train, valid = split(kept)
    output.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("validation", valid)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in part:
                messages = [*build_messages(row, []), {"role": "assistant", "content": reference_json(row)}]
                stream.write(json.dumps({
                    "id": row["id"], "family": list(family(row)), "messages": messages,
                }, ensure_ascii=False) + "\n")
    audit = summarize(rows)
    audit.update(
        source_sha256_lf=hashlib.sha256(train_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        identical_task_groups=sum(len(group) > 1 for group in tasks.values()),
        repeated_input_groups=sum(len(group) > 1 for group in inputs.values()),
        conflicting_correct_answer_groups=[[row["id"] for row in tasks[key]] for key in sorted(conflicting)],
        differing_references_for_same_input=conflicting_targets,
        flags=Counter(flag for flags in flagged.values() for flag in flags),
        flagged_rows=flagged,
        filtered_rows=len(rows) - len(kept),
        split_seed=SEED,
        split_overlap={"topics": 0, "numeric_skeletons": 0, "normalized_tasks": 0},
        train=summarize(train), validation=summarize(valid),
    )
    write_json(output / "audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("kaggle/prepared"))
    args = parser.parse_args()
    audit = prepare(args.train, args.out)
    print(json.dumps({key: audit[key] for key in ("rows", "flags", "filtered_rows", "split_overlap")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
