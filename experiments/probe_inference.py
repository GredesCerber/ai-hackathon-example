"""Small train-held-out ablation against an already running llama-server."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from app.experiments.answers import equivalent, leak_findings
from app.experiments.inference import ConstrainedLlama, strict_answer
from app.tutor import load_fewshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=Path("kaggle/prepared/validation.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    held_out = {json.loads(line)["id"] for line in args.validation.read_text(encoding="utf-8").splitlines()}
    with args.train.open(encoding="utf-8", newline="") as stream:
        sample = {}
        for row in csv.DictReader(stream):
            if row["id"] in held_out and row["is_correct"] == "false":
                sample.setdefault((row["subject"], row["language"]), row)
    # Use examples from the fitted side of the split for both variants.
    examples = [row for row in load_fewshot(args.train) if row["id"] not in held_out]
    variants = [
        ("static_fewshot", ConstrainedLlama(args.url, max_tokens=256, grammar=False), examples),
        ("no_fewshot", ConstrainedLlama(args.url, max_tokens=192, grammar=False), []),
        ("no_fewshot_grammar", ConstrainedLlama(args.url, max_tokens=192, grammar=True), []),
    ]
    results = {}
    for name, backend, references in variants:
        results[name] = {"config": {"grammar": backend.grammar, "max_tokens": backend.max_tokens,
                                    "num_examples": len(references)}, "records": []}
    for key, row in sorted(sample.items())[:args.limit]:
        for name, backend, references in variants:
            try:
                response = backend.generate(row, references)
                answer = strict_answer(response["raw"])
                leaks = []
                if answer and not equivalent(row["student_answer"], row["correct_answer"]):
                    leaks = leak_findings(answer.text(), row["correct_answer"], row["task"])
                record = {**response, "strict_json": answer is not None, "leak_indicators": leaks}
            except Exception as error:
                record = {"error": f"{type(error).__name__}: {error}", "strict_json": False}
            results[name]["records"].append({"id": row["id"], "subject": key[0], "language": key[1], **record})
            print(name, row["id"], record.get("elapsed_s"), record.get("finish_reason"),
                  f"strict_json={record['strict_json']}", flush=True)
    for result in results.values():
        rows = result["records"]
        timings = [row["elapsed_s"] for row in rows if "elapsed_s" in row]
        result.update(
            sample_size=len(rows), strict_json=sum(row["strict_json"] for row in rows),
            detection_flags=sum(bool(row.get("leak_indicators")) for row in rows),
            mean_seconds=statistics.mean(timings) if timings else None,
            errors=sum("error" in row for row in rows),
        )
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
