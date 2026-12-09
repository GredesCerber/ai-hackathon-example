"""Merge a completed PEFT run and load every generated GGUF in the organizer runtime."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from kaggle.prepare import write_json


def run(*cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def runtime(cache, tag, commit, archive_hash):
    source = cache / "llama.cpp"
    if not source.exists():
        run("git", "clone", "--depth", "1", "--branch", tag,
            "https://github.com/ggml-org/llama.cpp.git", str(source))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if revision != commit:
        raise RuntimeError(f"llama.cpp source mismatch: {revision}")
    binaries = cache / "binaries"
    if not binaries.exists():
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-ubuntu-x64.tar.gz"
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            tar = Path(temp) / "runtime.tar.gz"
            run("curl", "-fLSs", "--retry", "3", "-o", str(tar), url)
            with tar.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != archive_hash:
                    raise RuntimeError("llama.cpp release archive checksum mismatch")
            target = Path(temp) / "unpacked"
            with tarfile.open(tar) as archive:
                archive.extractall(target, filter="data")
            target.rename(binaries)
    server, = binaries.rglob("llama-server")
    quantize, = binaries.rglob("llama-quantize")
    env = dict(os.environ, LD_LIBRARY_PATH=str(server.parent))
    version = subprocess.check_output([str(server), "--version"], env=env,
                                      text=True, stderr=subprocess.STDOUT)
    if tag.removeprefix("b") not in version and commit[:7] not in version:
        raise RuntimeError(f"llama-server version mismatch: {version}")
    run(sys.executable, "-m", "pip", "install", "--no-deps", str(source / "gguf-py"))
    return source, server, quantize, env, version


def smoke(server, env, path, log, port):
    started = time.monotonic()
    host = f"http://127.0.0.1:{port}"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [str(server), "-m", str(path), "--host", "127.0.0.1", "--port", str(port),
             "-t", "4", "-c", "1024", "-ngl", "0"],
            env=env, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            while time.monotonic() - started < 60 and process.poll() is None:
                try:
                    with urllib.request.urlopen(host + "/health", timeout=1) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(.25)
            else:
                raise RuntimeError(f"llama-server could not load {path.name}. See {log}")
            ready = time.monotonic() - started
            # Smoke checks the runtime/chat template. No training record or check.csv row is used here.
            payload = {
                "messages": [{"role": "user", "content": "Напиши одно слово: привет."}],
                "max_tokens": 12, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            }
            request = urllib.request.Request(host + "/v1/chat/completions",
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.load(response)
            if not body["choices"] or body["usage"]["completion_tokens"] < 1:
                raise RuntimeError(f"llama-server generated no tokens for {path.name}")
            return {"load_seconds": round(ready, 3), "generated_tokens": body["usage"]["completion_tokens"]}
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def merge(metadata, adapter, destination):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    identity = {"revision": metadata["revision"], "local_files_only": True}
    base = AutoModelForImageTextToText.from_pretrained(
        metadata["model"], dtype=torch.float32, device_map={"": "cpu"}, **identity,
    )
    model = PeftModel.from_pretrained(base, adapter)
    lora_b = [param for name, param in model.named_parameters() if ".lora_B." in name]
    if not lora_b or not any(torch.count_nonzero(param).item() for param in lora_b):
        raise RuntimeError("The LoRA adapter contains no learned B matrices")
    merged = model.merge_and_unload(safe_merge=True).to(dtype=torch.float16)
    merged.save_pretrained(destination, safe_serialization=True)
    AutoProcessor.from_pretrained(metadata["model"], **identity).save_pretrained(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18851)
    parser.add_argument("--allow-smoke-export", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.run / "training.json").read_text(encoding="utf-8"))
    adapter = args.run / "adapter"
    weights = adapter / "adapter_model.safetensors"
    if not metadata.get("steps") or not weights.is_file():
        raise RuntimeError("A completed training run and its LoRA adapter are required")
    if metadata["smoke"] and not args.allow_smoke_export:
        raise RuntimeError("For an export test of a smoke adapter, use --allow-smoke-export")
    output = args.run / "gguf"
    output.mkdir(exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("This training run already has a verified GGUF manifest")
    source, server, quantize, env, version = runtime(
        args.cache, metadata["llama_tag"], metadata["llama_commit"], metadata["llama_archive_sha256"],
    )
    with tempfile.TemporaryDirectory(dir=args.cache) as temp:
        temp = Path(temp)
        merged, f16 = temp / "merged", temp / "merged-f16.gguf"
        merge(metadata, adapter, merged)
        run(sys.executable, str(source / "convert_hf_to_gguf.py"), str(merged),
            "--outtype", "f16", "--outfile", str(f16))
        results = {}
        for kind in metadata["quantizations"]:
            file = f"tutor-{kind}.gguf"
            dest = output / file
            pending = temp / file
            run(str(quantize), str(f16), str(pending), kind, "4", env=env)
            evidence = smoke(server, env, pending, output / f"{kind}.log", args.port)
            with pending.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            size = pending.stat().st_size
            shutil.move(pending, dest)
            results[kind] = {**evidence, "file": file, "bytes": size, "sha256": digest}
    with weights.open("rb") as stream:
        adapter_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(output / "manifest.json", {
        "base": metadata["model"], "revision": metadata["revision"], "smoke": metadata["smoke"],
        "adapter_sha256": adapter_hash, "training_steps": metadata["steps"],
        "llama_version": version.strip(), "llama_commit": metadata["llama_commit"], "gguf": results,
    })


if __name__ == "__main__":
    main()
