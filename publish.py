"""Build cards from completed runs, then upload an explicit list of release files."""
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi
from tokenizers import Tokenizer

from collect import DATA, GATE, key, rows
from eval import seal
from prepare import public_text

SUFFIX = os.getenv("LVW_SUFFIX", "")
SIZE = SUFFIX.lstrip("-") or "0.8B"
MODEL = f"Lucasgitguy-co/LvW-Answer-{SIZE}"
DATASET = "Lucasgitguy-co/LvW-Answer"
OUT = DATA / ("release" + SUFFIX)
HFDATA = DATA / "dataset"


def read(name):
    return json.loads((DATA / (name + SUFFIX + ".json")).read_text())


def throughput(name="browser"):
    report = read(name)
    tok = Tokenizer.from_file(str(OUT / "mlx/tokenizer.json"))
    total, seconds = 0, 0
    for sample in report["timings"]:
        if not sample["text"] or not sample["first"]:
            raise ValueError("Empty Webia generation")
        n = len(tok.encode(sample["text"]).ids) - len(tok.encode(sample["first"]).ids)
        if n > 0 and sample["ms"] > 0:
            total += n
            seconds += sample["ms"] / 1000
    return total / seconds, report["backend"]


def stage():
    base, student, parity = read("base"), read("student"), read("parity")
    speed, backend = throughput()
    warm = read("browser")["timings"]
    answers = list(rows(DATA / f"student{SUFFIX}-outputs.jsonl"))[1:1+len(warm)]
    exact = sum(a["text"] == b["text"] for a, b in zip(answers, warm, strict=True))
    for report in (base, student):
        if report["gate_sha256"] != seal(GATE) or report["labels_sha256"] != seal(DATA / "answerability.jsonl"):
            raise ValueError("Evaluation changed")
    HFDATA.mkdir(exist_ok=True)
    split_lines = []
    seen = {key(r["question"]) for r in rows(GATE)}
    for split in ("train", "valid"):
        file = DATA / f"publish-{split}.jsonl"
        samples = list(rows(file))
        if not samples or 4*sum(r["completion"] == "Not in these results" for r in samples) != len(samples):
            raise ValueError("Wrong class balance")
        for r in samples:
            if set(r) != {"prompt", "completion", "source", "id", "urls"} or r["source"] not in ("NQ-open", "HotpotQA"):
                raise ValueError("Unexpected data")
            if not all(u.startswith("https://en.wikipedia.org/wiki/") for u in r["urls"]):
                raise ValueError("Unexpected URL")
            question = key(r["prompt"].splitlines()[1].removeprefix("Question: "))
            if question in seen or not public_text(r["prompt"] + " " + r["completion"]):
                raise ValueError("Duplicate or private record")
            seen.add(question)
        counts = Counter(r["source"] for r in samples)
        split_lines.append(f"| {split} | {len(samples)} | {counts['NQ-open']} | {counts['HotpotQA']} | {len(samples)//4} |")
        shutil.copyfile(file, HFDATA / (split + ".jsonl"))
    notes = """
| Split | Examples | NQ-open | HotpotQA | Unanswerable |
|---|---:|---:|---:|---:|
""" + "\n".join(split_lines) + """

Questions come from [NQ-open](https://huggingface.co/datasets/google-research-datasets/nq_open)
(CC BY-SA 3.0, Kwiatkowski et al.) and [HotpotQA](https://hotpotqa.github.io/)
(CC BY-SA 4.0, Yang et al.). Text comes from Wikipedia contributors (CC BY-SA 4.0)
via HotpotQA, local SearXNG Wikipedia lookups and
[wiki-model-facts](https://huggingface.co/datasets/Lucasgitguy-co/wiki-model-facts).
Article links in each row give attribution. Snippets were shortened, mixed with distractors and shuffled.
This adaptation is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The 4-bit MLX conversion of Qwen3.5-9B (Apache-2.0) generated answers on a Mac.
A second pass checked equivalence to the reference and support from each cited snippet separately.
Refusals required a separate negative answerability judgment. The same teacher judged the test outputs.
These are automatic labels and can be wrong, especially on multi-hop questions.
TriviaQA was excluded because its licence could not be verified. [MS MARCO](https://microsoft.github.io/msmarco/Notice.html)
is restricted to non-commercial research evaluation and excluded from training and publication.
General-web gate results are also excluded.
"""
    (HFDATA / "README.md").write_text("""---
license: cc-by-sa-4.0
language: [en]
configs:
- config_name: default
  data_files:
  - {split: train, path: train.jsonl}
  - {split: validation, path: valid.jsonl}
---
# LvW-Answer data

Use `prompt` as one user turn and `completion` as the assistant target. The URL list is in citation order.
The ID identifies a HotpotQA item or a zero-based line in NQ-open train. Validation is for training diagnostics.
""" + notes)
    files = [p for p in (OUT / "gguf").glob("LvW*.gguf")]
    q4, = [p for p in files if "Q4_K_M" in p.name]
    q8, = [p for p in files if "Q8_0" in p.name]
    formats = {"mlx": [OUT / "mlx/model.safetensors"], q4.name: [q4], q8.name: [q8]}
    for fmt in ("fp16", "int8"):
        formats[fmt] = [OUT / "onnx" / (fmt + ".onnx" + ext) for ext in ("", ".data")]
    lines = []
    for fmt, paths in formats.items():
        matches = sum(a == b for a, b in zip(parity["adapter"], parity[fmt], strict=True))
        lines.append(f"| {fmt} | {sum(p.stat().st_size for p in paths):,} | {matches}/{len(parity['adapter'])} |")
    concurrent = ""
    if not SUFFIX and (DATA / "concurrent-browser.json").exists():
        shared, _ = throughput("concurrent-browser")
        concurrent = f"A second run sharing the GPU with the 2B baseline measured {shared:.2f} tokens/s."
    passed = student["quality_pass"] and speed >= 15 and q4.stat().st_size <= 1500000000
    config = json.loads((DATA / ("adapters" + SUFFIX) / "adapter_config.json").read_text())
    size_note = "Q8_0 exceeds the deployment size limit. Use Q4_K_M for Webia." if q8.stat().st_size > 1500000000 else ""
    card = f"""---
license: apache-2.0
language: [en]
base_model: Qwen/Qwen3.5-{SIZE}
datasets: [{DATASET}]
tags: [mlx, gguf, onnx, lora]
---
# LvW-Answer {SIZE}

The release {'passed' if passed else 'failed'} the gate. This experimental model answers questions from up to five search snippets.
An answer ends in numbered citations or the model should return `Not in these results`. Verify every source.

## Install

Download a GGUF from `gguf/` for Webia or llama.cpp. Keep the LvW-Answer filename.
For MLX, download `mlx/` and load that directory with mlx-lm.
Use the [input formatter](https://github.com/Gitguy268/lvw-answer/blob/main/answer.py) as a single user message.
Disable thinking and use greedy decoding. The ONNX decoder runs one token per call and needs the matching external data file.
See [verify.py](https://github.com/Gitguy268/lvw-answer/blob/main/verify.py) for state initialization.

## Evaluation

The local frozen set contains {student['n']} real SearXNG searches with NQ-open dev questions.
The judge marked {student['answerable']} answerable. Accuracy measures agreement with references on that subset.
Both columns use MLX with the same prompt. Invalid non-refusals incur at least one unsupported citation.
The release GGUF may produce different text.

| Metric | Qwen3.5-{SIZE} | LoRA | Target |
|---|---:|---:|---:|
| Citation precision | {base['precision']:.2%} | {student['precision']:.2%} | ≥90% |
| Correct refusal | {base['correct_refusal']:.2%} | {student['correct_refusal']:.2%} | ≥80% |
| False refusal | {base['false_refusal']:.2%} | {student['false_refusal']:.2%} | ≤10% |
| Accuracy | {base['accuracy']:.2%} | {student['accuracy']:.2%} | +15 percentage points |

Accuracy changed by {student['gain']*100:+.2f} percentage points. Q4_K_M generated {speed:.2f} tokens/s on
the M4 in Chromium using Webia wllama ({backend}), excluding prefill and the first chunk. {concurrent}
Webia matched the MLX adapter text on {exact}/{len(warm)} warm benchmark prompts. Target ≥15 tokens/s
and ≤1.5 GB for the deployment GGUF. The gate SHA-256 is `{student['gate_sha256']}`.

| Format | Weight or graph bytes | Exact text matches against adapter |
|---|---:|---:|
""" + "\n".join(lines) + f"""

{size_note}
Parity is a small greedy smoke test. Quantization, floating-point differences and runtime templates can change the answer.
The ONNX tests use ONNX Runtime CPU. Webia uses GGUF.

## Training

Qwen3.5-{SIZE} by the Qwen Team (Apache-2.0), adapted with MLX LoRA over a 4-bit base.
Training used rank {config['lora_parameters']['rank']} on the last {config['num_layers']} layers for {config['iters']:,} iterations
with a learning rate of {config['learning_rate']:g}. The model is licensed under Apache-2.0. Training data has separate terms.
""" + notes
    (OUT / "README.md").write_text(card)
    for name in ("NOTICE", "LICENSE"):
        shutil.copyfile(name, OUT / name)
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        files.append(OUT / "mlx" / name)
    files.extend(p for group in formats.values() for p in group if p not in files)
    with (OUT / "SHA256SUMS").open("w") as out:
        for path in sorted(files):
            with path.open("rb") as f:
                print(hashlib.file_digest(f, "sha256").hexdigest(), " " + str(path.relative_to(OUT)), file=out)
    return [str(p.relative_to(OUT)) for p in files] + ["SHA256SUMS", "LICENSE", "NOTICE", "README.md"]


if __name__ == "__main__":
    allow = stage()
    if "--upload" in sys.argv:
        token = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
        api = HfApi(token=token)
        if api.whoami()["name"] != "Lucasgitguy-co":
            raise ValueError("Wrong HF account")
        for repo, kind, folder, patterns in [(DATASET, "dataset", HFDATA, ["train.jsonl", "valid.jsonl", "README.md"]),
                                              (MODEL, "model", OUT, allow)]:
            api.create_repo(repo, repo_type=kind, exist_ok=True)
            print(api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, allow_patterns=patterns))
            info = api.repo_info(repo, repo_type=kind, files_metadata=True)
            remote = {s.rfilename: s for s in info.siblings}
            digests = {name: sha for sha, name in (line.split() for line in (OUT / "SHA256SUMS").read_text().splitlines())}
            for p in patterns:
                if p not in remote or remote[p].size != (folder / p).stat().st_size:
                    raise RuntimeError(f"Upload mismatch for {p}")
                if kind == "model" and remote[p].lfs and remote[p].lfs.sha256 != digests[p]:
                    raise RuntimeError(f"Digest mismatch for {p}")
            print(f"Verified {repo} at {info.sha}")
