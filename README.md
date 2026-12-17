# LvW-Answer

LvW-Answer turns numbered search snippets into one short answer with links such as [1][2], or returns exactly `Not in these results`. It runs locally. Check the cited text before using an answer.

## Results

The 0.8B model failed the quality gate. It often abstains even with sufficient evidence. Both integrations remain in draft for review. The M4 Webia benchmark measured 37.05 tokens/s with the 529,296,992-byte Q4_K_M model, excluding prefill and the first streamed chunk. Throughput fell to 13.46 tokens/s when sharing the GPU with the 2B baseline.

| Model | Citation precision | Correct refusal | False refusal | Accuracy |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 38.14% | 0% | 0% | 59.23% |
| LvW-Answer 0.8B | 62.20% | 80% | 63.08% | 22.31% |

[Model files](https://huggingface.co/Lucasgitguy-co/LvW-Answer-0.8B) · [Training data](https://huggingface.co/datasets/Lucasgitguy-co/LvW-Answer) · [Webia PR](https://github.com/Gitguy268/webia/pull/8) · [Retrofind PR](https://github.com/Gitguy268/retrofind/pull/1)

## Install

Use Apple Silicon, Python 3.12, uv, Node, Go and llama.cpp. Point `LLAMA_CPP` at a llama.cpp source checkout with its Python converter. The tested converter revision is `ad9d9e8f50e6ff9a6bfbbdd3aef6d74a8428cf4e`. Set `WEBIA` to the Webia checkout with the answer tool. Run the scripts with Bash.

```sh
git clone https://github.com/Gitguy268/lvw-answer
cd lvw-answer
./run.sh setup
```

Setup downloads the base, local teacher and question sources. MS MARCO is for non-commercial research evaluation only. The project keeps weights and search records under the ignored `private/` directory. Leave TMPDIR on the internal disk.

## Use

Put the Q4_K_M file in Webia’s models folder and keep the LvW-Answer filename prefix. Start Retrofind and Webia locally. Choose Web search via Retrofind for the next question. The question goes to Retrofind and its search engines. The snippets and the answer stay on the device.

For Retrofind alone, start `llama-server -m path/to/model.gguf --host 127.0.0.1 --port 8899 -c 2048` and add `--answer-port 8899` to the server.py command. The first five nonempty results keep their order. Both apps treat malformed citations as an abstention.

For Python, pass `answer.prompt({"question": question, "results": hits})` as one user message with thinking disabled and greedy decoding. Each hit has a title and content. Keep its URL separately and resolve each one-based citation against the same list. Never interpret generated text as HTML.

## Reproduce

| Stage | What runs |
|---|---|
| `./run.sh collect` | Collect held-out NQ-open dev queries first, then Wikipedia title lookups for HotpotQA, through SearXNG on 8893. Requests start at least 2.05 seconds apart. |
| `./run.sh baseline` | Measure the base and label answerability with the teacher. Review private/gate.html and private/base.html locally. |
| `./run.sh data` | Build Wikipedia contexts, distill with Qwen3.5-9B, reject unverifiable answers and balance each split to 25% abstentions. |
| `./run.sh train` | Fit a prompt-masked LoRA on the 4-bit MLX base. |
| `./run.sh eval` | Score the student on the same frozen inputs and labels. Review private/student.html. |
| `./run.sh research` | Run an auxiliary MS MARCO validation check. Passage selection is a relevance signal, not proof of entailment. |
| `./run.sh export` | Fuse MLX, convert GGUF Q4_K_M and Q8_0 and export single-token ONNX FP16 and weight-only INT8. Compare greedy text with the adapter. |
| `./run.sh browser` | Time Q4_K_M inside Webia in Chromium on the Mac. |
| `./run.sh publish` | Build cards, upload only the listed release files and compare remote sizes. Requires the maintainer’s HF account. |

Live searches change with time and provider availability. A fresh collection creates a different gate. Keep the original JSONL files and their SHA-256 stamps together. The original run added search engines after some providers became unavailable, as recorded in PROGRESS.md. SearXNG Wikipedia lookups return one lead per article. The data builder shuffles these with supporting passages and distractors. NQ-open training retrieval uses the reference answer to find Wikipedia evidence. The test query contains only the question.

## Evaluation

Use 300 distinct real search result sets. Judge each cited snippet independently. A malformed non-refusal incurs at least one unsupported citation. Score accuracy on answerable questions against reference answers. Only the exact refusal string counts as an abstention. Qwen3.5-9B provides automatic judgments, which can miss aliases, multi-hop support or changes since the reference date. Training validation is separate from the gate.

For the larger candidate, use `baseline-2B`, `train-2B` and `eval-2B` in order after the data stage. Both variants use the same frozen inputs and labels. Keep each run's artifacts separate. Archive the adapter and corresponding cached outputs, judgments and report before retraining.

The targets are citation precision of at least 90%, correct refusal of at least 80%, false refusal of at most 10% and an accuracy gain of at least 15 percentage points over the same base. The deployment GGUF must fit 1.5 GB and reach 15 decoded tokens/s in Webia on the M4.

## Licence

Apache-2.0 for code and model. The adapted dataset is CC BY-SA 4.0. See [NOTICE](NOTICE) for source licences and attribution. Raw general-web results and MS MARCO are excluded from public artifacts.
