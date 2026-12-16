# LvW-Answer progress

## 2026-12-16 — project review and preflight

- The specified prompts directory was absent. Started under the approved sibling conventions. Received the full rules in chat and paused for plan approval.
- Read Webia and Retrofind READMEs and inspected their inference, server and result paths. Neither main branch has docs/PROGRESS.md. Prepared separate lvw-answer worktrees at 9c4b284 (Webia) and 144e212 (Retrofind). Webia has a model search only. Retrofind has a local /api/search endpoint. SearXNG on 8893 and Retrofind on 8898 both returned HTTP 200.
- Read wiki-model PROGRESS.md and the grounded BM25 implementation, plus scrapefire's README and search client. Use title-aware retrieval and keep actual result order for the gate.
- Downloaded NQ-open dev (3,610) and train (87,925). The collector saved 81 dev questions with real result sets at least 2.05 seconds between request starts, then repeatedly received insufficient results. Stopped the collector. No live training rows collected. The gate is incomplete.
- Modal rejected a minimal job due to the workspace spend limit. User chose local teacher and MLX. M4, 16 GB. Downloaded Qwen3.5-0.8B at 2fc06364715b967f1860aea9cf38778875588b17 and converted the base to MLX 4-bit using the existing cli-copilot environment before the pasted rules arrived. Cache and weights are in private/. Use project-local uv for subsequent runs.
- No baseline score, training, publication or pull requests yet.

## 2026-12-16 — approved local plan

- Modal volume list had no match for Answer. Set up uv on SDrive with Python 3.12.11, MLX 0.32.5 and mlx-lm 0.32.2. The HF cache lives under private/cache. No Modal credit spent.
- Resumed after 81 saves with English Google CSE and Bing through local SearXNG, with 2.05 seconds between starts. Live training queries restrict hits to English Wikipedia. Keep the general-web evaluation snippets local. NQ-open is CC BY-SA 3.0, HotpotQA and Wikipedia CC BY-SA 4.0. Omit unverified TriviaQA. MS MARCO is research evaluation only.
- An early smoke run on the first 4 incoming rows emitted bare citation numbers. Clarified the shared prompt with a formatting example before freezing. Use identical input and greedy decoding for both systems.

## 2026-12-16 — frozen baseline

- SearXNG collection completed with 300 NQ-open dev searches. First 81 used defaults, next 88 used English Google CSE and Bing, remaining 131 added Yandex, preferred non-Bing results and requested strict safe search after poor Bing relevance. Kept the irrelevant results. SHA-256 cbb88ec678ed78a0c1754fde8a8826f5af8d7bc588657428a1d5b3ac6ebcd2fb. Review locally in private/gate.html and private/base.html.
- The 4-bit MLX Qwen3.5-9B judge labeled 130 answerable and 170 unanswerable. Qwen3.5-0.8B 4-bit MLX base got 77/130 accurate, 222/582 supported citations including malformed-answer penalties, 0/170 correct refusals and 0/130 false refusals. Time 1,352.66 s, peak footprint 7,222,957,168 bytes. No human adjudication yet.
- Completed 2,000 SearXNG Wikipedia lookups using HotpotQA support titles. They are single-article results, not full general-web searches. Only the evaluation split uses general-web snippets.

## 2026-12-17 — distillation

- The pool contains 1,166 candidates from HotpotQA with shuffled live results and other Wikipedia excerpts, and NQ-open with BM25 Wikipedia snippets. Three live lookups per full group, with two more passages from HotpotQA. Removed private contact patterns and excluded dev questions.
- A pilot with a reference hint produced 0 exact abstentions in 24 attempts. Archived it outside training, removed the hint and restarted. The judge still sees the references for correctness and only one snippet per support decision.
- Webia branch passed 21 Node tests, go test and go vet. Retrofind passed 7 Python tests.
- Playwright Chromium exercised both application interfaces with fixture results and stub inference. Both linked [2] to the second result and rendered injected markup as plain text. The ONNX dry trace had 320 weight inputs and 5 runtime inputs.
