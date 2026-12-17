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
- At 01:36 CET, the local judge had processed 1,088 candidates, accepting 487 cited answers and 347 abstentions and dropping 254. No remote compute.
- Distillation finished at 01:44 CET in 6,217 s, peak memory footprint 8,452,133,904 bytes. Of 1,166 candidates the judge kept 511 cited answers and 393 abstentions and dropped 262. After deterministic sampling, training has 648 rows (383 HotpotQA, 265 NQ-open, 162 refusals), validation 32 (20 HotpotQA, 12 NQ-open, 8 refusals).
- Started 0.8B MLX LoRA. Rank 8 across 12 layers, 2.706 million trainable parameters. Initial validation loss 2.643.
- Final 0.8B checkpoint at iteration 1,296. Two epochs in 5,851.26 s. Validation loss 0.442 at the end, lowest sampled loss 0.190 at 1,000. Used the final checkpoint as planned. Peak RSS 7,648,460,800 bytes, macOS peak footprint 22,269,574,672 bytes including memory under pressure. The machine used swap.
- The student refused 82/130 answerable questions and 136/170 unanswerable ones. That fails false refusal. Queued the 2B comparison after export, with its own baseline before training. Use the existing 4-bit MLX conversion of Qwen3.5-2B from cli-copilot, one epoch on 4 layers at 5e-5 to limit memory use and large changes to the base.
- Final MLX gate, 0.8B: 51/82 citations supported (62.20%), 29/130 accurate (22.31%, down 36.92 points), 80.00% correct refusal, 63.08% false refusal. Failed. The evaluation process returned its report, then the active shell read a shifted line because run.sh was edited during evaluation. Recheck the report from the saved prompts and judgments with the current script.
- Rechecking the cached base-comparison run completed cleanly and produced a byte-identical student.json. MS MARCO validation, first 100 rows, first five passages: abstained on 53 of the 62 no-answer references. Two of 19 generated citations matched a selected passage. This is a separate research sanity check, with no MS MARCO inputs in public artifacts.
- Q4_K_M is 534,701,664 bytes, Q8_0 is 811,841,120 bytes. Both and the fused MLX and FP16 ONNX matched adapter output 3/3 on frozen rows. Retrofind draft PR https://github.com/Gitguy268/retrofind/pull/1. Playwright Chromium against localhost server.py and the real Q4_K_M model reproduced all three answers and both citation links. All PR checks passed.
- Webia loading initially failed. The bundled wllama could not find blk.0.ssm_beta.weight in the merged projection layout. Disabled the converter's shared-input merges for Qwen3.5. Final Q4_K_M is 529,296,992 bytes and final Q8_0 is 811,843,168 bytes. Re-ran llama-server on both and Chromium Retrofind on the updated Q4_K_M. Both GGUFs, MLX, FP16 ONNX and INT8 ONNX matched the three adapter answers. ONNX INT8 is particularly slow on CPU.
- Chromium loaded the final Q4_K_M directly from SDrive. In Webia, wllama WebGPU measured 37.05 tokens/s on 10 warm prompts, prefill and initial chunk excluded, with the CPU verification paused. Draft PR https://github.com/Gitguy268/webia/pull/8.
- A second browser run overlapped the 2B baseline on the same M4 and measured 13.46 tokens/s. Use the isolated measurement for the speed gate and report both.
- GitHub repository https://github.com/Gitguy268/lvw-answer created, push verified by fetch and CI passed. Webia PR passed macOS, Linux, Windows and site CI. Retrofind PR passed all checks.
- Qwen3.5-2B MLX 4-bit baseline on the same hashes: 96/130 accurate (73.85%), 313/599 supported (52.25%), 1/170 correct refusal, no false refusals. Started LoRA, 1.402M trainable parameters and initial validation loss 2.226.
- Published the 0.8B model (HF revision 0a4b0a89c0565e70f88e66920d8cdb40cade9d7a) and dataset (532c511346724214a4afa6738852cb545cc57a75). Verified every upload size and all 8 model LFS SHA-256 values.
- 2B LoRA completed in 2,552.78 s, 648 steps. Peak RSS 7,812,218,880 bytes, peak footprint 16,211,223,456. Final validation loss 0.280. On the frozen gate, 81/91 supported citations (89.01%), 147/170 correct refusals (86.47%), 62/130 false refusals (47.69%) and 56/130 accurate answers (43.08%, down 30.77 points). The 2B model also failed.
- The 2B exports weigh 1,274,396,256 bytes for Q4_K_M and 2,012,012,128 bytes for Q8_0. Only Q4_K_M fits 1.5 GB. Both GGUFs and fused MLX reproduced both adapter answers on short smoke tests. Retrofind with Q4_K_M and three frozen searches reproduced two refusals and one answer with a working [2] link.
- Built a local comparison in private/review.html for the 300 cases. Verified all four sets of metrics against saved records. Playwright confirmed the answerability and false refusal filters match the reported counts.
- Refreshed the 0.8B model card with the training settings at 4667d65770b81e8ecaa8530081ecee704b5f3067. Verified sizes and model LFS hashes. Dataset revision unchanged.
- At 05:09 CET default SearXNG returned zero general results due to provider limits. A live search for “!yandex capital of Italy” through each app returned 10 results, of which 5 went to the 2B Q4_K_M model. Webia with wllama and Retrofind with llama-server both displayed “Rome [1]”. Chromium verified the citation URL against the first search result in each app. Local defaults unchanged.
- Both ONNX exports also matched 2/2 on the 2B smoke tests. INT8 inference on CPU was slow. The M4 Webia WebGPU benchmark measured 27.93 tokens/s for 2B Q4_K_M. Comparing browser text with the 10 corresponding MLX gate generations gave 10/10 exact matches for 0.8B and 8/10 for 2B. On 2B, question 4 changed to a refusal and question 9 changed wording.
- Published the 2B model at 345514eb4c507558fbdecd31edab54b73fe6a87c and updated the 0.8B card at 573b0055f392e76b19df27bbb96aaca11be84fd5. Both cards report browser agreement. Checked public access, inventories, sizes and hashes for 16 files per model and 3 dataset files, including all 16 model LFS hashes. Both models failed the quality gate. Neither is selected for deployment.
- All 5 local Python tests, shellcheck, Python compilation, Node syntax and git diff checks passed. Both application pull requests are open drafts with passing checks.
