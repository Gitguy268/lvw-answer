#!/bin/bash
set -eu
mkdir -p private logs
for split in dev train; do
  test -s private/$split.jsonl || curl -fsSL --retry 3 "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.$split.jsonl" -o private/$split.jsonl
done
shasum -a 256 -c <<'HASH'
f15567f38099f3615f5b8a685c0aef449c11ad90d3da3735e8d1b98115b40616  private/dev.jsonl
0c93aaf13b12f855628489665e4ef85ffb8573ad444646f11f4fabdc57a0aabf  private/train.jsonl
HASH
hf download mlx-community/Qwen3.5-9B-4bit --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53 --local-dir private/teacher --max-workers 1
hf download hotpotqa/hotpot_qa --repo-type dataset --revision 1908d6afbbead072334abe2965f91bd2709910ab distractor/train-00000-of-00002.parquet --local-dir private
hf download microsoft/ms_marco --repo-type dataset --revision a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a v2.1/validation-00000-of-00001.parquet --local-dir private
