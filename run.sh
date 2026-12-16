#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="$PWD/private/cache" PATH="$PWD/.venv/bin:$PATH"
mkdir -p private logs
case "${1:-}" in
  setup)
    uv venv --allow-existing --python 3.12 .venv
    uv pip install --link-mode copy -r requirements.txt
    bash fetch.sh
    hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir private/base
    test -f private/mlx-base/config.json || python -m mlx_lm convert --hf-path private/base --mlx-path private/mlx-base -q --q-bits 4
    ;;
  collect) python prepare.py; python collect.py; python eval.py freeze ;;
  baseline) /usr/bin/time -l python -u eval.py base ;;
  data) /usr/bin/time -l python -u distill.py ;;
  train)
    test -s private/base.json && test -s private/data/train.jsonl || exit 1
    n=$(wc -l < private/data/train.jsonl)
    /usr/bin/time -l python -u -m mlx_lm lora --model private/mlx-base --train --data private/data --adapter-path private/adapters \
      --fine-tune-type lora --num-layers 12 --batch-size 1 --grad-accumulation-steps 4 \
      --max-seq-length 1024 --grad-checkpoint --mask-prompt --learning-rate 1e-4 \
      --iters "$((n * 2))" --steps-per-report 20 --steps-per-eval 200 --val-batches 16 --save-every 100 --seed 268
    ;;
  eval) /usr/bin/time -l python -u eval.py student ;;
  export) bash export.sh ;;
  browser)
    (cd "${WEBIA:-/Volumes/SDrive/pro/webia-answer}" && npm ci --prefix tests/e2e --ignore-scripts --no-audit --no-fund && go build -o "$HF_HOME/../webia-serve" ./serve)
    node browser.mjs ;;
  research) python research_eval.py ;;
  publish) python publish.py --upload ;;
  *) echo 'usage: ./run.sh setup|collect|baseline|data|train|eval|export|browser|research|publish'; exit 2 ;;
esac
