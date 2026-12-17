#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="$PWD/private/cache" PATH="$PWD/.venv/bin:$PATH"
mkdir -p private logs
export LVW_SUFFIX=""
if [[ ${1:-} == *-2B ]]; then export LVW_SUFFIX="-2B"; fi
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
  baseline-2B)
    if ! test -s private/mlx-base-2B/config.json; then
      hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir private/base-2B
      python -m mlx_lm convert --hf-path private/base-2B --mlx-path private/mlx-base-2B -q --q-bits 4
    fi
    /usr/bin/time -l python -u eval.py base-2B ;;
  data) /usr/bin/time -l python -u distill.py ;;
  train|train-2B)
    suffix=${1#train}
    layers=12 epochs=2 lr=1e-4
    if [ "$suffix" = -2B ]; then
      layers=4 epochs=1 lr=5e-5
    fi
    test -s "private/base$suffix.json" && test -s private/data/train.jsonl || exit 1
    n=$(wc -l < private/data/train.jsonl)
    /usr/bin/time -l python -u -m mlx_lm lora --model "private/mlx-base$suffix" --train --data private/data --adapter-path "private/adapters$suffix" \
      --fine-tune-type lora --num-layers "$layers" --batch-size 1 --grad-accumulation-steps 4 \
      --max-seq-length 1024 --grad-checkpoint --mask-prompt --learning-rate "$lr" \
      --iters "$((n * epochs))" --steps-per-report 20 --steps-per-eval 200 --val-batches 16 --save-every 100 --seed 268
    ;;
  eval|eval-2B) /usr/bin/time -l python -u eval.py "student${1#eval}" ;;
  export|export-2B) bash export.sh ;;
  browser|browser-2B)
    (cd "${WEBIA:-/Volumes/SDrive/pro/webia-answer}" && npm ci --prefix tests/e2e --ignore-scripts --no-audit --no-fund && go build -o "$HF_HOME/../webia-serve" ./serve)
    node browser.mjs ;;
  research) python research_eval.py ;;
  publish|publish-2B) python publish.py --upload ;;
  *) echo 'usage: ./run.sh setup|collect|baseline|baseline-2B|data|train|train-2B|eval|eval-2B|export|export-2B|browser|browser-2B|research|publish|publish-2B'; exit 2 ;;
esac
