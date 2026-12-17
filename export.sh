#!/bin/bash
set -euo pipefail
LLAMA_CPP=${LLAMA_CPP:-$HOME/lfm3-fable-tools/llama.cpp}
suffix=${LVW_SUFFIX:-}
size=${suffix#-}
out=private/release$suffix
mkdir -p "$out/gguf" "$out/onnx"
dot_clean -m "private/adapters$suffix" "private/mlx-base$suffix"
python -m mlx_lm fuse --model "private/mlx-base$suffix" --adapter-path "private/adapters$suffix" --save-path "$out/mlx" --dequantize
dot_clean -m "$out/mlx"
python to_hf.py
# Webia's wllama 3.13 requires separate ssm_beta/alpha and attn_qkv/gate weights.
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python - private/hf --no-mtp --outtype f16 --outfile private/f16.gguf <<'PYTHON'
import convert_hf_to_gguf
from conversion.qwen import Qwen3_5TextModel
Qwen3_5TextModel._SHARED_INPUT_MERGES = ()
convert_hf_to_gguf.main()
PYTHON
for quant in Q4_K_M Q8_0; do
    llama-quantize private/f16.gguf "$out/gguf/LvW-Answer-${size:-0.8B}-$quant.gguf" "$quant"
done
python to_onnx.py
dot_clean -m "$out"
python verify.py
