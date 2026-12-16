#!/bin/bash
set -euo pipefail
LLAMA_CPP=${LLAMA_CPP:-$HOME/lfm3-fable-tools/llama.cpp}
out=private/release
mkdir -p "$out/gguf" "$out/onnx"
dot_clean -m private/adapters private/mlx-base
python -m mlx_lm fuse --model private/mlx-base --adapter-path private/adapters --save-path "$out/mlx" --dequantize
dot_clean -m "$out/mlx"
python to_hf.py
python "$LLAMA_CPP/convert_hf_to_gguf.py" private/hf --no-mtp --outtype f16 --outfile private/f16.gguf
for quant in Q4_K_M Q8_0; do
    llama-quantize private/f16.gguf "$out/gguf/LvW-Answer-0.8B-$quant.gguf" "$quant"
done
python to_onnx.py
dot_clean -m "$out"
python verify.py
