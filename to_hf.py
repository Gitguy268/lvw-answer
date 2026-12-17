"""Write the dequantized MLX language weights in Hugging Face layout for llama.cpp."""
import os
import json
import shutil
from pathlib import Path
import mlx.core as mx

out = Path("private/hf")
out.mkdir(exist_ok=True)
suffix = os.getenv("LVW_SUFFIX", "")
original = Path("private/base" + suffix)
weights = mx.load(str(next(original.glob("model*.safetensors"))))
fused = mx.load(f"private/release{suffix}/mlx/model.safetensors")
count = 0
for name, tensor in fused.items():
    key = name.replace("language_model.model.", "model.language_model.")
    if tensor.ndim == 2:
        if weights[key].shape != tensor.shape:
            raise ValueError(f"Bad shape: {key}")
        weights[key] = tensor.astype(weights[key].dtype)
        count += 1
if count < 100:
    raise ValueError("Missing language weights")
print("MLX linear and embedding matrices converted:", count)
mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "pt"})
for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json"):
    shutil.copyfile(original / name, out / name)
(out / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044], "do_sample": False}))
