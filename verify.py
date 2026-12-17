"""Greedy end-to-end export comparisons, including prompt prefill and cache updates."""
import os
import gc
import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from answer import infer, load_model, prompt
from collect import DATA, GATE, rows

SUFFIX = os.getenv("LVW_SUFFIX", "")
RELEASE = DATA / ("release" + SUFFIX)


@contextmanager
def server(file, port=17891):
    with open("logs/llama.log", "a") as log:
        proc = subprocess.Popen(["llama-server", "-m", str(file), "--host", "127.0.0.1",
                                 "--port", str(port), "--jinja", "-c", "2048", "-np", "1"],
                                stdout=log, stderr=log)
        url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited, see logs/llama.log")
                try:
                    with urlopen(url + "/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server was not ready")
            yield url
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def llama(url, p):
    data = dict(messages=[dict(role="user", content=p)], temperature=0, max_tokens=64,
                chat_template_kwargs={"enable_thinking": False})
    req = Request(url + "/v1/chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as reply:
        return json.load(reply)["choices"][0]["message"]["content"].strip()


def onnx_answer(session, tok, p):
    import numpy as np
    tokens = tok.apply_chat_template([dict(role="user", content=p)], tokenize=True, return_dict=False,
                                     add_generation_prompt=True, enable_thinking=False)
    state = np.zeros((18, 16, 128, 128), np.float32)
    history = np.zeros((18, 3, 6144), np.float32)
    kv = np.zeros((6, 2, 2, 0, 256), np.float32)
    answer = []
    initial = len(tokens)
    for i, t in enumerate(tokens):
        args = dict(token=np.array([t], np.int64), position=np.array([i], np.float32),
                    kv=kv, history=history, state=state)
        y, kv, history, state = session.run(None, args)
        if i >= initial - 1:
            if not np.isfinite(y).all():
                raise ValueError("Non-finite ONNX logits")
            token = int(y.argmax())
            if token in tok.eos_token_ids:
                break
            answer.append(token)
            if len(answer) >= 64:
                break
            tokens.append(token)
    return tok.decode(answer).strip()


def compare():
    import mlx.core as mx
    import onnxruntime as ort
    tests = [prompt(r) for r in list(rows(GATE))[:3]]
    if SUFFIX:
        tests = [prompt(dict(question="What is the capital of Italy?",
                             results=[dict(title="Italy", content=snippet)]))
                 for snippet in ("Rome is the capital of Italy.", "Italy is in Europe.")]
    model = load_model(DATA / ("mlx-base" + SUFFIX), "private/adapters" + SUFFIX)
    tok = model[1]
    result = {"adapter": [infer(model, [p])[0] for p in tests]}
    del model
    gc.collect()
    mx.clear_cache()
    fused = load_model(RELEASE / "mlx")
    result["mlx"] = [infer(fused, [p])[0] for p in tests]
    del fused
    gc.collect()
    mx.clear_cache()
    for path in sorted((RELEASE / "gguf").glob("LvW*.gguf")):
        with server(path) as url:
            result[path.name] = [llama(url, p) for p in tests]
    print(result, flush=True)
    for fmt in ("fp16", "int8"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(RELEASE / "onnx" / (fmt + ".onnx")), opts, providers=["CPUExecutionProvider"])
        result[fmt] = [onnx_answer(sess, tok, p) for p in tests]
        print(fmt, result[fmt], flush=True)
        del sess
    (DATA / f"parity{SUFFIX}.json").write_text(json.dumps(result, indent=2))
    if len(result) != 6 or not all(all(texts) for texts in result.values()):
        raise RuntimeError("Missing or empty output")
    print({k: sum(a == b for a, b in zip(v, result["adapter"])) for k, v in result.items()})


if __name__ == "__main__":
    compare()
