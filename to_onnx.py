"""Single-token Qwen3.5 text decoder. Stream weights externally to stay under the protobuf limit."""
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

OUT = Path("private/release" + os.getenv("LVW_SUFFIX", "")) / "onnx"


def norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def rotate(x, angle):
    a, b = x[:, :32], x[:, 32:64]
    c, s = angle.cos(), angle.sin()
    return torch.cat([a*c-b*s, a*s+b*c, x[:, 64:]], -1)


class Decoder(torch.nn.Module):
    def forward(self, token, position, kv, history, state, weights):
        hidden = weights["embed_tokens.weight"][token].float()
        angle = position * (10000000. ** (-torch.arange(32, dtype=torch.float32)/32))
        new_kv, new_history, new_state = [], [], []
        for i in range(24):
            prefix = f"layers.{i}."

            def w(name):
                return weights[prefix + name]

            def project(x, name):
                return F.linear(x.half(), w(name + ".weight")).float()

            x = norm(hidden, w("input_layernorm.weight"))
            if i % 4 == 3:
                q, gate = project(x, "self_attn.q_proj").reshape(8, 512).chunk(2, -1)
                k = project(x, "self_attn.k_proj").reshape(2, 256)
                v = project(x, "self_attn.v_proj").reshape(2, 256)
                q = rotate(norm(q, w("self_attn.q_norm.weight")), angle)
                k = rotate(norm(k, w("self_attn.k_norm.weight")), angle)
                cache = torch.cat([kv[i//4], torch.stack([k, v]).unsqueeze(2)], 2)
                new_kv.append(cache)
                query = q.reshape(2, 4, 256)
                probs = (query @ cache[0].transpose(1, 2) / 16).softmax(-1)
                y = (probs @ cache[1]).reshape(8, 256) * gate.sigmoid()
                attn = project(y.reshape(1, -1), "self_attn.o_proj")
            else:
                j = len(new_state)
                mix = project(x, "linear_attn.in_proj_qkv")
                window = torch.cat([history[j], mix], 0)
                new_history.append(window[1:])
                kernel = w("linear_attn.conv1d.weight").reshape(6144, 4).T
                q, k, v = F.silu((window * kernel).sum(0)).reshape(3, 16, 128).unbind(0)
                q = q / torch.sqrt(q.square().sum(-1, True) + 1e-6) / 128**.5
                k = k / torch.sqrt(k.square().sum(-1, True) + 1e-6)
                a = project(x, "linear_attn.in_proj_a") + w("linear_attn.dt_bias")
                decay = torch.exp(-w("linear_attn.A_log").exp() * F.softplus(a))
                beta = project(x, "linear_attn.in_proj_b").sigmoid().reshape(16, 1)
                memory = state[j] * decay.reshape(16, 1, 1)
                delta = (v - (memory @ k.unsqueeze(-1)).squeeze(-1)) * beta
                memory = memory + delta.unsqueeze(-1) * k.unsqueeze(1)
                new_state.append(memory)
                y = (memory @ q.unsqueeze(-1)).squeeze(-1)
                z = project(x, "linear_attn.in_proj_z").reshape(16, 128)
                y = norm(y, w("linear_attn.norm.weight")) * F.silu(z)
                attn = project(y.reshape(1, -1), "linear_attn.out_proj")
            hidden = hidden + attn
            x = norm(hidden, w("post_attention_layernorm.weight"))
            ff = F.silu(project(x, "mlp.gate_proj")) * project(x, "mlp.up_proj")
            hidden = hidden + project(ff, "mlp.down_proj")
        x = norm(hidden, weights["norm.weight"])
        logits = F.linear(x.half(), weights["embed_tokens.weight"]).float()
        return logits, torch.stack(new_kv), torch.stack(new_history), torch.stack(new_state)


def write_graph(weights, fmt):
    graph = onnx.load("private/decoder.onnx")
    inputs = list(graph.graph.input)
    del graph.graph.input[5:]
    extra = []
    filename = fmt + ".onnx.data"
    with (OUT / filename).open("wb") as file:
        for info in inputs[5:]:
            name = info.name
            data = weights[name].numpy()
            if fmt == "int8" and data.ndim == 2:
                scales = np.maximum(np.max(np.abs(data), axis=1) / 127, 6.1e-5).astype(np.float16)
                data = np.rint(data / scales[:, None]).clip(-127, 127).astype(np.int8)
                scale = name + "_scale"
                graph.graph.initializer.append(numpy_helper.from_array(scales, scale))
                extra.append(helper.make_node("DequantizeLinear", [name+"_q", scale], [name], axis=0))
                name += "_q"
            tensor = graph.graph.initializer.add()
            tensor.name = name
            tensor.dims.extend(data.shape)
            tensor.data_type = helper.np_dtype_to_tensor_dtype(data.dtype)
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in (("location", filename), ("offset", file.tell()), ("length", data.nbytes)):
                tensor.external_data.add(key=key, value=str(value))
            file.write(np.ascontiguousarray(data).data)
    for node in reversed(extra):
        graph.graph.node.insert(0, node)
    path = OUT / (fmt + ".onnx")
    onnx.save(graph, path)
    onnx.checker.check_model(str(path))
    print(path, (OUT / filename).stat().st_size)


if __name__ == "__main__":
    torch.set_num_threads(3)
    weights = {k.removeprefix("language_model.model."): v.half() if v.ndim == 2 else v.float()
               for k, v in load_file(OUT.parent / "mlx/model.safetensors").items()}
    assert weights["embed_tokens.weight"].shape in ((248320, 1024), (248320, 2048))
    args = (torch.tensor([1]), torch.tensor([1.]), torch.zeros(6, 2, 2, 1, 256),
            torch.zeros(18, 3, 6144), torch.zeros(18, 16, 128, 128), weights, {})
    torch.onnx.export(Decoder(), args, "private/decoder.onnx", dynamo=False, export_params=False,
                      opset_version=20, do_constant_folding=False,
                      input_names=["token", "position", "kv", "history", "state", *weights],
                      output_names=["logits", "new_kv", "new_history", "new_state"],
                      dynamic_axes={"kv": {3: "past"}, "new_kv": {3: "present"}})
    for name in ("fp16", "int8"):
        write_graph(weights, name)
