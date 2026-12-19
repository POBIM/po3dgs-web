# SPDX-License-Identifier: MIT
"""Turns the published EoMT model into the file the web app loads.

    pip install -r requirements.txt
    python convert.py <folder with config.json and model.safetensors> <output folder>

The source is https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x (MIT). The result is an
ONNX graph with half precision weights: a photo of 640 x 640 in, and for each of 200 queries the
probability of 133 classes and a mask of 160 x 160 out.
"""
import hashlib
import json
import sys
from pathlib import Path

import onnx
import onnxslim
import torch
from onnxconverter_common import float16
from transformers import EomtForUniversalSegmentation

# The small model at revision 10f5326794a8ce7e0e975791033ae1c13aec3767, and the base model at
# 1ac497947a2410fdb05279c5907c5209af37b9f1.
KNOWN = {
    "small": "516b0b23acace639cc27739593881dda1c0010b3bec06aae138b615717fb8855",
    "base": "a218e385e5519f05c6d6fc8175f9dac132f4545682ed432be6285e9dc91e9461",
}


class Network(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model(pixel_values=image)
        # The last class means "nothing here".
        return out.class_queries_logits.softmax(-1)[0, :, :-1], out.masks_queries_logits[0]


def to_half(model: onnx.ModelProto) -> onnx.ModelProto:
    """FP16 in and inside, FP32 out: not every browser can read FP16 results as numbers."""
    del model.graph.value_info[:]
    half = float16.convert_float_to_float16(model, keep_io_types=False)
    for output in half.graph.output:
        inner = f"{output.name}_half"
        for node in half.graph.node:
            node.output[:] = [inner if name == output.name else name for name in node.output]
            node.input[:] = [inner if name == output.name else name for name in node.input]
        half.graph.node.append(onnx.helper.make_node("Cast", [inner], [output.name], to=onnx.TensorProto.FLOAT))
        output.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    del half.graph.value_info[:]
    onnx.checker.check_model(half)
    return half


def main() -> None:
    source, out = map(Path, sys.argv[1:3])
    digest = hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest()
    if digest not in KNOWN.values():
        sys.exit(f"{source}/model.safetensors is not a file this script knows: {digest}")
    model = EomtForUniversalSegmentation.from_pretrained(source, attn_implementation="eager", use_safetensors=True).eval()
    out.mkdir(parents=True, exist_ok=True)
    full = out / "full.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            Network(model), torch.zeros(1, 3, 640, 640), str(full),
            input_names=["image"], output_names=["classes", "masks"], opset_version=17, dynamo=False,
        )
    data = to_half(onnxslim.slim(str(full))).SerializeToString()
    full.unlink()
    sha256 = hashlib.sha256(data).hexdigest()
    name = f"eomt-{sha256[:8]}.onnx"
    (out / name).write_bytes(data)
    manifest = {"network": {"file": name, "bytes": len(data), "sha256": sha256}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{name}: {len(data) / 1e6:.1f} MB")


main()
