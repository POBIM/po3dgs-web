# SPDX-License-Identifier: Apache-2.0
# Adapted from POMap (POMap/scripts/prepare_loma_coreml.py and build_loma_coreml_program.py).
"""Write the LoMa networks as ONNX graphs with FP16 weights that onnxruntime-web runs well on WebGPU.

Same weights as upstream; only the graphs change:

* detector: the CNN up to its logit map. NMS, top-K and sub-pixel refinement run in TypeScript
  (packages/sdk/src/loma/keypoints.ts), as desktop POMap runs them in Rust. The input is the
  normalized image. The three bicubic upsamples become bilinear, as in the Core ML detector that
  desktop POMap ships (the bicubic FP16 shader of onnxruntime-web 1.31.1 does not compile).
* descriptor: the export upsamples a 128-channel map to 784 x 784, adds a 1x1 convolution and
  samples the sum at the keypoints. All of that is linear, so the graph gathers only the sampled
  cells (16 of the coarse map, 4 of the convolution input); TypeScript computes the taps.
* matcher: fused MultiHeadAttention and RotaryEmbedding, q/k/v as separate blocks. It returns the
  two arg-max rows and the best score; the mutual check runs in TypeScript. The assignment head
  computes in FP32; with --layers32 the whole matcher does (closer to the original, slower, and
  the same download size).

usage: convert.py MODELS_DIR OUT_DIR [--layers32]    (needs numpy and onnx)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

SOURCES = {  # byte-identical to the assets of github.com/davnords/storage, release `loma`
    'loma_detector.onnx': 'b6af99c5e730034ac9b675d1ebe05d0679af4569a3c26f10a6a50f91e02dc512',
    'loma_descriptor_dedode_b.onnx': '82660a364299013618fe649092ebc4f617559f6a77e1ab5a3412be62a47ddc2d',
    'loma_matcher_B128.onnx': 'e71ad490d13713374433a7ef99a7b4f4877d09338e40f347b7e64cc90150ee16',
}
HEADS, DIM, LAYERS = 4, 64, 9
WIDTH = HEADS * DIM
# Head dimensions as [even | odd]: the interleaved rotary pairs become two halves.
PERM = np.concatenate([np.arange(0, DIM, 2), np.arange(1, DIM, 2)])


def load(models, name):
    data = (models / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCES[name], f'unexpected {name}'
    return onnx.load_from_string(data)


class Graph:
    """Collects nodes and initializers; floating-point initializers are stored as FP16."""

    def __init__(self):
        self.nodes, self.inits, self.names, self.n = [], {}, {}, 0

    def const(self, value, name=None):
        value = np.asarray(value)
        if name is None:  # both images use the same weights: store them once
            name = self.names.setdefault((value.dtype.str, value.shape, value.tobytes()), f'c{len(self.inits)}')
        self.inits[name] = N.from_array(value, name)
        return name

    def op(self, kind, *inputs, out=None, outputs=1, domain=None, **attrs):
        self.n += 1
        outs = [out] if out else [f'{kind.lower()}_{self.n}' + (f'_{i}' if outputs > 1 else '') for i in range(outputs)]
        inputs = [self.const(i) if isinstance(i, np.ndarray) else i for i in inputs]
        self.nodes.append(H.make_node(kind, inputs, outs, name=f'n{self.n}', domain=domain, **attrs))
        return outs if outputs > 1 else outs[0]

    def cast(self, x, to, out=None):
        return self.op('Cast', x, to=to, out=out)

    def model(self, name, inputs, outputs):
        used = {i for n in self.nodes for i in n.input}
        info = lambda items: [H.make_tensor_value_info(n, t, s) for n, t, s in items]
        g = H.make_graph(self.nodes, name, info(inputs), info(outputs), [v for k, v in self.inits.items() if k in used])
        m = H.make_model(g, opset_imports=[H.make_opsetid('', 18), H.make_opsetid('com.microsoft', 1)], producer_name='po3dgs-web')
        m.ir_version = 10
        onnx.checker.check_model(m)
        return m


def half(value):
    out = value.astype(np.float16)
    assert np.isfinite(out).all()
    return out


def backbone(source, wanted, replace={}):
    """The nodes of `source` needed for `wanted`, with FP16 weights; `replace` renames inputs."""
    need, kept = set(wanted), []
    for n in reversed(source.graph.node):
        if set(n.output) & need:
            for k, name in enumerate(n.input):
                n.input[k] = replace.get(name, name)
            kept.append(n)
            need |= set(n.input)
    g = Graph()
    g.nodes = kept[::-1]
    for i in source.graph.initializer:
        if i.name in need:
            value = N.to_array(i)
            g.const(half(value) if value.dtype == np.float32 else value, i.name)
    return g


def split_concat_conv(g, name):
    """conv1x1(concat(a, b)) as conv(a) + conv(b): the concat is the largest tensor of the graph."""
    k, concat = next((k, n) for k, n in enumerate(g.nodes) if list(n.output) == [name])
    conv = next(n for n in g.nodes if name in n.input)
    assert conv.op_type == 'Conv' and len(concat.input) == 2
    weight = N.to_array(g.inits[conv.input[1]])
    first = {'cat_2': 64}[name]
    attrs = {a.name: H.get_attribute_value(a) for a in conv.attribute}
    (a, b), out = concat.input, conv.output[0]
    parts = [
        H.make_node('Conv', [a, g.const(weight[:, :first], name + '_wa')], [name + '_a'], name=name + '_a', **attrs),
        H.make_node('Conv', [b, g.const(weight[:, first:], name + '_wb'), conv.input[2]], [name + '_b'], name=name + '_b', **attrs),
        H.make_node('Add', [name + '_a', name + '_b'], [out], name=name + '_add'),
    ]
    at = g.nodes.index(conv)
    g.nodes[at:at + 1] = parts
    del g.nodes[k]


def detector(source):
    # The caller normalizes the image; add_229 is 0 + slice_2.
    g = backbone(source, ['add_573'], {'div': 'image', 'add_229': 'slice_2'})
    for n in g.nodes:
        if n.op_type == 'Resize':
            for a in n.attribute:
                if a.name == 'mode':
                    a.s = b'linear'
    split_concat_conv(g, 'cat_2')
    # The last sum in FP32: neighbouring logits differ by less than an FP16 step.
    final = g.nodes.pop()
    assert final.output[0] == 'add_573'
    a, b = [g.cast(i, T.FLOAT) for i in final.input]
    g.op('Add', a, b, out='logits')
    return g.model('loma_detector', [('image', T.FLOAT16, [1, 3, 'height', 'width'])],
                   [('logits', T.FLOAT, [1, 1, 'height', 'width'])])


FULL, HALF = 784, 392


def descriptor(source):
    w = {i.name: N.to_array(i) for i in source.graph.initializer if 'layers.1.out_conv' in i.name}
    weight, bias = (w[f'desc.decoder.layers.1.out_conv.{k}'][:128] for k in ('weight', 'bias'))
    g = backbone(source, ['div_3', 'add_5'])
    split_concat_conv(g, 'cat_2')

    def sample(x, channels, cells, name, taps):  # sum of `taps` weighted cells per keypoint -> (channels, K)
        flat = g.op('Reshape', x, np.array([channels, cells], np.int64))
        got = g.op('Gather', flat, f'{name}_index', axis=1)
        got = g.op('Mul', got, g.cast(f'{name}_weight', T.FLOAT16))
        return g.op('ReduceSum', g.op('Reshape', got, np.array([channels, -1, taps], np.int64)), np.array([2], np.int64), keepdims=0)

    fine = sample('div_3', 32, FULL * FULL, 'fine', 4)
    coarse = sample('add_5', 128, HALF * HALF, 'coarse', 16)
    dense = g.op('MatMul', g.const(half(weight[:, :, 0, 0])), fine)
    # The bias is sampled too: it fades where a keypoint's taps leave the image.
    inside = g.cast('inside', T.FLOAT16)
    dense = g.op('Add', dense, g.op('Mul', g.const(half(bias.reshape(128, 1))), inside))
    out = g.op('Transpose', g.op('Add', dense, coarse), perm=[1, 0])
    g.cast(out, T.FLOAT, out='descriptors')
    return g.model('loma_descriptor', [
        ('image', T.FLOAT16, [1, 3, FULL, FULL]),
        ('fine_index', T.INT32, ['fine_taps']), ('fine_weight', T.FLOAT, ['fine_taps']),
        ('coarse_index', T.INT32, ['coarse_taps']), ('coarse_weight', T.FLOAT, ['coarse_taps']),
        ('inside', T.FLOAT, [1, 'count']),
    ], [('descriptors', T.FLOAT, ['count', 128])])


def matcher(source, layers32):
    w = {i.name: N.to_array(i) for i in source.graph.initializer}
    (frequencies,) = [v for v in w.values() if v.shape == (2, 32)]
    g = Graph()
    kind = T.FLOAT if layers32 else T.FLOAT16
    widened = {}

    def stored(value):  # FP16 in the file, whatever the network computes in
        name = g.const(half(value))
        if not layers32:
            return name
        if name not in widened:
            widened[name] = g.cast(name, T.FLOAT)
        return widened[name]

    def linear(x, weight, bias):
        return g.op('Add', g.op('MatMul', x, stored(weight.T)), stored(bias))

    def lin(x, name):
        return linear(x, w[name + '.weight'], w[name + '.bias'])

    def qkv_rows(t):  # the export interleaves q, k and v in the last axis of (heads, dim, 3)
        order = PERM if t < 2 else np.arange(DIM)
        return np.array([h * DIM * 3 + d * 3 + t for h in range(HEADS) for d in order])

    def attend(q, k, v):
        return g.op('MultiHeadAttention', q, k, v, domain='com.microsoft', num_heads=HEADS)

    def rope(x, position, cos, sin):
        return g.op('RotaryEmbedding', x, position, cos, sin, domain='com.microsoft', num_heads=HEADS, rotary_embedding_dim=DIM)

    def ffn(x, message, name):
        y = lin(g.op('Concat', x, message, axis=-1), name + 'ffn.0')
        y = g.op('LayerNormalization', y, stored(w[name + 'ffn.1.weight']), stored(w[name + 'ffn.1.bias']), axis=-1, epsilon=1e-5)
        y = g.op('Gelu', y, domain='com.microsoft')
        return g.op('Add', x, lin(y, name + 'ffn.3'))

    x, rotary = [], []
    for i in '01':
        # Keypoints stay FP32: the rotary phases reach tens of radians.
        phase = g.op('MatMul', f'kpts{i}', g.const(frequencies))
        flat = np.array([-1, DIM // 2], np.int64)
        rotary.append([f'position{i}'] + [g.cast(g.op('Reshape', g.op(f, phase), flat), kind) for f in ('Cos', 'Sin')])
        x.append(lin(g.cast(f'desc{i}', kind), 'model.input_proj'))
    for layer in range(LAYERS):
        name = f'model.transformers.{layer}.self_attn.'
        for i in range(2):
            q, k, v = [linear(x[i], w[name + 'Wqkv.weight'][qkv_rows(t)], w[name + 'Wqkv.bias'][qkv_rows(t)]) for t in range(3)]
            out = attend(rope(q, *rotary[i]), rope(k, *rotary[i]), v)
            x[i] = ffn(x[i], lin(out, name + 'out_proj'), name)
        name = f'model.transformers.{layer}.cross_attn.'
        qk, v = [[lin(x[i], name + n) for i in range(2)] for n in ('to_qk', 'to_v')]
        messages = [lin(attend(qk[i], qk[1 - i], v[1 - i]), name + 'to_out') for i in range(2)]
        x = [ffn(x[i], messages[i], name) for i in range(2)]
    f = 'model.log_assignment.8.final_proj'
    a, b = [g.op('Mul', lin(x[i], f), stored(np.float32(0.25))) for i in range(2)]
    if not layers32:
        a, b = g.cast(a, T.FLOAT), g.cast(b, T.FLOAT)
    similarity = g.op('MatMul', a, g.op('Transpose', b, perm=[0, 2, 1]))
    p = g.op('Mul', g.op('Softmax', similarity, axis=2), g.op('Softmax', similarity, axis=1))
    g.cast(g.op('ReduceMax', p, np.array([2], np.int64), keepdims=0), T.FLOAT, out='score0')
    g.cast(g.op('ArgMax', p, axis=2, keepdims=0), T.INT32, out='best0')
    g.cast(g.op('ArgMax', p, axis=1, keepdims=0), T.INT32, out='best1')
    inputs = []
    for i in '01':
        inputs += [(f'kpts{i}', T.FLOAT, ['batch', f'n{i}', 2]), (f'desc{i}', T.FLOAT, ['batch', f'n{i}', 128]),
                   (f'position{i}', T.INT64, ['batch', f'n{i}'])]
    return g.model('loma_matcher', inputs, [('score0', T.FLOAT, ['batch', 'n0']), ('best0', T.INT32, ['batch', 'n0']), ('best1', T.INT32, ['batch', 'n1'])])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--layers32', action='store_true', help='all of the matcher computes in FP32; the file stays FP16')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    built = {
        'detector': detector(load(a.models, 'loma_detector.onnx')),
        'descriptor': descriptor(load(a.models, 'loma_descriptor_dedode_b.onnx')),
        'matcher': matcher(load(a.models, 'loma_matcher_B128.onnx'), a.layers32),
    }
    manifest = {}
    for name, model in built.items():
        data = model.SerializeToString()
        digest = hashlib.sha256(data).hexdigest()
        file = f'loma_{name}.{digest[:12]}.onnx'
        for old in a.out.glob(f'loma_{name}.*.onnx'):
            old.unlink()
        (a.out / file).write_bytes(data)
        manifest[name] = {'file': file, 'bytes': len(data), 'sha256': digest}
        print(f'{file}  {len(data) / 1e6:.1f} MB  {len(model.graph.node)} nodes')
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
