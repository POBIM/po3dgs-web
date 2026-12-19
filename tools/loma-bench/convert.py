# SPDX-License-Identifier: Apache-2.0
# Adapted from POMap (POMap/scripts/prepare_loma_coreml.py and build_loma_coreml_program.py).
"""Write the LoMa-B networks for WebGPU: weights for our own shaders, and an ONNX graph.

The weights are the ones their authors trained on commercially licensed data only. They publish
them as a PyTorch checkpoint, which is a ZIP file of plain arrays: numpy reads it, PyTorch is not
needed. The detector's weights come from its ONNX file.

* detector (DaD) and descriptor (DeDoDe-G: DINOv2 ViT-L/14 beside a VGG-19, and a decoder) run in
  the shaders of packages/sdk/src/loma/net.ts. They get their weights here as 4x4 blocks, in the
  order the shaders read them. Batch norms are folded into their convolutions. The linear layers of
  the ViT, 93% of all weights, are stored with 4 bits a weight (blocks of 32 weights with a scale
  and an offset each); everything else is FP16. The ViT sees the image at 448 x 448 instead of
  784 x 784, so its position embedding is resized here.
* matcher: an ONNX graph written from the checkpoint, for onnxruntime-web. It has fused
  MultiHeadAttention and RotaryEmbedding, and q/k/v as separate blocks. It returns the two arg-max
  rows and the best score; the mutual check runs in TypeScript. The assignment head computes in FP32.

usage: convert.py MODELS_DIR OUT_DIR    (needs numpy and onnx; 2 GB of memory, no GPU)
"""
import argparse
import hashlib
import json
import mmap
import pickle
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

SOURCES = {  # assets of github.com/davnords/storage, release `loma`
    'loma_detector.onnx': 'b6af99c5e730034ac9b675d1ebe05d0679af4569a3c26f10a6a50f91e02dc512',
    'commercial_loma_B.pt': 'aa7a11127734de4d52334edb3a9daf697441fcb572f83132be859f1d9cd1dc8a',
}
HEADS, DIM, LAYERS = 4, 64, 9
WIDTH = HEADS * DIM
# Head dimensions as [even | odd]: the interleaved rotary pairs become two halves.
PERM = np.concatenate([np.arange(0, DIM, 2), np.arange(1, DIM, 2)])


def checked(models, name):
    digest = hashlib.sha256()
    with open(models / name, 'rb') as f:
        while block := f.read(1 << 24):
            digest.update(block)
    assert digest.hexdigest() == SOURCES[name], f'unexpected {name}'
    return models / name


def checkpoint(path):
    """The tensors of a PyTorch checkpoint as FP32 arrays, each read when it is asked for."""
    archive, file = zipfile.ZipFile(path), open(path, 'rb')
    data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    index = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
    types = {'FloatStorage': '<f4', 'BFloat16Storage': '<u2', 'LongStorage': '<i8'}

    def rebuild(storage, offset, size, stride, *_):
        def read():
            kind, key, count = storage
            info = archive.getinfo(f'{index[:-len("data.pkl")]}data/{key}')
            assert info.compress_type == zipfile.ZIP_STORED
            name, extra = struct.unpack_from('<HH', data, info.header_offset + 26)
            flat = np.frombuffer(data, types[kind], count, info.header_offset + 30 + name + extra)
            x = np.lib.stride_tricks.as_strided(flat[offset:], size, [s * flat.itemsize for s in stride])
            # A BF16 number is the upper half of an FP32 number.
            return (x.astype(np.uint32) << 16).view(np.float32) if kind == 'BFloat16Storage' else np.array(x)
        return read

    class Reader(pickle.Unpickler):  # allows tensors and nothing else
        def find_class(self, module, name):
            if (module, name) == ('collections', 'OrderedDict'):
                return OrderedDict
            if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
                return rebuild
            if module == 'torch' and name in types:
                return name
            raise pickle.UnpicklingError(f'{module}.{name} in a checkpoint')

        def persistent_load(self, pid):
            _, kind, key, _, count = pid
            return kind, key, count

    with archive.open(index) as f:
        tensors = Reader(f).load()

    class Tensors:
        def __contains__(self, name):
            return name in tensors

        def __getitem__(self, name):
            return tensors[name]()

    return Tensors()


class Graph:
    """Collects nodes and initializers; floating-point initializers are stored as FP16."""

    def __init__(self):
        self.nodes, self.inits, self.names, self.n = [], {}, {}, 0

    def const(self, value, name=None):
        value = np.asarray(value)
        if name is None:  # both images use the same weights: store them once
            key = (value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).digest())
            name = self.names.setdefault(key, f'c{len(self.inits)}')
        if name not in self.inits:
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


DESCRIPTOR = 256
VIT_LAYERS = 24
VIT_GRID = 32  # patches a side, of 14 pixels each
BLOCK = 32  # weights that share a scale and an offset
PART_SIZE = 80_000_000  # bytes of a file at most: GitHub takes none over 100 MB


def cubic_matrix(source, target):
    """DINOv2's bicubic interpolation of one axis of its position embedding, as a matrix."""
    scale, a = (target + 0.1) / source, -0.75
    matrix = np.zeros((target, source))
    for i in range(target):
        at = (i + 0.5) / scale - 0.5
        cell = int(np.floor(at))
        for k in range(-1, 3):
            d = abs(at - cell - k)
            weight = (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1 if d <= 1 else a * (d ** 3 - 5 * d ** 2 + 8 * d - 4) if d < 2 else 0
            matrix[i, min(max(cell + k, 0), source - 1)] += weight
    return matrix


class Weights:
    """FP16 weights in the order the shaders read them, in parts that GitHub and WebGPU take."""

    def __init__(self):
        self.index, self.parts = {}, [bytearray()]

    def add(self, name, value):
        raw = np.ascontiguousarray(value).tobytes()
        if len(self.parts[-1]) and len(self.parts[-1]) + len(raw) > PART_SIZE:
            self.parts.append(bytearray())
        part = self.parts[-1]
        self.index[name] = [len(self.parts) - 1, len(part), len(raw)]
        part.extend(raw + bytes(-len(raw) % 256))  # WebGPU binds at multiples of 256

    def vector(self, name, value):
        self.add(name, half(np.pad(value, (0, -len(value) % 4))))

    def dense(self, name, weight, bias=None):
        """(outputs, inputs, taps...) as 4x4 blocks: output group, input group, tap, input, output."""
        out, inp = weight.shape[:2]
        x = np.pad(weight.reshape(out, inp, -1), ((0, -out % 4), (0, -inp % 4), (0, 0)))
        x = x.reshape(x.shape[0] // 4, 4, x.shape[1] // 4, 4, x.shape[2]).transpose(0, 2, 4, 3, 1)
        self.add(name + '.w', half(x))
        if bias is not None:
            self.vector(name + '.b', bias)

    def depthwise(self, name, weight, bias):
        """(channels, 1, 5, 5) as channel group, tap, channel."""
        x = weight.reshape(len(weight) // 4, 4, 25).transpose(0, 2, 1)
        self.add(name + '.w', half(x))
        self.vector(name + '.b', bias)

    def packed(self, name, weight, bias):
        """(inputs, outputs) with 4 bits a weight."""
        inputs, outputs = weight.shape
        x = weight.T.reshape(outputs, inputs // BLOCK, BLOCK)
        low, high = np.minimum(x.min(axis=2), 0), np.maximum(x.max(axis=2), 0)
        scale = half((high - low) / 15)
        safe = np.where(scale == 0, 1, scale).astype(np.float32)
        zero = np.clip(np.round(-low / safe), 0, 15)
        q = np.clip(np.round(x / safe[:, :, None]) + zero[:, :, None], 0, 15).astype(np.uint8)
        b = q.reshape(outputs // 4, 4, inputs // 4, 4).transpose(0, 2, 3, 1)  # (column group, input group, input, column)
        self.add(name + '.w', np.stack([b[:, :, 0] | b[:, :, 1] << 4, b[:, :, 2] | b[:, :, 3] << 4], axis=2).astype(np.uint8))
        both = np.stack([scale, half((-zero * scale).astype(np.float32))], axis=0)  # (2, outputs, blocks)
        self.add(name + '.s', both.reshape(2, outputs // 4, 4, -1).transpose(1, 3, 0, 2).astype(np.float16))
        self.vector(name + '.b', bias)


def stage(s, name, read, hidden, joined):
    """One decoder stage; `joined` channels of its input come from the encoder, the rest from the stage before."""
    weight, bias = read('block1.0')
    if joined:
        s.dense(name + '.in0', weight[:, :joined])
        s.dense(name + '.in1', weight[:, joined:], bias)
    else:
        s.dense(name + '.in0', weight, bias)
    s.dense(name + '.mid', *read('block1.3'))
    for k in range(hidden):
        s.depthwise(f'{name}.dw{k}', *read(f'hidden_blocks.{k}.0'))
        s.dense(f'{name}.pw{k}', *read(f'hidden_blocks.{k}.3'))


def detector(s, source):
    ini = {i.name: N.to_array(i).astype(np.float32) for i in source.graph.initializer if i.name.startswith('det.')}
    convs = {n.input[1].removesuffix('.weight') for n in source.graph.node if n.op_type == 'Conv'}

    def read(name):
        assert name in convs
        return ini[name + '.weight'], ini[name + '.bias']

    for k in (0, 4, 8, 11, 15, 18):
        s.dense(f'det.enc{k}', *read(f'det.encoder.layers.{k}'))
    for stride, joined in ((8, 0), (4, 256), (2, 128), (1, 64)):
        name = f'det.decoder.layers.{stride}.'
        stage(s, f'det.{stride}', lambda k: read(name + k), 3, joined)
        weight, bias = read(name + 'out_conv')
        s.dense(f'det.{stride}.logit', weight[:1], bias[:1])
        if stride > 1:
            s.dense(f'det.{stride}.context', weight[1:], bias[1:])


def descriptor(s, w):
    def read(name):
        """A convolution with the batch norm that follows it, if there is one, folded in."""
        weight, bias = w[name + '.weight'], w[name + '.bias']
        stem, number = name.rsplit('.', 1)
        norm = f'{stem}.{int(number) + 1}' if number.isdigit() else ''
        if norm + '.running_var' in w:
            scale = w[norm + '.weight'] / np.sqrt(w[norm + '.running_var'] + np.float32(1e-5))
            weight = weight * scale.reshape(-1, 1, 1, 1)
            bias = (bias - w[norm + '.running_mean']) * scale + w[norm + '.bias']
        return weight, bias

    for k in (0, 3, 7, 10, 14, 17, 20, 23, 27, 30, 33, 36):
        s.dense(f'desc.enc{k}', *read(f'_descriptor.encoder.vgg.layers.{k}'))

    vit = '_descriptor.encoder.frozen_dinov2.dinov2_vitl14.'
    position = w[vit + 'pos_embed'][0]
    side = int(np.sqrt(len(position) - 1))
    resize = cubic_matrix(side, VIT_GRID).astype(np.float32)
    patches = np.einsum('yj,xi,jic->yxc', resize, resize, half(position[1:]).astype(np.float32).reshape(side, side, -1), optimize=True)
    s.add('vit.position', half(patches.reshape(VIT_GRID ** 2, -1)))
    s.add('vit.class', half(w[vit + 'cls_token'][0] + position[:1]))
    weight = w[vit + 'patch_embed.proj.weight']
    s.dense('vit.patch', weight.reshape(len(weight), -1), w[vit + 'patch_embed.proj.bias'])  # channel, row, column
    for layer in range(VIT_LAYERS):
        p = f'{vit}blocks.{layer}.'
        for k in ('norm1', 'norm2'):
            s.vector(f'vit.{layer}.{k}.s', w[p + k + '.weight'])
            s.vector(f'vit.{layer}.{k}.b', w[p + k + '.bias'])
        for k, n in (('attn.qkv', 'qkv'), ('attn.proj', 'proj'), ('mlp.fc1', 'fc1'), ('mlp.fc2', 'fc2')):
            s.packed(f'vit.{layer}.{n}', w[p + k + '.weight'].T, w[p + k + '.bias'])
        s.vector(f'vit.{layer}.ls1', w[p + 'ls1.gamma'])
        s.vector(f'vit.{layer}.ls2', w[p + 'ls2.gamma'])
    s.vector('vit.norm.s', w[vit + 'norm.weight'])
    s.vector('vit.norm.b', w[vit + 'norm.bias'])

    D = DESCRIPTOR
    shift = 0
    for stride, joined in ((14, 0), (8, 512), (4, 256), (2, 128), (1, 64)):
        name = f'_descriptor.decoder.layers.{stride}.'
        stage(s, f'desc.{stride}', lambda k: read(name + k), 5, joined)
        weight, bias = w[name + 'out_conv.weight'], w[name + 'out_conv.bias']
        if stride > 2:
            s.dense(f'desc.{stride}.found', weight[:D], bias[:D])
        else:  # applied at the keypoints
            s.dense(f'desc.{stride}.found', weight[:D])
            shift = shift + bias[:D]
        if stride > 1:
            s.dense(f'desc.{stride}.context', weight[D:], bias[D:])
    s.vector('desc.shift', shift)


def matcher(w):
    g = Graph()
    kind = T.FLOAT16

    def stored(value):
        return g.const(half(value))

    def linear(x, weight, bias):
        return g.op('Add', g.op('MatMul', x, stored(weight.T)), stored(bias))

    def lin(x, name):
        return linear(x, w[name + '.weight'], w[name + '.bias'])

    def qkv_rows(t):  # the checkpoint interleaves q, k and v in the last axis of (heads, dim, 3)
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
        phase = g.op('MatMul', f'kpts{i}', g.const(np.ascontiguousarray(w['posenc.Wr.weight'].T)))
        flat = np.array([-1, DIM // 2], np.int64)
        rotary.append([f'position{i}'] + [g.cast(g.op('Reshape', g.op(f, phase), flat), kind) for f in ('Cos', 'Sin')])
        x.append(g.cast(f'desc{i}', kind))
    for layer in range(LAYERS):
        name = f'transformers.{layer}.self_attn.'
        for i in range(2):
            q, k, v = [linear(x[i], w[name + 'Wqkv.weight'][qkv_rows(t)], w[name + 'Wqkv.bias'][qkv_rows(t)]) for t in range(3)]
            out = attend(rope(q, *rotary[i]), rope(k, *rotary[i]), v)
            x[i] = ffn(x[i], lin(out, name + 'out_proj'), name)
        name = f'transformers.{layer}.cross_attn.'
        qk, v = [[lin(x[i], name + n) for i in range(2)] for n in ('to_qk', 'to_v')]
        messages = [lin(attend(qk[i], qk[1 - i], v[1 - i]), name + 'to_out') for i in range(2)]
        x = [ffn(x[i], messages[i], name) for i in range(2)]
    f = f'log_assignment.{LAYERS - 1}.final_proj'
    a, b = [g.cast(g.op('Mul', lin(x[i], f), stored(np.float32(0.25))), T.FLOAT) for i in range(2)]
    similarity = g.op('MatMul', a, g.op('Transpose', b, perm=[0, 2, 1]))
    p = g.op('Mul', g.op('Softmax', similarity, axis=2), g.op('Softmax', similarity, axis=1))
    g.cast(g.op('ReduceMax', p, np.array([2], np.int64), keepdims=0), T.FLOAT, out='score0')
    g.cast(g.op('ArgMax', p, axis=2, keepdims=0), T.INT32, out='best0')
    g.cast(g.op('ArgMax', p, axis=1, keepdims=0), T.INT32, out='best1')
    inputs = []
    for i in '01':
        inputs += [(f'kpts{i}', T.FLOAT, ['batch', f'n{i}', 2]), (f'desc{i}', T.FLOAT, ['batch', f'n{i}', DESCRIPTOR]),
                   (f'position{i}', T.INT64, ['batch', f'n{i}'])]
    return g.model('loma_matcher', inputs, [('score0', T.FLOAT, ['batch', 'n0']), ('best0', T.INT32, ['batch', 'n0']), ('best1', T.INT32, ['batch', 'n1'])])


def write(out, name, suffix, data):
    """A file named by its hash, and its entry in the manifest."""
    digest = hashlib.sha256(data).hexdigest()
    file = f'{name}.{digest[:12]}.{suffix}'
    (out / file).write_bytes(data)
    print(f'{file}: {len(data) / 1e6:.1f} MB', flush=True)
    return {'file': file, 'bytes': len(data), 'sha256': digest}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob('loma_*'):
        old.unlink()
    tensors = checkpoint(checked(a.models, 'commercial_loma_B.pt'))
    weights = Weights()
    detector(weights, onnx.load(checked(a.models, 'loma_detector.onnx')))
    descriptor(weights, tensors)
    manifest = {
        'network': {
            'grid': VIT_GRID,
            'parts': [write(a.out, 'loma_network', 'bin', part) for part in weights.parts],
            'index': weights.index,
        },
        'matcher': write(a.out, 'loma_matcher', 'onnx', matcher(tensors).SerializeToString(deterministic=True)),
    }
    (a.out / 'manifest.json').write_text(json.dumps(manifest) + '\n')


if __name__ == '__main__':
    main()
