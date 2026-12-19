# SPDX-License-Identifier: Apache-2.0
# Adapted from POMap (POMap/scripts/prepare_loma_coreml.py and build_loma_coreml_program.py).
"""Write the LoMa-B networks as ONNX graphs that onnxruntime-web runs well on WebGPU.

The weights are the ones their authors trained on commercially licensed data only. They publish
them as a PyTorch checkpoint, which is a ZIP file of plain arrays: numpy reads it, PyTorch is not
needed. The graphs are written here from the checkpoint; only the detector starts from its ONNX file.

* detector: the CNN up to its logit map. NMS, top-K and sub-pixel refinement run in TypeScript
  (packages/sdk/src/loma/keypoints.ts), as desktop POMap runs them in Rust. The input is the
  normalized image. The three bicubic upsamples become bilinear, as in the Core ML detector that
  desktop POMap ships (the bicubic FP16 shader of onnxruntime-web 1.31.1 does not compile).
* descriptor (DeDoDe-G): DINOv2 ViT-L/14 beside a VGG-19, and a decoder. Batch norms are folded
  into their convolutions. The linear layers of the ViT, 93% of all weights, are stored with 4 bits
  a weight (MatMulNBits: blocks of 32 weights with a scale and an offset each); everything else is
  FP16. The ViT sees the image at 616 x 616 instead of 784 x 784, which takes a third less time;
  its patches are then resized to the 56 x 56 the decoder wants. The original upsamples a
  256-channel map to 784 x 784, adds a 1x1 convolution and samples the sum at the keypoints. All of
  that is linear, so the graph gathers only the sampled cells (9 each of the maps at 1/4 and 1/2 of
  the size, 4 at full size); TypeScript computes the taps.
* matcher: fused MultiHeadAttention and RotaryEmbedding, q/k/v as separate blocks. It returns the
  two arg-max rows and the best score; the mutual check runs in TypeScript. The assignment head
  computes in FP32.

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

    class Weights:
        def __contains__(self, name):
            return name in tensors

        def __getitem__(self, name):
            return tensors[name]()

    return Weights()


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


FULL, HALF, QUARTER, PATCHES, DESCRIPTOR = 784, 392, 196, 56, 256
VIT_WIDTH, VIT_HEADS, VIT_LAYERS = 1024, 16, 24
VIT_GRID, VIT_BITS = 44, 4  # patches a side, of 14 pixels each; bits of a weight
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


def packed(weight, bits=VIT_BITS, block=32):
    """An (inputs, outputs) matrix as MatMulNBits wants it: blocks, scales and zero points."""
    inputs, outputs = weight.shape
    assert inputs % block == 0
    x = weight.T.reshape(outputs, inputs // block, block)
    low, high = np.minimum(x.min(axis=2), 0), np.maximum(x.max(axis=2), 0)
    top = 2 ** bits - 1
    scale = half((high - low) / top)
    safe = np.where(scale == 0, 1, scale).astype(np.float32)
    zero = np.clip(np.round(-low / safe), 0, top)
    q = np.clip(np.round(x / safe[:, :, None]) + zero[:, :, None], 0, top).astype(np.uint8)
    zero = zero.astype(np.uint8)
    q = q[:, :, 0::2] | q[:, :, 1::2] << 4  # two to a byte
    zero = zero[:, 0::2] | zero[:, 1::2] << 4
    return q, scale.reshape(-1), zero.reshape(-1)


def descriptor(w):
    g = Graph()

    def conv(x, name, weight=None, bias=None, **attrs):
        """A convolution with the batch norm that follows it, if there is one, folded in."""
        if weight is None:
            weight, bias = w[name + '.weight'], w[name + '.bias']
            stem, number = name.rsplit('.', 1)
            norm = f'{stem}.{int(number) + 1}' if number.isdigit() else ''
            if norm + '.running_var' in w:
                scale = w[norm + '.weight'] / np.sqrt(w[norm + '.running_var'] + np.float32(1e-5))
                weight = weight * scale.reshape(-1, 1, 1, 1)
                bias = (bias - w[norm + '.running_mean']) * scale + w[norm + '.bias']
        side = weight.shape[2]
        pad = attrs.pop('pad', side // 2)
        inputs = [half(weight)] + ([half(bias)] if bias is not None else [])
        return g.op('Conv', x, *inputs, kernel_shape=[side, side], pads=[pad] * 4, **attrs)

    def linear(x, weight, bias):
        """x @ weight + bias; weight is (inputs, outputs)."""
        q, scale, zero = packed(weight)
        y = g.op('MatMulNBits', x, q, half(scale), zero, domain='com.microsoft',
                 K=weight.shape[0], N=weight.shape[1], bits=VIT_BITS, block_size=32, accuracy_level=0)
        return g.op('Add', y, half(bias))

    def lin(x, name):
        return linear(x, w[name + '.weight'].T, w[name + '.bias'])

    def resized(x, channels, side):
        return g.op('Resize', x, '', '', np.array([1, channels, side, side], np.int64), mode='linear',
                    coordinate_transformation_mode='half_pixel', nearest_mode='floor')

    # VGG-19: the maps before each of its first four pools, at 1/1, 1/2, 1/4 and 1/8.
    vgg, x = [], 'image'
    for stage in ((0, 3), (7, 10), (14, 17, 20, 23), (27, 30, 33, 36)):
        if vgg:
            x = g.op('MaxPool', x, kernel_shape=[2, 2], strides=[2, 2])
        for k in stage:
            x = g.op('Relu', conv(x, f'_descriptor.encoder.vgg.layers.{k}'))
        vgg.append(x)

    # DINOv2: 56 x 56 patches and a class token.
    vit = '_descriptor.encoder.frozen_dinov2.dinov2_vitl14.'
    position = w[vit + 'pos_embed'][0]
    side = int(np.sqrt(len(position) - 1))
    # ONNX Runtime computes this once, when it loads the network: the original embedding is smaller.
    resize = cubic_matrix(side, VIT_GRID).astype(np.float32)
    grid = g.op('Reshape', g.cast(g.const(half(position[1:])), T.FLOAT), np.array([side, -1], np.int64))
    grid = g.op('Reshape', g.op('MatMul', resize, grid), np.array([VIT_GRID, side, VIT_WIDTH], np.int64))
    grid = g.op('Reshape', g.op('MatMul', resize, grid), np.array([1, -1, VIT_WIDTH], np.int64))
    start = half((w[vit + 'cls_token'][0] + position[:1])[None].astype(np.float32))
    x = resized('image', 3, 14 * VIT_GRID)
    x = conv(x, '', w[vit + 'patch_embed.proj.weight'], w[vit + 'patch_embed.proj.bias'], strides=[14, 14], pad=0)
    x = g.op('Transpose', g.op('Reshape', x, np.array([1, VIT_WIDTH, -1], np.int64)), perm=[0, 2, 1])
    x = g.op('Add', x, g.cast(grid, T.FLOAT16))
    x = g.op('Concat', start, x, axis=1)

    def norm(x, name):
        return g.op('LayerNormalization', x, half(w[name + '.weight']), half(w[name + '.bias']), axis=-1, epsilon=1e-6)

    for layer in range(VIT_LAYERS):
        name = f'{vit}blocks.{layer}.'
        h = norm(x, name + 'norm1')
        qkv, shift = w[name + 'attn.qkv.weight'].T, w[name + 'attn.qkv.bias']
        q, k, v = [linear(h, qkv[:, s], shift[s]) for s in (slice(i * VIT_WIDTH, (i + 1) * VIT_WIDTH) for i in range(3))]
        h = g.op('MultiHeadAttention', q, k, v, domain='com.microsoft', num_heads=VIT_HEADS)
        # The layer scales stay apart: multiplied into the weights they leave the range of FP16.
        h = g.op('Mul', lin(h, name + 'attn.proj'), half(w[name + 'ls1.gamma']))
        x = g.op('Add', x, h)
        h = g.op('Gelu', lin(norm(x, name + 'norm2'), name + 'mlp.fc1'), domain='com.microsoft')
        x = g.op('Add', x, g.op('Mul', lin(h, name + 'mlp.fc2'), half(w[name + 'ls2.gamma'])))
    x = g.op('Slice', norm(x, vit + 'norm'), np.array([1], np.int64), np.array([1 + VIT_GRID ** 2], np.int64), np.array([1], np.int64))
    x = g.op('Reshape', g.op('Transpose', x, perm=[0, 2, 1]), np.array([1, VIT_WIDTH, VIT_GRID, VIT_GRID], np.int64))
    x = resized(x, VIT_WIDTH, PATCHES)

    # The decoder goes from coarse to fine: each stage adds to the descriptors and passes on context.
    def part(x, first, last):
        return g.op('Slice', x, *[np.array([v], np.int64) for v in (first, last, 1)])

    total = None
    for stride, below in ((14, None), (8, vgg[3]), (4, vgg[2]), (2, vgg[1]), (1, vgg[0])):
        name = f'_descriptor.decoder.layers.{stride}.'
        if below is None:
            y = conv(x, name + 'block1.0')
        else:  # conv1x1(concat(a, b)) = conv(a) + conv(b): the concat would be the largest tensor
            first = w[name + 'block1.0.weight'].shape[1] - context
            scale = w[name + 'block1.1.weight'] / np.sqrt(w[name + 'block1.1.running_var'] + np.float32(1e-5))
            weight = w[name + 'block1.0.weight'] * scale.reshape(-1, 1, 1, 1)
            bias = (w[name + 'block1.0.bias'] - w[name + 'block1.1.running_mean']) * scale + w[name + 'block1.1.bias']
            y = g.op('Add', conv(below, '', weight[:, :first]), conv(x, '', weight[:, first:], bias))
        y = first_map = conv(g.op('Relu', y), name + 'block1.3')
        for block in range(5):
            y = conv(y, f'{name}hidden_blocks.{block}.0', group=w[name + 'block1.3.bias'].size)
            y = conv(g.op('Relu', y), f'{name}hidden_blocks.{block}.3')
        y = g.op('Div', g.op('Add', y, first_map), np.array(1.4, np.float16))
        if stride == 1:
            break
        context = w[name + 'out_conv.bias'].size - DESCRIPTOR
        if stride == 2:  # only its context: its descriptors are computed at the keypoints
            middle = y
            weight, bias = (w[f'{name}out_conv.{k}'][DESCRIPTOR:] for k in ('weight', 'bias'))
            x = resized(conv(y, '', weight, bias), context, FULL)
            continue
        y = conv(y, name + 'out_conv')
        found = part(y, 0, DESCRIPTOR)
        total = found if total is None else g.op('Add', total, found)
        x = part(y, DESCRIPTOR, DESCRIPTOR + context)
        below_side = {14: 98, 8: QUARTER, 4: HALF}[stride]
        if stride > 4:
            total = resized(total, DESCRIPTOR, below_side)
        x = resized(x, context, below_side)

    def sample(x, channels, cells, name, taps):  # sum of `taps` weighted cells per keypoint -> (channels, K)
        flat = g.op('Reshape', x, np.array([channels, cells], np.int64))
        got = g.op('Gather', flat, f'{name}_index', axis=1)
        got = g.op('Mul', got, g.cast(f'{name}_weight', T.FLOAT16))
        return g.op('ReduceSum', g.op('Reshape', got, np.array([channels, -1, taps], np.int64)), np.array([2], np.int64), keepdims=0)

    coarse = sample(total, DESCRIPTOR, QUARTER * QUARTER, 'coarse', 9)
    shift, dense = 0, coarse
    for stride, cells in ((2, sample(middle, 64, HALF * HALF, 'middle', 9)), (1, sample(y, 32, FULL * FULL, 'fine', 4))):
        weight, bias = (w[f'_descriptor.decoder.layers.{stride}.out_conv.{k}'][:DESCRIPTOR] for k in ('weight', 'bias'))
        dense = g.op('Add', dense, g.op('MatMul', half(weight[:, :, 0, 0]), cells))
        shift = shift + bias
    # The biases are sampled too: they fade where a keypoint's taps leave the image.
    dense = g.op('Add', dense, g.op('Mul', half(shift.reshape(DESCRIPTOR, 1)), g.cast('inside', T.FLOAT16)))
    out = g.op('Transpose', dense, perm=[1, 0])
    g.cast(out, T.FLOAT, out='descriptors')
    return g.model('loma_descriptor', [
        ('image', T.FLOAT16, [1, 3, FULL, FULL]),
        ('fine_index', T.INT32, ['fine_taps']), ('fine_weight', T.FLOAT, ['fine_taps']),
        ('middle_index', T.INT32, ['middle_taps']), ('middle_weight', T.FLOAT, ['middle_taps']),
        ('coarse_index', T.INT32, ['coarse_taps']), ('coarse_weight', T.FLOAT, ['coarse_taps']),
        ('inside', T.FLOAT, [1, 'count']),
    ], [('descriptors', T.FLOAT, ['count', DESCRIPTOR])])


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


def write(out, name, model):
    """The network's files, named by their hash, and their entry in the manifest.

    A network larger than PART_SIZE keeps its large weights in files of their own (ONNX external
    data), because GitHub takes no file over 100 MB. ONNX Runtime also loads those with less memory.
    """
    def save(data, suffix):
        digest = hashlib.sha256(data).hexdigest()
        file = f'loma_{name}.{digest[:12]}.{suffix}'
        (out / file).write_bytes(data)
        return {'file': file, 'bytes': len(data), 'sha256': digest}

    for old in out.glob(f'loma_{name}.*'):
        old.unlink()
    weights = []
    if model.ByteSize() > PART_SIZE:
        large = [i for i in model.graph.initializer if len(i.raw_data) >= 1 << 16]
        while large:
            data, held = bytearray(), []
            while large and len(data) + len(large[0].raw_data) <= PART_SIZE:
                tensor = large.pop(0)
                held.append((tensor, len(data), len(tensor.raw_data)))
                data += tensor.raw_data + bytes(-len(tensor.raw_data) % 16)
            entry = save(data, 'bin')
            for tensor, offset, length in held:
                tensor.ClearField('raw_data')
                tensor.data_location = T.EXTERNAL
                for key, value in (('location', entry['file']), ('offset', offset), ('length', length)):
                    tensor.external_data.add(key=key, value=str(value))
            weights.append(entry)
    entry = save(model.SerializeToString(deterministic=True), 'onnx')
    return {**entry, 'weights': weights} if weights else entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    weights = checkpoint(checked(a.models, 'commercial_loma_B.pt'))
    built = {
        'detector': lambda: detector(onnx.load(checked(a.models, 'loma_detector.onnx'))),
        'descriptor': lambda: descriptor(weights),
        'matcher': lambda: matcher(weights),
    }
    manifest = {}
    for name, build in built.items():
        model = build()
        manifest[name] = write(a.out, name, model)
        files = [manifest[name], *manifest[name].get('weights', [])]
        print(f'{name}: {sum(f["bytes"] for f in files) / 1e6:.1f} MB in {len(files)} file(s), {len(model.graph.node)} nodes', flush=True)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
