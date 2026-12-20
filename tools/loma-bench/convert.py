# SPDX-License-Identifier: Apache-2.0
# Adapted from POMap (POMap/scripts/prepare_loma_coreml.py and build_loma_coreml_program.py).
"""Write the weights of the LoMa-B networks for our own WebGPU shaders.

The weights are the ones their authors trained on commercially licensed data only. They publish
them as a PyTorch checkpoint, which is a ZIP file of plain arrays: numpy reads it, PyTorch is not
needed. The detector's weights come from its ONNX file.

Every weight goes into the order in which the shaders read it: 4x4 blocks for most layers.

* detector (DaD) and descriptor (DeDoDe-G: DINOv2 ViT-L/14 beside a VGG-19, and a decoder), for
  packages/sdk/src/loma/net.ts. Batch norms are folded into their convolutions. The linear layers
  of the ViT, 93% of all weights, are stored with 4 bits a weight (blocks of 32 weights with a
  scale and an offset each); everything else is FP16. The ViT sees the image at 448 x 448 instead
  of 784 x 784, so its position embedding is resized here.
* matcher, for packages/sdk/src/loma/matcher.ts: FP16, with q/k/v as separate blocks.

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
from onnx import numpy_helper as N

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


def matcher(s, w):
    def rows(t):  # the checkpoint interleaves q, k and v in the last axis of (heads, dim, 3)
        order = PERM if t < 2 else np.arange(DIM)
        return np.array([h * DIM * 3 + d * 3 + t for h in range(HEADS) for d in order])

    # In FP32: the rotary phases reach tens of radians.
    s.add('frequencies', np.ascontiguousarray(w['posenc.Wr.weight'].T, np.float32))
    for layer in range(LAYERS):
        for kind in ('self', 'cross'):
            name, to = f'transformers.{layer}.{kind}_attn.', f'{layer}.{kind}.'
            if kind == 'self':
                order = np.concatenate([rows(t) for t in range(3)])
                s.dense(to + 'heads', w[name + 'Wqkv.weight'][order], w[name + 'Wqkv.bias'][order])
            else:  # queries and keys are the same
                s.dense(to + 'heads', *[np.concatenate([w[f'{name}{n}.{k}'] for n in ('to_qk', 'to_v')]) for k in ('weight', 'bias')])
            # The output layer of the attention is folded into the next one, which takes the token as well.
            out = name + ('out_proj' if kind == 'self' else 'to_out')
            weight, bias = w[name + 'ffn.0.weight'], w[name + 'ffn.0.bias']
            message = weight[:, WIDTH:]
            s.dense(to + 'in0', weight[:, :WIDTH])
            s.dense(to + 'in1', message @ w[out + '.weight'], message @ w[out + '.bias'] + bias)
            s.vector(to + 'norm.s', w[name + 'ffn.1.weight'])
            s.vector(to + 'norm.b', w[name + 'ffn.1.bias'])
            s.dense(to + 'out', w[name + 'ffn.3.weight'], w[name + 'ffn.3.bias'])
    final = f'log_assignment.{LAYERS - 1}.final_proj.'
    s.dense('final', w[final + 'weight'], w[final + 'bias'])


def write(out, name, data):
    """A file named by its hash, and its entry in the manifest."""
    digest = hashlib.sha256(data).hexdigest()
    file = f'{name}.{digest[:12]}.bin'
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
    extractor, pairs = Weights(), Weights()
    detector(extractor, onnx.load(checked(a.models, 'loma_detector.onnx')))
    descriptor(extractor, tensors)
    matcher(pairs, tensors)
    stored = lambda name, weights: {'index': weights.index, 'parts': [write(a.out, name, part) for part in weights.parts]}
    manifest = {'network': {'grid': VIT_GRID, **stored('loma_network', extractor)}, 'matcher': stored('loma_matcher', pairs)}
    (a.out / 'manifest.json').write_text(json.dumps(manifest) + '\n')


if __name__ == '__main__':
    main()
