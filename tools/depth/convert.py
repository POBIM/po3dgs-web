# SPDX-License-Identifier: Apache-2.0
"""Write the weights of Depth Anything 3 (Base) for our own WebGPU shaders (packages/sdk/src/depth/net.ts).

The authors publish them as a safetensors file, which is a list of names and plain arrays: numpy reads
it, PyTorch is not needed. Only what gives the depth of the photos is taken: the camera encoder and
decoder and the rays are left out, because the app knows its cameras better.

The linear layers of the vision transformer, nine tenths of all weights, are stored with 4 bits a weight
(blocks of 32 weights with a scale and an offset each); everything else is FP16. The colours go in as
0 to 1: the mean and the spread that the network was trained with are part of its first layer here.

usage: convert.py MODELS_DIR OUT_DIR    (needs numpy; 1 GB of memory, no GPU)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import Weights, checked, half, write  # noqa: E402

SOURCES = {  # huggingface.co/depth-anything/DA3-BASE
    'model.safetensors': 'e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5',
}
LAYERS = 12
ALTERNATE = 4  # from this layer on every second one looks at all photos, and all have rotary positions
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


def safetensors(path):
    """The tensors of the file as FP32 arrays, each read when it is asked for."""
    data = np.memmap(path, np.uint8, 'r')
    size = int(np.frombuffer(data[:8], '<u8')[0])
    entries = json.loads(bytes(data[8:8 + size]))

    def read(name):
        entry = entries[name]
        assert entry['dtype'] == 'F32', f"{name} is {entry['dtype']}"
        begin, end = entry['data_offsets']
        return np.array(np.frombuffer(data[8 + size + begin:8 + size + end], '<f4')).reshape(entry['shape'])

    return read


def transformer(s, read):
    vit = 'model.backbone.pretrained.'
    weight, bias = read(vit + 'patch_embed.proj.weight'), read(vit + 'patch_embed.proj.bias')
    weight = weight / STD[:, None, None]
    bias = bias - np.einsum('ocyx,c->o', weight, MEAN)
    s.dense('vit.patch', weight.reshape(len(weight), -1), bias)  # channel, row, column
    position = read(vit + 'pos_embed')[0]
    s.add('vit.position', half(position[1:]))
    s.vector('vit.class', read(vit + 'cls_token')[0, 0] + position[0])
    # What takes the place of the class token once the photos look at each other.
    first, other = read(vit + 'camera_token')[0]
    s.vector('vit.first', first)
    s.vector('vit.other', other)
    for layer in range(LAYERS):
        p, to = f'{vit}blocks.{layer}.', f'vit.{layer}.'
        for k in ('norm1', 'norm2'):
            s.vector(f'{to}{k}.s', read(f'{p}{k}.weight'))
            s.vector(f'{to}{k}.b', read(f'{p}{k}.bias'))
        for k, n in (('attn.qkv', 'qkv'), ('attn.proj', 'proj'), ('mlp.fc1', 'fc1'), ('mlp.fc2', 'fc2')):
            s.packed(to + n, read(f'{p}{k}.weight').T, read(f'{p}{k}.bias'))
        if layer >= ALTERNATE:
            s.vector(to + 'heads', np.concatenate([read(f'{p}attn.{n}_norm.{k}') for n in 'qk' for k in ('weight', 'bias')]))
        s.vector(to + 'ls1', read(p + 'ls1.gamma'))
        s.vector(to + 'ls2', read(p + 'ls2.gamma'))
    norms = [f'{norm}.{k}' for norm in (vit + 'norm', 'model.head.norm') for k in ('weight', 'bias')]
    s.vector('depth.norms', np.concatenate([read(name) for name in norms]))


def head(s, read):
    def conv(name, source, bias=True):
        weight = read(f'model.head.{source}.weight')
        s.dense(f'depth.{name}', weight, read(f'model.head.{source}.bias') if bias else np.zeros(len(weight), np.float32))

    for k in range(4):
        conv(f'project{k}', f'projects.{k}')
    for k, side in ((0, 4), (1, 2)):  # every patch becomes side x side pixels: (row, column, channel) from the inputs
        weight, bias = read(f'model.head.resize_layers.{k}.weight'), read(f'model.head.resize_layers.{k}.bias')
        inputs, outputs = weight.shape[:2]
        s.dense(f'depth.enlarge{k}', weight.transpose(2, 3, 1, 0).reshape(side * side * outputs, inputs), np.tile(bias, side * side))
    weight = read('model.head.resize_layers.3.weight')  # a stride of two: the nine pixels lie side by side
    s.dense('depth.reduce', weight.transpose(0, 2, 3, 1).reshape(len(weight), -1), read('model.head.resize_layers.3.bias'))
    for k in range(4):
        conv(f'level{k}', f'scratch.layer{k + 1}_rn', bias=False)
        for unit in (1, 2):
            if k == 3 and unit == 1:
                continue  # the last level has nothing to be added to
            for n in (1, 2):
                conv(f'fuse{k}.{unit}.{n}', f'scratch.refinenet{k + 1}.resConfUnit{unit}.conv{n}')
        conv(f'fuse{k}.out', f'scratch.refinenet{k + 1}.out_conv')
    conv('narrow', 'scratch.output_conv1')
    conv('last', 'scratch.output_conv2.0')
    conv('values', 'scratch.output_conv2.2')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob('da3_*'):
        old.unlink()
    read = safetensors(checked(a.models, SOURCES, 'model.safetensors'))
    weights = Weights()
    transformer(weights, read)
    head(weights, read)
    manifest = {'network': {'index': weights.index, 'parts': [write(a.out, 'da3_base', part) for part in weights.parts]}}
    (a.out / 'manifest.json').write_text(json.dumps(manifest) + '\n')


if __name__ == '__main__':
    main()
