# SPDX-License-Identifier: Apache-2.0
# Adapted from POMap (POMap/scripts/prepare_loma_coreml.py and build_loma_coreml_program.py).
"""What the converters of the networks share: weights in the order in which our WebGPU shaders read them."""
import hashlib

import numpy as np

BLOCK = 32  # weights that share a scale and an offset
PART_SIZE = 80_000_000  # bytes of a file at most: GitHub takes none over 100 MB


def checked(models, sources, name):
    """The path of a downloaded file, which has to be the one we know."""
    digest = hashlib.sha256()
    with open(models / name, 'rb') as f:
        while block := f.read(1 << 24):
            digest.update(block)
    assert digest.hexdigest() == sources[name], f'unexpected {name}'
    return models / name


def half(value):
    out = value.astype(np.float16)
    assert np.isfinite(out).all()
    return out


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


def write(out, name, data):
    """A file named by its hash, and its entry in the manifest."""
    digest = hashlib.sha256(data).hexdigest()
    file = f'{name}.{digest[:12]}.bin'
    (out / file).write_bytes(data)
    print(f'{file}: {len(data) / 1e6:.1f} MB', flush=True)
    return {'file': file, 'bytes': len(data), 'sha256': digest}
