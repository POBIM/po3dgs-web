# SPDX-License-Identifier: Apache-2.0
"""How close FP16 matchers come to the original FP32 network (ONNX Runtime on the CPU).

Matches desktop's own features with the upstream loma_matcher_B128.onnx, then compares desktop's
matches and those of browser runs (folders written by `run.mjs --save`) with the result.

usage: fp32_matches.py MODELS_DIR JOB_DIR SAVED_DIR [SAVED_DIR ...]    (needs numpy, onnxruntime)
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

FEATURE = np.dtype([('sensor', '<u4'), ('id', '<u4'), ('uv', '<f8', 2), ('scale', '<f4', 3), ('rgb', 'u1', 4), ('descriptor', '<f2', 128)])
MATCH = np.dtype([('a', '<u4', 2), ('b', '<u4', 2), ('distance', '<f4'), ('inlier', 'u1', 4)])


def main():
    models, job, saved = Path(sys.argv[1]), Path(sys.argv[2]) / 'pomap/coarse', [Path(p) for p in sys.argv[3:]]
    pairs = sorted(tuple(map(int, f.stem.split('-')[1:])) for f in saved[0].glob('own-*.matches'))
    session = ort.InferenceSession(str(models / 'loma_matcher_B128.onnx'), providers=['CPUExecutionProvider'])
    sizes = {f['body']: (f['width'], f['height']) for f in json.loads((job.parent / 'config.resolved.json').read_text())['input']['files']}

    def inputs(body):
        f = np.fromfile(job / f'features/body-{body}.bin', FEATURE, offset=64)
        size = np.array(sizes[body], np.float32)
        return (2 * f['uv'].astype(np.float32) / size - 1)[None], f['descriptor'].astype(np.float32)[None]

    sets = {'desktop': [], **{d.name: [] for d in saved}}
    truth = []
    for a, b in pairs:
        (k0, d0), (k1, d1) = inputs(a), inputs(b)
        m0, _, s0, _ = session.run(None, {'kpts0': k0, 'kpts1': k1, 'desc0': d0, 'desc1': d1})
        truth.append({(i, int(j)) for i, (j, s) in enumerate(zip(m0[0], s0[0])) if j >= 0 and s >= np.float32(0.2)})
        m = np.fromfile(job / f'matches/pair-{a}-{b}.bin', MATCH, offset=64)
        sets['desktop'].append(set(zip(m['a'][:, 1].tolist(), m['b'][:, 1].tolist())))
        for d in saved:
            found = np.fromfile(d / f'own-{a}-{b}.matches', '<u4').reshape(-1, 2)
            sets[d.name].append(set(map(tuple, found.tolist())))
    print(f'{len(pairs)} pairs, {sum(map(len, truth))} FP32 matches')
    for name, found in sets.items():
        shared = sum(len(t & f) for t, f in zip(truth, found))
        print(f'{name:>12}: finds {100 * shared / sum(map(len, truth)):.2f}% of the FP32 matches; {100 * shared / sum(map(len, found)):.2f}% of its {sum(map(len, found))} are FP32 matches')


if __name__ == '__main__':
    main()
