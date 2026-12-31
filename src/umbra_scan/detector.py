"""Phase 5 stage A: source detection for points and short trails.

This module must never import the shadow geometry or read plate times.
Positions are 0-based pixels; larger scan values are denser emulsion.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sf
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

BLOCK, PAD = 512, 32
SIGMA_PX, BROAD_PX = 1.2, 6.0
TRAILS = {7: 8, 14: 12, 25: 20}           # length in pixels: number of angles
SIZE = BLOCK + 2 * PAD


def _kernels():
    n = sf.next_fast_len(SIZE, real=True)
    v, u = np.mgrid[-PAD:PAD + 1, -PAD:PAD + 1].astype(float)
    ks, info = [], []

    def add(line, length, angle):
        a = gaussian_filter(line, SIGMA_PX)
        b = gaussian_filter(line, BROAD_PX)
        k = a / a.sum() - b / b.sum()
        ks.append(k / np.sqrt((k * k).sum()))
        info.append((length, angle))
    p = np.zeros_like(u)
    p[PAD, PAD] = 1
    add(p, 0, 0.0)
    for length, m in TRAILS.items():
        for t in np.arange(m) * 180 / m:
            c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
            along, across = u * c + v * s, -u * s + v * c
            add(np.clip(length / 2 + .5 - abs(along), 0, 1) * np.clip(1 - abs(across), 0, 1), length, t)
    K = np.zeros((len(ks), n, n), np.float32)
    for i, k in enumerate(ks):
        K[i, :2 * PAD + 1, :2 * PAD + 1] = k[::-1, ::-1]
        K[i] = np.roll(K[i], (-PAD, -PAD), (0, 1))
    return n, sf.rfft2(K), info


_K = None


def detect_block(b, threshold=6.0):
    """Detections in one padded block: y, x, snr, length, angle, point snr, peak, noise."""
    global _K
    if _K is None:
        _K = _kernels()
    n, KF, info = _K
    bg = np.median(b)
    d = b - bg
    s = 1.4826 * np.median(np.abs(d))
    if s <= 0:
        return np.empty((0, 8))
    # limit bright stars so that their wings do not dominate the trail filters
    c = np.minimum(d, 60 * s)
    B = sf.rfft2(c.astype(np.float32), (n, n))
    best = np.full(b.shape, -np.inf, np.float32)
    which = np.zeros(b.shape, np.int16)
    for i in range(len(info)):
        m = sf.irfft2(B * KF[i], (n, n))[:b.shape[0], :b.shape[1]]
        q = m[::7, ::7]
        md = np.median(q)
        m = (m - md) / (1.4826 * np.median(np.abs(q - md)))
        if i == 0:
            point = m
            continue
        k = m > best
        best[k], which[k] = m[k], i
    inf = np.array(info)
    # points and trails are searched separately, so neither hides the other
    y, x = np.nonzero((point == maximum_filter(point, 5)) & (point > threshold))
    pts = np.c_[y, x, point[y, x], np.zeros((len(y), 2)), point[y, x], d[y, x], np.full(len(y), s)]
    y, x = np.nonzero((best == maximum_filter(best, 7)) & (best > threshold))
    w = which[y, x]
    L, t = inf[w, 0], np.radians(inf[w, 1])
    # a real trail is evenly bright: sample the point map along it
    f = np.linspace(-.42, .42, 7)[:, None] * L
    v = map_coordinates(point, [y + f * np.sin(t), x + f * np.cos(t)], order=1, mode="nearest")
    med = np.median(v, 0)
    ok = (v.min(0) > .35 * med) & (v.max(0) < 2.2 * med) & (best[y, x] > 1.1 * point[y, x]) & (med > 1.5)
    trails = np.c_[y, x, best[y, x], L, inf[w, 1], point[y, x], d[y, x], np.full(len(y), s)][ok]
    return np.vstack([pts, trails])


def detect(read, shape, threshold=6.0, y_range=None):
    """Run over an image given ``read(y0, y1, x0, x1)``; returns full-image coordinates."""
    out = []
    ys = range(0, shape[0], BLOCK) if y_range is None else y_range
    for y0 in ys:
        for x0 in range(0, shape[1], BLOCK):
            ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
            r = detect_block(read(ya, min(y0 + BLOCK + PAD, shape[0]), xa, min(x0 + BLOCK + PAD, shape[1])), threshold)
            r[:, 0] += ya
            r[:, 1] += xa
            out.append(r[(r[:, 0] >= y0) & (r[:, 0] < y0 + BLOCK) & (r[:, 1] >= x0) & (r[:, 1] < x0 + BLOCK)])
    return np.vstack(out)
