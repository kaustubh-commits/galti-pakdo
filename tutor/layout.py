"""Put each line's box where the ink actually is.

The vision model is good at *which* line a piece of working is, but its bounding boxes can
drift (on one notebook photo every box sat half a line too high, so the red box would have
pointed at the wrong line). So: the LLM decides WHICH line, the pixels decide WHERE.

1. Ink mask: dark pixels, minus red pixels (margin line), minus long straight runs
   (ruled notebook lines, the vertical margin line, page edges / binder shadows).
2. Row profile -> horizontal ink bands; tiny gaps are merged so superscripts (x², 20th)
   stay with their line.
3. Bands are matched to lines IN ORDER, bottom-up. The top band is the question and is
   dropped, so it can never be given to a working line.
4. Safety: if the band count doesn't match, or the model's boxes don't agree with the bands
   (inconsistent or too-large shift), we keep the model's own boxes instead of guessing.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _run_mask(dark: np.ndarray, length: int, axis: int, density: float = 0.85) -> np.ndarray:
    """Pixels sitting inside a straight run of ink at least `length` long along `axis`."""
    d = dark if axis == 1 else dark.T
    n = d.shape[1]
    length = max(3, min(int(length), n))
    # ink count in every window [i, i+length): via a prefix sum, O(pixels)
    cs = np.pad(np.cumsum(d, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    full = (cs[:, length:] - cs[:, :-length]) >= density * length   # window i is a straight line
    # pixel x is "on a line" if any full window i in [x-length+1, x] covers it
    fc = np.pad(np.cumsum(full, axis=1, dtype=np.int32), ((0, 0), (1, 0)))   # fc[:, j] = full[:, :j].sum()
    x = np.arange(n)
    hi = np.minimum(x, full.shape[1] - 1) + 1
    lo = np.maximum(x - length + 1, 0)
    covered = (fc[:, hi] - fc[:, lo]) > 0
    out = covered & d
    return out if axis == 1 else out.T


def _thicken(mask: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Spread the mask by r pixels across `axis`, so a slightly slanted line stays one run."""
    out = mask.copy()
    for k in range(1, r + 1):
        out |= np.roll(mask, k, axis=axis) | np.roll(mask, -k, axis=axis)
    return out


def _masks(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """(ink, rules): handwriting pixels, and the ruled-line pixels that were removed."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    gray = a.mean(axis=2)
    red = (a[..., 0] - np.maximum(a[..., 1], a[..., 2])) > 40       # red margin / teacher pen
    thresh = min(120.0, float(np.median(gray)) * 0.6)                # adapts to dim photos
    dark = (gray < thresh) & ~red
    h, w = dark.shape
    edge = max(2, int(0.015 * w))                                    # binder holes, page edge
    dark[:, :edge] = False
    dark[:, w - edge:] = False
    # phone photos are never square-on: rules slant a few px across the page, so look for
    # long runs on a vertically thickened copy, then erase the matching thin band of ink
    rules = _thicken(_run_mask(_thicken(dark, 2, 0), w / 6, axis=1, density=0.9), 1, 0)
    verticals = _thicken(_run_mask(_thicken(dark, 2, 1), h / 4, axis=0, density=0.9), 1, 1)
    return dark & ~rules & ~verticals, rules


def ink_mask(img: Image.Image) -> np.ndarray:
    return _masks(img)[0]


def _rule_pitch(rules: np.ndarray) -> float | None:
    """Spacing between ruled lines, in px (None for plain paper)."""
    h, w = rules.shape
    on = rules.sum(axis=1) > 0.25 * w
    centers, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            centers.append((start + y) / 2)
            start = None
    gaps = np.diff(centers)
    gaps = gaps[gaps > 0.03 * h]
    return float(np.median(gaps)) if len(gaps) >= 2 else None


def _runs(on: np.ndarray) -> list[list[int]]:
    out, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            out.append([start, y])
            start = None
    return out


def ink_bands(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Text bands as (y0, y1, x0, x1) pixel boxes, top to bottom."""
    ink, rules = _masks(img)
    h, w = ink.shape
    rows = ink.sum(axis=1).astype(float)
    # a text row has far more ink than leftover specks of ruled lines
    bands = _runs(rows > max(3.0, 0.12 * float(np.percentile(rows, 95))))
    if not bands:
        return []
    pitch = _rule_pitch(rules) or 1.3 * float(np.median([b[1] - b[0] for b in bands]))

    # merge across small gaps (superscripts, the dot of an i, the two bars of '=')
    merged = [bands[0]]
    for b in bands[1:]:
        if b[0] - merged[-1][1] < 0.2 * pitch:
            merged[-1][1] = b[1]
        else:
            merged.append(b)

    # split bands that are clearly two or more lines touching, at the emptiest rows
    smooth = np.convolve(rows, np.ones(5) / 5, mode="same")
    split = []
    for y0, y1 in merged:
        k = int(round((y1 - y0) / pitch))
        if (y1 - y0) < 1.5 * pitch or k < 2:
            split.append([y0, y1])
            continue
        cuts, prev = [], y0
        for j in range(1, k):
            guess = y0 + j * (y1 - y0) / k
            lo, hi = int(max(prev + 0.4 * pitch, guess - 0.35 * pitch)), int(min(y1 - 0.4 * pitch, guess + 0.35 * pitch))
            if hi <= lo:
                continue
            cut = lo + int(np.argmin(smooth[lo:hi]))
            cuts.append(cut)
            prev = cut
        edges = [y0, *cuts, y1]
        split += [[a, b] for a, b in zip(edges, edges[1:])]

    # drop specks: a real line has some height and some ink compared with the others
    inks = [ink[a:b].sum() for a, b in split]
    med_ink = float(np.median(inks))
    keep = [b for b, s in zip(split, inks) if (b[1] - b[0]) >= 0.25 * pitch and s >= 0.15 * med_ink]
    out = []
    for y0, y1 in keep:
        x0, x1 = _main_span(ink[y0:y1].sum(axis=0), gap=2 * pitch)
        rows_on = np.where(ink[y0:y1, x0:x1].sum(axis=1) > 0)[0]
        out.append((y0 + int(rows_on.min()), y0 + int(rows_on.max()) + 1, x0, x1))
    return out


def _main_span(col_ink: np.ndarray, gap: float) -> tuple[int, int]:
    """Horizontal extent of a line's writing, ignoring stray bits (leftover rule dashes, a
    descender from the line above) that sit far away from it: split at gaps wider than
    `gap`, keep the cluster with the most ink."""
    cols = np.where(col_ink >= 3)[0]          # leftover rule dashes are only 1-2 px tall
    if len(cols) == 0:
        cols = np.where(col_ink > 0)[0]
    breaks = np.where(np.diff(cols) > gap)[0]
    groups = np.split(cols, breaks + 1)
    best = max(groups, key=lambda g: col_ink[g].sum())
    return int(best.min()), int(best.max()) + 1


def snap_boxes(img: Image.Image, lines: list[dict], has_question: bool) -> tuple[list[dict], str]:
    """Replace each line's box_2d with the matching ink band. Returns (lines, note).

    Falls back to the model's boxes (note says why) whenever the match looks unreliable.
    """
    w, h = img.size
    bands = ink_bands(img)
    need = len(lines) + (1 if has_question else 0)
    if not lines:
        return lines, "no lines"
    if len(bands) != need:
        return lines, f"kept model boxes: found {len(bands)} ink bands, expected {need}"
    work = bands[1:] if has_question else bands                    # top band = the question
    model = [ln.get("box_2d") for ln in lines]
    if any(not b or len(b) != 4 for b in model):
        return lines, "kept model boxes: model gave no box for some line"

    # does the model agree with the bands, up to one consistent shift?
    centers = [(b[0] + b[1]) / 2 for b in work]
    pitch = float(np.median(np.diff(centers))) if len(work) > 1 else float(work[0][1] - work[0][0])
    shifts = [c - (m[0] + m[2]) / 2 / 1000 * h for c, m in zip(centers, model)]
    spread = max(shifts) - min(shifts)
    # the model may be offset (it was ~half a line high on one photo); that's fine as long as
    # the offset is roughly the same for every line and never a whole line or more
    if spread > 0.75 * pitch:
        return lines, f"kept model boxes: shifts inconsistent ({spread:.0f}px vs line pitch {pitch:.0f}px)"
    if max(abs(x) for x in shifts) >= 1.0 * pitch:
        return lines, f"kept model boxes: a model box is a whole line away ({max(shifts, key=abs):.0f}px)"

    out = []
    for ln, (y0, y1, x0, x1) in zip(lines, work):
        ln = dict(ln)
        ln["box_model"] = ln.get("box_2d")
        ln["box_2d"] = [round(y0 / h * 1000), round(x0 / w * 1000), round(y1 / h * 1000), round(x1 / w * 1000)]
        out.append(ln)
    return out, f"snapped to ink (model shift {np.mean(shifts):+.0f}px, pitch {pitch:.0f}px)"
