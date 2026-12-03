"""Snap each transcribed line's box onto the ink it belongs to.

The vision model knows *which* line is which, but its boxes drift (16-49 px on the Riya
sample, about a whole line). So the model decides which line, and the pixels decide where:
find the handwriting bands, drop the top one (the question), match the rest to the lines
in order, and keep the model's boxes whenever the match looks unreliable.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# ink detection
RED_MARGIN = 40            # R minus max(G, B) above this is red ink (margin, teacher's pen), not writing
DARK_MAX = 120.0           # darkest threshold for ink...
DARK_OF_MEDIAN = 0.6       # ...or this fraction of the page's median grey, for dim photos
EDGE_FRAC = 0.015          # ignore this much of each side: binder holes, page edge
RULE_LEN_FRAC = 1 / 6      # a horizontal run this long (fraction of width) is a ruled line
VERTICAL_LEN_FRAC = 1 / 4  # a vertical run this long (fraction of height) is the margin or an edge
RUN_DENSITY = 0.9          # share of a window that must be ink to count as a straight run
SLANT_PX = 2               # rules slant a few px across a phone photo: thicken before finding runs

# bands
RULE_ROW_FRAC = 0.25       # a row this full of rule pixels is a ruled line (for the line pitch)
MIN_RULE_GAP_FRAC = 0.03   # ignore rule "gaps" smaller than this fraction of the height
TEXT_ROW_FRAC = 0.12       # a text row has at least this share of a busy row's ink (95th percentile)
PITCH_FROM_BANDS = 1.3     # plain paper: guess the pitch from the median band height
MERGE_GAP = 0.2            # gaps under this many pitches are inside a line (superscripts, '=')
SPLIT_AT = 1.5             # bands taller than this many pitches are touching lines: split them
CUT_WINDOW = 0.35          # look for the emptiest row within this many pitches of the even cut
MIN_PART = 0.4             # never cut closer than this many pitches to a band edge
MIN_HEIGHT = 0.25          # a real line is at least this many pitches tall...
MIN_INK = 0.15             # ...and has at least this share of the median band's ink
SPAN_GAP = 2               # horizontal ink further than this many pitches away is a stray bit
MIN_STROKE_PX = 3          # leftover rule dashes are only 1-2 px tall

# trusting the model's boxes
MAX_SPREAD = 0.75          # the model's offsets may differ by at most this many pitches...
MAX_SHIFT = 1.0            # ...and no box may be a whole line away


def _run_mask(dark: np.ndarray, length: float, axis: int, density: float) -> np.ndarray:
    """Pixels inside a straight run of ink at least `length` long along `axis`."""
    d = dark if axis == 1 else dark.T
    n = d.shape[1]
    length = max(3, min(int(length), n))
    cs = np.pad(np.cumsum(d, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    full = (cs[:, length:] - cs[:, :-length]) >= density * length      # window i is a straight run
    fc = np.pad(np.cumsum(full, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    x = np.arange(n)
    hi = np.minimum(x, full.shape[1] - 1) + 1
    lo = np.maximum(x - length + 1, 0)
    covered = (fc[:, hi] - fc[:, lo]) > 0                               # some full window covers pixel x
    out = covered & d
    return out if axis == 1 else out.T


def _thicken(mask: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Spread the mask by r pixels across `axis`."""
    out = mask.copy()
    for k in range(1, r + 1):
        out |= np.roll(mask, k, axis=axis) | np.roll(mask, -k, axis=axis)
    return out


def _masks(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """(handwriting pixels, ruled-line pixels)."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    gray = a.mean(axis=2)
    red = (a[..., 0] - np.maximum(a[..., 1], a[..., 2])) > RED_MARGIN
    dark = (gray < min(DARK_MAX, float(np.median(gray)) * DARK_OF_MEDIAN)) & ~red
    h, w = dark.shape
    edge = max(2, int(EDGE_FRAC * w))
    dark[:, :edge] = False
    dark[:, w - edge:] = False
    rules = _thicken(_run_mask(_thicken(dark, SLANT_PX, 0), w * RULE_LEN_FRAC, 1, RUN_DENSITY), 1, 0)
    verticals = _thicken(_run_mask(_thicken(dark, SLANT_PX, 1), h * VERTICAL_LEN_FRAC, 0, RUN_DENSITY), 1, 1)
    return dark & ~rules & ~verticals, rules


def _runs(on: np.ndarray) -> list[list[int]]:
    """[start, end) of each run of True values."""
    out, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            out.append([start, y])
            start = None
    return out


def _rule_pitch(rules: np.ndarray) -> float | None:
    """Spacing between ruled lines in px, or None for plain paper."""
    h, w = rules.shape
    centers = [(a + b) / 2 for a, b in _runs(rules.sum(axis=1) > RULE_ROW_FRAC * w)]
    gaps = np.diff(centers)
    gaps = gaps[gaps > MIN_RULE_GAP_FRAC * h]
    return float(np.median(gaps)) if len(gaps) >= 2 else None


def _main_span(col_ink: np.ndarray, gap: float) -> tuple[int, int]:
    """Horizontal extent of a line's writing: the column cluster with the most ink."""
    cols = np.where(col_ink >= MIN_STROKE_PX)[0]
    if len(cols) == 0:
        cols = np.where(col_ink > 0)[0]
    groups = np.split(cols, np.where(np.diff(cols) > gap)[0] + 1)
    best = max(groups, key=lambda g: col_ink[g].sum())
    return int(best.min()), int(best.max()) + 1


def ink_bands(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Lines of handwriting as (y0, y1, x0, x1) pixel boxes, top to bottom."""
    ink, rules = _masks(img)
    rows = ink.sum(axis=1).astype(float)
    bands = _runs(rows > max(3.0, TEXT_ROW_FRAC * float(np.percentile(rows, 95))))
    if not bands:
        return []
    pitch = _rule_pitch(rules) or PITCH_FROM_BANDS * float(np.median([b[1] - b[0] for b in bands]))

    merged = [bands[0]]
    for b in bands[1:]:
        if b[0] - merged[-1][1] < MERGE_GAP * pitch:
            merged[-1][1] = b[1]
        else:
            merged.append(b)

    smooth = np.convolve(rows, np.ones(5) / 5, mode="same")
    split = []
    for y0, y1 in merged:
        k = round((y1 - y0) / pitch)
        if (y1 - y0) < SPLIT_AT * pitch or k < 2:
            split.append([y0, y1])
            continue
        cuts, prev = [], y0
        for j in range(1, k):
            guess = y0 + j * (y1 - y0) / k
            lo = int(max(prev + MIN_PART * pitch, guess - CUT_WINDOW * pitch))
            hi = int(min(y1 - MIN_PART * pitch, guess + CUT_WINDOW * pitch))
            if hi <= lo:
                continue
            prev = lo + int(np.argmin(smooth[lo:hi]))
            cuts.append(prev)
        edges = [y0, *cuts, y1]
        split += [[a, b] for a, b in zip(edges, edges[1:], strict=False)]

    inks = [ink[a:b].sum() for a, b in split]
    med_ink = float(np.median(inks))
    keep = [b for b, s in zip(split, inks, strict=True)
            if (b[1] - b[0]) >= MIN_HEIGHT * pitch and s >= MIN_INK * med_ink]
    out = []
    for y0, y1 in keep:
        x0, x1 = _main_span(ink[y0:y1].sum(axis=0), gap=SPAN_GAP * pitch)
        rows_on = np.where(ink[y0:y1, x0:x1].sum(axis=1) > 0)[0]
        out.append((y0 + int(rows_on.min()), y0 + int(rows_on.max()) + 1, x0, x1))
    return out


def snap_boxes(img: Image.Image, lines: list[dict], has_question: bool) -> tuple[list[dict], str]:
    """Move each line's box_2d (0-1000 scale) onto its ink band. Returns (lines, note); the
    note says whether it snapped or why it kept the model's boxes."""
    w, h = img.size
    if not lines:
        return lines, "no lines"
    bands = ink_bands(img)
    need = len(lines) + (1 if has_question else 0)
    if len(bands) != need:
        return lines, f"kept model boxes: found {len(bands)} ink bands, expected {need}"
    work = bands[1:] if has_question else bands                    # the top band is the question
    model = [ln.get("box_2d") for ln in lines]
    if any(not b or len(b) != 4 for b in model):
        return lines, "kept model boxes: model gave no box for some line"

    centers = [(b[0] + b[1]) / 2 for b in work]
    pitch = float(np.median(np.diff(centers))) if len(work) > 1 else float(work[0][1] - work[0][0])
    shifts = [c - (m[0] + m[2]) / 2 / 1000 * h for c, m in zip(centers, model, strict=True)]
    spread = max(shifts) - min(shifts)
    if spread > MAX_SPREAD * pitch:
        return lines, f"kept model boxes: shifts inconsistent ({spread:.0f}px vs line pitch {pitch:.0f}px)"
    if max(abs(s) for s in shifts) >= MAX_SHIFT * pitch:
        return lines, f"kept model boxes: a model box is a whole line away ({max(shifts, key=abs):.0f}px)"

    out = []
    for line, (y0, y1, x0, x1) in zip(lines, work, strict=True):
        out.append({**line, "box_model": line.get("box_2d"),
                    "box_2d": [round(y0 / h * 1000), round(x0 / w * 1000), round(y1 / h * 1000), round(x1 / w * 1000)]})
    return out, f"snapped to ink (model shift {np.mean(shifts):+.0f}px, pitch {pitch:.0f}px)"
