"""Synthetic examples for the protocol addendum: face region, minimum number of valid samples, M1.

Builds synthetic depth maps only (no dataset file, image or depth map is read), applies the rules of
PROTOCOL_ADDENDUM.md and writes seven tables, tables/synthetic_*.csv. Fixed seed; the tables are meant to be
byte-identical across platforms and numpy versions (see README, Reproducibility).

Exit codes: 0 success; 1 unexpected error; 2 invalid arguments, output folder missing or not writable, or an output
table that is not a writable regular file (all checked before any computation); 3 a value falls too close to a
rounding boundary (the table would not be portable). Tables are written to temporary files and renamed at the end.
"""

import argparse
import csv
import math
import os
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np

SEED = 20261218

# Geometry: nominal colour focal length from the datasheet field of view, not calibrated
# (c3-dpadd-feasibility/tables/nominal_geometry.csv, colour_focal_length_px); principal point assumed at the
# centre of an uncropped 1920x1080 frame; nominal depth-colour baseline 15 mm (same table, parallax row).
F_PX = 1396.8087
FRAME_W, FRAME_H = 1920, 1080
CX, CY = 960.0, 540.0
BASELINE_MM = 15.0

# Distances: code, nominal (mm), median over folder-3 pairs of the 10th percentile of valid depth in the
# labelled sector (labelled_sector_depth_by_folder_distance.csv, folder 3), used as the synthetic face depth.
DISTANCES = (("1", 1000, 948), ("1.5", 1500, 1338), ("2", 2000, 1787))

# Region rule (point 1).
SEARCH_MARGIN = 0.5        # search area: labelled column third widened by half a third on each side
RANGE_FRAC = 0.35          # reference depth must lie within nominal distance x (1 -/+ 0.35)
BAND_MM = 200              # foreground: valid pixels within 200 mm of the reference depth
BAND_ALTERNATIVES = (150, 300)
BAND_TRIED = (100,)        # tried and not kept (see PROTOCOL_ADDENDUM.md, point 1)
BANDS = (BAND_MM, *BAND_ALTERNATIVES, *BAND_TRIED)
AMBIGUOUS_RATIO = 0.5      # second-largest component >= half the largest: ambiguous
TOP_MIN_WIDTH_MM = 30      # top of the component: first row at least 30 mm wide
WIN_W_MM, WIN_H_MM = 80, 100   # face window, physical size
WIN_TOP_MM = 60            # window starts 60 mm below the top of the component
WIDTH_MIN_MM, WIDTH_MAX_MM = 110, 320   # plausible width of the component in the window rows
STEP_MAX_MM = 40           # |median(upper half) - median(lower half)| above this: two surfaces

# Minimum number of valid samples (point 2).
THRESHOLD = 400
THRESHOLD_ALTERNATIVES = (200, 800)
THRESHOLDS = (200, 400, 800)
SPACINGS = (2, 3, 4)

# Illustrative noise, not measured: standard deviation growing with the square of depth.
NOISE_MM_AT_1M = 2.0
MISSING_FRAC = 0.01        # isolated missing samples in the region scenes

REPLICATES_THRESHOLD = 4000
REPLICATES_M1 = 200

ROUND_MARGIN = 1e-5        # refuse values within 1e-5 of the last digit's half unit

# Degenerate phases (PROTOCOL_ADDENDUM.md, point 3). Spread ratio of the sample positions of a phase: smallest over
# largest eigenvalue of their 2x2 centred scatter matrix (thinnest over widest variance; 0 if all samples lie on a
# line or coincide, about 0.64 for a complete 80 x 100 mm window). Below SPREAD_MIN (condition number of that 2x2
# matrix above 1000) the phase is not used: a wide margin above the ratios of samples on a line (below 1e-16 in
# floating point). It decides whether the plane is determined, not how well the samples cover the window.
SPREAD_MIN = 0.001
DEPTH_MAX_MM = 65535       # largest value of a uint16 depth map; deeper values inside a window are an input error
PHASE_MIN_SAMPLES = 50     # a phase with fewer samples is not used (95 % half-width of its M1 about 20 %)
PHASE_MIN_FRACTION = 0.5   # M1 is defined only if at least half of the k^2 phases are used

TABLE_NAMES = (
    "synthetic_region_scenes.csv",
    "synthetic_region_summary.csv",
    "synthetic_window_samples.csv",
    "synthetic_threshold_precision.csv",
    "synthetic_plane_fit.csv",
    "synthetic_window_shift.csv",
    "synthetic_m1_spacing.csv",
    "synthetic_degenerate_phases.csv",
)


class OutputError(Exception):
    """Output folder missing or not writable (exit code 2)."""


class RoundingError(Exception):
    """A value lies too close to a rounding boundary (exit code 3)."""


class DegenerateFitError(ValueError):
    """The plane is not determined: fewer than 4 samples, sample positions on a line or nearly so (spread ratio below
    SPREAD_MIN), zero total weight, or a fitted 1/Z that is not positive."""


# ---------------------------------------------------------------- numbers

def fmt(value, decimals):
    """Fixed-point text; refuses values whose rounding could differ between platforms."""
    x = float(value)
    if not math.isfinite(x):
        raise RoundingError(f"non-finite value {x!r}")
    scaled = abs(x) * 10 ** decimals
    frac = scaled - math.floor(scaled)
    if abs(frac - 0.5) < ROUND_MARGIN:
        raise RoundingError(f"value {x!r} is within {ROUND_MARGIN} of a rounding boundary at {decimals} decimals")
    text = f"{x:.{decimals}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def uniform(gen, shape):
    """Uniform [0, 1) doubles from the raw 64-bit PCG64 stream (stable across numpy versions)."""
    count = int(np.prod(shape)) if len(shape) else 1
    raw = gen.random_raw(count)
    return ((raw >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)).reshape(shape)


def normal(gen, shape):
    """Approximately standard normal: sum of 12 uniforms minus 6 (only additions, so bit-reproducible)."""
    acc = uniform(gen, shape)
    for _ in range(11):
        acc = acc + uniform(gen, shape)
    return acc - 6.0


def generator(*keys):
    return np.random.PCG64([SEED, *keys])


def noise_sd(z_mm):
    return NOISE_MM_AT_1M * (z_mm / 1000.0) ** 2


def ci_halfwidth(n):
    """Relative half-width of the 95 % interval of a root-mean-square with n - 3 degrees of freedom."""
    if not n > 3:
        raise ValueError(f"at least 4 samples needed, got {n!r}")
    return 1.96 / math.sqrt(2.0 * (n - 3))


# ---------------------------------------------------------------- plane fit and M1

def spread_ratio(suu, svv, suv):
    """Smallest over largest eigenvalue of the centred scatter matrix [[suu, suv], [suv, svv]] (arrays broadcast).

    0 when the positions lie on a line or coincide. Only arithmetic and one square root (correctly rounded in IEEE
    754), so the value is the same on every platform; the smallest eigenvalue is computed as det / largest, without
    the cancellation of (trace - root) / 2."""
    trace = suu + svv
    root = np.sqrt((suu - svv) * (suu - svv) + 4.0 * suv * suv)
    largest = (trace + root) / 2.0
    det = suu * svv - suv * suv
    positive = largest > 0
    safe = np.where(positive, largest, 1.0)
    return np.where(positive, det / safe / safe, 0.0)


def affine_fit(u, v, y, w=None):
    """Weighted least-squares y ~ a + b u + c v along the last axis, normal equations on centred coordinates.

    u, v broadcast against y (shape (..., n)); w has the shape of y or is None. Returns the fitted values. Raises
    DegenerateFitError (never returns NaN) if a total weight is not positive, a sum overflows, or a spread ratio of
    the (weighted) positions is below SPREAD_MIN; ValueError if a weight is negative or NaN.
    """
    if w is None:
        w = np.ones_like(y)
    elif np.any(np.isnan(w) | (w < 0)):
        raise ValueError("weights must be non-negative numbers")
    u = np.broadcast_to(u, y.shape)
    v = np.broadcast_to(v, y.shape)
    sw = w.sum(axis=-1, keepdims=True)
    if not np.all(sw > 0):
        raise DegenerateFitError("plane not determined: total weight not positive")
    uc = u - (w * u).sum(axis=-1, keepdims=True) / sw
    vc = v - (w * v).sum(axis=-1, keepdims=True) / sw
    ym = (w * y).sum(axis=-1, keepdims=True) / sw
    yc = y - ym
    suu = (w * uc * uc).sum(axis=-1, keepdims=True)
    svv = (w * vc * vc).sum(axis=-1, keepdims=True)
    suv = (w * uc * vc).sum(axis=-1, keepdims=True)
    suy = (w * uc * yc).sum(axis=-1, keepdims=True)
    svy = (w * vc * yc).sum(axis=-1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        finite = all(np.all(np.isfinite(x)) for x in (sw, ym, suu, svv, suv, suy, svy))
    if not finite:
        raise DegenerateFitError("plane not determined: non-finite sums (NaN, or values or weights too large)")
    if not np.all(spread_ratio(suu, svv, suv) >= SPREAD_MIN):
        raise DegenerateFitError("plane not determined: sample positions on a line or nearly so")
    det = suu * svv - suv * suv
    b = (svv * suy - suv * svy) / det
    c = (suu * svy - suv * suy) / det
    with np.errstate(over="ignore", invalid="ignore"):
        fitted = ym + b * uc + c * vc
    if not np.all(np.isfinite(fitted)):
        raise DegenerateFitError("plane not determined: overflow in the fitted values")
    return fitted


def plane_residual(u, v, z, fit="inverse"):
    """Residual Z - Z_hat (mm). fit: 'inverse' (plane in 1/Z, the protocol's choice), 'z' (plane in Z),
    'refined' (1/Z with one reweighting step by Z_hat^4, i.e. least squares on the depth residual)."""
    z = np.asarray(z, dtype=np.float64)
    if fit not in ("inverse", "z", "refined"):
        raise ValueError(f"unknown fit {fit!r}")
    if not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError("depth must be finite and positive at every sample")
    if fit == "z":
        return z - affine_fit(u, v, z)
    q = 1.0e6 / z
    qhat = affine_fit(u, v, q)
    if fit == "refined":
        if not np.all(qhat > 0):
            raise DegenerateFitError("fitted 1/Z not positive")
        weights = (1.0e6 / qhat / 1000.0) ** 4
        qhat = affine_fit(u, v, q, weights)
    if not np.all(qhat > 0):
        raise DegenerateFitError("fitted 1/Z not positive")
    return z - 1.0e6 / qhat


def m1_from_samples(u, v, z, fit="inverse"):
    """M1 = sqrt(sum r^2 / (n - 3)) over distinct samples (last axis)."""
    n = np.shape(z)[-1]
    if n < 4:
        raise DegenerateFitError(f"at least 4 samples needed, got {n}")
    r = plane_residual(u, v, z, fit)
    return np.sqrt((r * r).sum(axis=-1) / (n - 3))


def m1_strided(maps, k, fit="inverse"):
    """M1 on pixel maps (..., h, w) without missing values: pixels at stride k, each of the k^2 phases,
    median over phases. Returns (M1 per map, samples per phase (median))."""
    h, w = maps.shape[-2:]
    values, counts = [], []
    for a in range(k):
        for b in range(k):
            sub = maps[..., a::k, b::k]
            rows, cols = np.meshgrid(np.arange(a, h, k), np.arange(b, w, k), indexing="ij")
            z = sub.reshape(sub.shape[:-2] + (-1,))
            values.append(m1_from_samples(cols.ravel().astype(float), rows.ravel().astype(float), z, fit))
            counts.append(z.shape[-1])
    return np.median(np.stack(values, axis=-1), axis=-1), float(np.median(counts))


def m1_pixels(maps, spacing, fit="inverse"):
    """M1 on all pixels with the count corrected to samples: n_eff = n_px / spacing^2 (step (iv))."""
    h, w = maps.shape[-2:]
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    z = maps.reshape(maps.shape[:-2] + (-1,))
    r = plane_residual(cols.ravel().astype(float), rows.ravel().astype(float), z, fit)
    n_px = r.shape[-1]
    n_eff = n_px / spacing ** 2
    if not n_eff > 3:
        raise DegenerateFitError(f"n_eff = {n_eff} samples, at least 4 needed")
    return np.sqrt((r * r).sum(axis=-1) / n_px * n_eff / (n_eff - 3))


def phase_spread(u, v):
    """Spread ratio of sample positions u, v (1-D arrays): see spread_ratio."""
    uc = u - u.mean()
    vc = v - v.mean()
    return float(spread_ratio((uc * uc).sum(), (vc * vc).sum(), (uc * vc).sum()))


def m1_window(win, mask, k, fit="inverse", min_samples=PHASE_MIN_SAMPLES, min_fraction=PHASE_MIN_FRACTION):
    """M1 and interquartile range of the residual (mm) of a window of a depth map, with phase diagnostics.

    Valid pixels in mask at stride k, each of the k^2 phases separately. A phase is used if it has at least
    max(4, min_samples) samples and its plane is determined (affine_fit does not raise DegenerateFitError: spread
    ratio of the positions at least SPREAD_MIN, fitted 1/Z positive) and its M1 and IQR are finite (no overflow).
    M1 and IQR are medians over the used phases; both are NaN if fewer than ceil(min_fraction * k^2) phases (at
    least 1) are used. Depth inside the mask must be in 0 < Z <= 65535 mm, the range of a uint16 map (ValueError
    otherwise). Returns (m1, iqr,
    phases_used, smallest spread ratio among the used phases, NaN if none).
    """
    needed = max(1, int(math.ceil(min_fraction * k * k)))
    values, iqrs, spreads = [], [], []
    for a in range(k):
        for b in range(k):
            sub_mask = mask[a::k, b::k]
            rows, cols = np.nonzero(sub_mask)
            z = win[a::k, b::k][sub_mask].astype(np.float64)
            if not np.all(np.isfinite(z) & (z > 0) & (z <= DEPTH_MAX_MM)):
                raise ValueError(f"depth must be in 0 < Z <= {DEPTH_MAX_MM} mm inside the mask")
            if rows.size < max(4, min_samples):
                continue
            u, v = cols * k + b + 0.0, rows * k + a + 0.0
            try:
                r = plane_residual(u, v, z, fit)
            except DegenerateFitError:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                value = float(np.sqrt((r * r).sum() / (r.size - 3)))
                q1, q3 = np.percentile(r, [25, 75])
            if not (math.isfinite(value) and math.isfinite(q3 - q1)):
                continue    # overflow (depth far outside any map): the phase is not used
            values.append(value)
            iqrs.append(float(q3 - q1))
            spreads.append(phase_spread(u, v))
    spread = min(spreads) if spreads else float("nan")
    if len(values) < needed:
        return float("nan"), float("nan"), len(values), spread
    return float(np.median(values)), float(np.median(iqrs)), len(values), spread


# ---------------------------------------------------------------- connected components

def components(mask):
    """4-connected components of a boolean 2-D mask from row runs. Returns (runs, root per run, sizes by root)."""
    h, w = mask.shape
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    n = rs.size
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bounds = np.searchsorted(rs, np.arange(h + 1)).tolist()
    cs_l, ce_l = cs.tolist(), ce.tolist()
    for r in range(1, h):
        i, i_end = bounds[r - 1], bounds[r]
        j, j_end = bounds[r], bounds[r + 1]
        while i < i_end and j < j_end:
            if cs_l[i] < ce_l[j] and cs_l[j] < ce_l[i]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if ce_l[i] < ce_l[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    sizes = np.bincount(roots, weights=(ce - cs), minlength=n) if n else np.zeros(0)
    return (rs, cs, ce), roots, sizes


def component_mask(shape, runs, roots, root):
    rs, cs, ce = runs
    out = np.zeros(shape, bool)
    for r, a, b in zip(rs[roots == root].tolist(), cs[roots == root].tolist(), ce[roots == root].tolist()):
        out[r, a:b] = True
    return out


# ---------------------------------------------------------------- region rule (point 1)

def locate_face_window(depth, column, nominal_mm, spacing, band_mm=BAND_MM):
    """Apply the region rule to a uint16 depth map (mm, 0 = missing) on the 1920x1080 colour grid.

    column: 0, 1, 2 = left, centre, right third named by the position label. Returns a dict with 'reason'
    (first failed rule, None if only the sample threshold remains to be checked), 'n_eff' and the window.
    """
    h, w = depth.shape
    third = w / 3.0
    a0 = max(0, int(round((column - SEARCH_MARGIN) * third)))
    a1 = min(w, int(round((column + 1 + SEARCH_MARGIN) * third)))
    area = depth[:, a0:a1]
    valid = area > 0
    out = {"reason": None, "z_ref": float("nan"), "z_head": float("nan"), "n_eff": 0.0, "window": None,
           "width_mm": float("nan"), "step_mm": float("nan"), "m1_mm": float("nan"), "iqr_mm": float("nan"),
           "phases_used": 0, "spread_min": float("nan")}
    if not valid.any():
        out["reason"] = "no_component"
        return out
    z_ref = float(np.percentile(area[valid], 10))
    out["z_ref"] = z_ref
    if not (1 - RANGE_FRAC) * nominal_mm <= z_ref <= (1 + RANGE_FRAC) * nominal_mm:
        out["reason"] = "depth_out_of_range"
        return out
    fg = valid & (np.abs(area.astype(np.float64) - z_ref) <= band_mm)
    runs, roots, sizes = components(fg)
    if sizes.size == 0:
        out["reason"] = "no_component"
        return out
    px_ref = F_PX / z_ref
    win_px_ref = int(round(WIN_W_MM * px_ref)) * int(round(WIN_H_MM * px_ref))
    order = np.argsort(-sizes, kind="stable")
    largest = sizes[order[0]] if sizes.size else 0.0
    if largest < win_px_ref:
        out["reason"] = "no_component"
        return out
    second = sizes[order[1]] if sizes.size > 1 else 0.0
    if second >= AMBIGUOUS_RATIO * largest:
        out["reason"] = "ambiguous"
        return out
    comp = component_mask(area.shape, runs, roots, order[0])

    wide_rows = np.nonzero(comp.sum(axis=1) >= int(round(TOP_MIN_WIDTH_MM * px_ref)))[0]
    if wide_rows.size == 0:
        out["reason"] = "implausible_width"
        out["width_mm"] = 0.0
        return out
    top = int(wide_rows[0])
    band_rows = slice(top, min(h, top + int(round((WIN_TOP_MM + WIN_H_MM) * px_ref))))
    z_head = float(np.median(area[band_rows][comp[band_rows]]))
    out["z_head"] = z_head
    px = F_PX / z_head
    wpx, hpx = int(round(WIN_W_MM * px)), int(round(WIN_H_MM * px))
    r0 = top + int(round(WIN_TOP_MM * px))
    r1 = r0 + hpx
    if comp[0].any() or r1 > h:
        out["reason"] = "head_cut_by_frame"
        return out
    rows = comp[r0:r1]
    has = rows.any(axis=1)
    if not has.any():
        out["reason"] = "implausible_width"
        out["width_mm"] = 0.0
        return out
    left = np.argmax(rows, axis=1)
    right = rows.shape[1] - 1 - np.argmax(rows[:, ::-1], axis=1)
    centre = float(np.median((left[has] + right[has]) / 2.0))
    c0 = int(math.floor(centre - (wpx - 1) / 2.0 + 0.5))
    c1 = c0 + wpx
    touches = rows[:, 0].any() or rows[:, -1].any()
    if touches or c0 < 0 or c1 > area.shape[1]:
        out["reason"] = "head_cut_by_frame"
        return out
    extent = np.where(has, right - left + 1, 0)
    width_mm = float(np.median(extent)) / px
    out["width_mm"] = width_mm
    out["window"] = (r0, c0 + a0, hpx, wpx)
    if not WIDTH_MIN_MM <= width_mm <= WIDTH_MAX_MM:
        out["reason"] = "implausible_width"
        return out
    win = area[r0:r1, c0:c1]
    wmask = comp[r0:r1, c0:c1]
    upper = win[: hpx // 2][wmask[: hpx // 2]]
    lower = win[hpx // 2:][wmask[hpx // 2:]]
    if upper.size and lower.size:
        step = abs(float(np.median(upper)) - float(np.median(lower)))
        out["step_mm"] = step
        if step > STEP_MAX_MM:
            out["reason"] = "two_surfaces"
            return out
    out["n_eff"] = int(wmask.sum()) / spacing ** 2
    out["m1_mm"], out["iqr_mm"], out["phases_used"], out["spread_min"] = m1_window(win, wmask, spacing)
    if not math.isfinite(out["m1_mm"]):
        out["reason"] = "too_few_phases"
    return out


def decision(result, threshold):
    """Final decision for one sample threshold. A window is included only if no rule failed, M1 is a finite number
    and n_eff reaches the threshold; a non-finite or missing M1 (which the rules above already exclude) gives
    'm1_not_finite'."""
    if result["reason"] is not None:
        return result["reason"]
    m1 = result.get("m1_mm")
    if isinstance(m1, bool) or not isinstance(m1, (int, float, np.integer, np.floating)) or not math.isfinite(m1):
        return "m1_not_finite"
    return "included" if result["n_eff"] >= threshold else "too_few_samples"


# ---------------------------------------------------------------- synthetic scenes

def face_relief(dx, dy):
    """Depth offset (mm, positive = farther) of a smooth face-like surface; dx, dy in mm from the head centre
    line and the head top (dy downwards). Polynomials only."""
    z = np.minimum(dx * dx, 75.0 * 75.0) / 160.0
    for ex in (-32.0, 32.0):
        r2 = (dx - ex) ** 2 + (dy - 115.0) ** 2
        z = z + np.where(r2 < 324.0, 8.0 * (1.0 - r2 / 324.0) ** 2, 0.0)
    t = np.where(dy < 120.0, 0.0, np.where(dy <= 170.0, (dy - 120.0) / 50.0,
                                            np.where(dy <= 185.0, (185.0 - dy) / 15.0, 0.0)))
    q = dx / 10.0
    z = z - np.where(np.abs(dx) < 10.0, 20.0 * t * (1.0 - q * q) ** 2, 0.0)
    return z


def ellipse(x, y, cx, cy, ax, ay):
    return ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 <= 1.0


def rect(x, y, x0, x1, y0, y1):
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def make_region_scene(kind, z0, col_px, top_px, hair_mm, gen, spacing=2, variant=None):
    """Synthetic depth map (uint16, 1920x1080, blocks of spacing x spacing px), target mask and the pixel
    centre of the intended window.

    The head centre line is at column col_px and the head top at row top_px; every object is sized in mm at its
    own depth (perspective). kind: 'bona fide', 'printed photo', 'cut photo'. variant: None or the exclusion
    scene to build (EXCLUSION_SCENES).
    """
    gw, gh = FRAME_W // spacing, FRAME_H // spacing
    u = (np.arange(gw) * spacing + (spacing - 1) / 2.0)[None, :]
    v = (np.arange(gh) * spacing + (spacing - 1) / 2.0)[:, None]
    shape = (gh, gw)
    subject_z = 2.0 * z0 if variant == "depth_out_of_range" else z0
    if variant == "head_cut_by_frame":
        top_px = -50.0 * F_PX / subject_z
    wall = subject_z + 1200.0
    depth = np.full(shape, np.inf)

    def rel(zp, anchor_col=col_px):
        """Lateral mm (x right, y down) at depth zp, relative to the head centre line and head top."""
        x = (u - anchor_col) * zp / F_PX
        y = (v - top_px) * zp / F_PX
        return np.broadcast_to(x, shape), np.broadcast_to(y, shape)

    def put(mask, z):
        nonlocal depth
        won = mask & (np.broadcast_to(z, shape) < depth)
        depth = np.where(won, z, depth)
        return won

    def person(anchor_col):
        x, y = rel(subject_z, anchor_col)
        put(rect(x, y, -200, 200, 250, 1e9), subject_z + 30.0 + x * x / 800.0)
        put(rect(x, y, -55, 55, 200, 260), subject_z + 40.0)
        head = ellipse(x, y, 0.0, 115.0, 75.0, 115.0)
        return put(head, subject_z + face_relief(x, y)), head, y

    if variant == "ambiguous":
        offset = 225.0 * F_PX / subject_z
        head_px, target, y_head = person(col_px - offset)
        person(col_px + offset)
        col_px = col_px - offset
    else:
        head_px, target, y_head = person(col_px)
    true_c = (col_px, top_px + 110.0 * F_PX / subject_z)

    if kind in ("printed photo", "cut photo"):
        zs = subject_z - 60.0
        x, y = rel(zs)
        sheet_top = 120.0 if variant == "two_surfaces" else -40.0
        sheet = rect(x, y, -105, 105, sheet_top, sheet_top + 297)
        target = sheet.copy()
        if kind == "cut photo":
            for ex in (-32.0, 32.0):
                sheet &= ~ellipse(x, y, ex, sheet_top + 40.0 + 115.0, 16.0, 8.0)
        put(sheet, zs)
        xh, yh = rel(subject_z - 50.0)
        for side in (-1.0, 1.0):
            put(rect(xh, yh, side * 110 - 25, side * 110 + 25, sheet_top + 180, sheet_top + 280), subject_z - 50.0)
        head_px = head_px & (depth > zs)
        true_c = (col_px, top_px + (sheet_top + 110.0) * F_PX / zs)
    if variant == "implausible_width_wide":
        x, y = rel(subject_z - 60.0)
        put(rect(x, y, -250, 250, -40, 300), subject_z - 60.0)
    if variant == "implausible_width_narrow":
        x, y = rel(subject_z + 10.0)
        put(rect(x, y, 90, 170, -180, 260), subject_z + 10.0)

    missing = np.zeros(shape, bool)
    if hair_mm > 0:
        missing |= head_px & (y_head < hair_mm)
    if variant == "too_few_samples":
        x, y = rel(subject_z)
        missing |= rect(x, y, -34, 60, 50, 175)
    if variant == "no_component":
        missing |= np.isfinite(depth) & (uniform(gen, shape) < 0.5)

    near = np.isfinite(depth)
    depth = np.where(near, depth, wall)
    if variant == "no_component":
        missing |= ~near
    else:
        # Contour zeros left of the subject (one-sided, as in the feasibility report): width = parallax
        # difference between subject and background for the nominal baseline, in samples.
        k = int(round(F_PX * BASELINE_MM * (1.0 / subject_z - 1.0 / wall) / spacing))
        edge = near & ~np.concatenate([np.zeros((gh, 1), bool), near[:, :-1]], axis=1)
        occl = np.zeros(shape, bool)
        for t in range(1, k + 1):
            occl[:, :-t] |= edge[:, t:]
        missing |= occl & ~near
    noisy = depth + noise_sd(depth) * normal(gen, shape)
    missing |= uniform(gen, shape) < MISSING_FRAC
    grid = np.where(missing, 0.0, np.clip(np.rint(noisy), 1.0, 65534.0)).astype(np.uint16)
    full = np.repeat(np.repeat(grid, spacing, axis=0), spacing, axis=1)
    target_full = np.repeat(np.repeat(target, spacing, axis=0), spacing, axis=1)
    return full, target_full, true_c


EXCLUSION_SCENES = (
    ("depth_out_of_range", "depth_out_of_range", "bona fide", "subject at twice the labelled distance"),
    ("no_component", "no_component", "bona fide", "half of the subject's samples and all of the background missing"),
    ("ambiguous", "ambiguous", "bona fide", "two persons side by side in the search area"),
    ("head_cut_by_frame", "head_cut_by_frame", "bona fide", "head top 50 mm above the frame"),
    ("implausible_width_wide", "implausible_width", "bona fide", "500 mm wide flat object held at the face"),
    ("implausible_width_narrow", "implausible_width", "bona fide", "raised arm above the head"),
    ("two_surfaces", "two_surfaces", "printed photo", "sheet held low: window straddles forehead and sheet"),
    ("too_few_samples", "too_few_samples", "bona fide", "missing depth over most of the face window"),
)
TYPES = ("bona fide", "printed photo", "cut photo")
COLUMN_CENTRES = (320.0, 960.0, 1600.0)
TOP_ROWS = (130.0, 260.0, 390.0)


def region_experiment():
    scene_rows, summary_rows = [], []
    results = {}   # (band, distance, type) -> list of (result, scene info)
    for d_index, (d_m, nominal, z0) in enumerate(DISTANCES):
        for t_index, kind in enumerate(TYPES):
            for p_index in range(9):
                col, row = p_index % 3, p_index // 3
                gen = generator(1, d_index, t_index, p_index)
                jitter = (uniform(gen, (3,)) - 0.5) * np.array([320.0, 80.0, 0.0])
                hair = float(uniform(gen, (1,))[0]) * 40.0
                depth, target, true_c = make_region_scene(
                    kind, z0, COLUMN_CENTRES[col] + jitter[0], TOP_ROWS[row] + jitter[1], hair, gen)
                for band in BANDS:
                    res = locate_face_window(depth, col, nominal, 2, band)
                    info = {"distance_m": d_m, "z0": z0, "type": kind, "position": p_index + 1,
                            "column": col, "hair_mm": hair, "true_c": true_c, "target": None}
                    if res["window"] is not None:
                        r0, c0, hpx, wpx = res["window"]
                        info["on_target"] = float(target[r0:r0 + hpx, c0:c0 + wpx].mean())
                    results.setdefault((band, d_m, kind), []).append((res, info))
                    if band == BAND_MM:
                        scene_rows.append(scene_row("localisation", f"position {p_index + 1}", d_m, kind, "included",
                                                    res, info))
    for e_index, (variant, expected, kind, description) in enumerate(EXCLUSION_SCENES):
        for d_index, (d_m, nominal, z0) in enumerate(DISTANCES):
            gen = generator(2, e_index, d_index)
            depth, target, true_c = make_region_scene(kind, z0, 960.0, 300.0, 0.0, gen, variant=variant)
            res = locate_face_window(depth, 1, nominal, 2, BAND_MM)
            info = {"distance_m": d_m, "z0": z0, "type": kind, "true_c": true_c, "hair_mm": 0.0}
            if res["window"] is not None:
                r0, c0, hpx, wpx = res["window"]
                info["on_target"] = float(target[r0:r0 + hpx, c0:c0 + wpx].mean())
            scene_rows.append(scene_row("exclusion", description, d_m, kind, expected, res, info))

    for band in BANDS:
        for d_m, _, z0 in DISTANCES:
            for kind in TYPES:
                items = results[(band, d_m, kind)]
                dys, dxs, ons, neffs = [], [], [], []
                excluded = {t: 0 for t in THRESHOLDS}
                for res, info in items:
                    for t in THRESHOLDS:
                        if decision(res, t) != "included":
                            excluded[t] += 1
                    if res["window"] is not None and res["reason"] is None:
                        r0, c0, hpx, wpx = res["window"]
                        mmpp = res["z_head"] / F_PX
                        dxs.append(abs((c0 + (wpx - 1) / 2.0 - info["true_c"][0]) * mmpp))
                        dys.append(abs((r0 + (hpx - 1) / 2.0 - info["true_c"][1]) * mmpp))
                        ons.append(info["on_target"])
                        neffs.append(res["n_eff"])
                summary_rows.append([
                    str(band), d_m, kind, str(len(items)),
                    str(excluded[200]), str(excluded[400]), str(excluded[800]),
                    fmt(np.median(dys), 1) if dys else "", fmt(max(dys), 1) if dys else "",
                    fmt(max(dxs), 1) if dxs else "", fmt(100 * min(ons), 1) if ons else "",
                    fmt(np.median(neffs), 3) if neffs else "",
                ])
    return scene_rows, summary_rows


def scene_row(group, description, d_m, kind, expected, res, info):
    mmpp = res["z_head"] / F_PX if math.isfinite(res["z_head"]) else float("nan")
    dx = dy = on = ""
    wpx = hpx = ""
    if res["window"] is not None:
        r0, c0, hpx_i, wpx_i = res["window"]
        wpx, hpx = str(wpx_i), str(hpx_i)
        if res["reason"] is None:
            dx = fmt((c0 + (wpx_i - 1) / 2.0 - info["true_c"][0]) * mmpp, 1)
            dy = fmt((r0 + (hpx_i - 1) / 2.0 - info["true_c"][1]) * mmpp, 1)
            on = fmt(100 * info["on_target"], 1)
    return [
        group, description, d_m, kind, fmt(info["hair_mm"], 1), expected,
        decision(res, 200), decision(res, 400), decision(res, 800),
        fmt(res["z_ref"], 1) if math.isfinite(res["z_ref"]) else "",
        fmt(res["z_head"], 1) if math.isfinite(res["z_head"]) else "",
        wpx, hpx, fmt(res["width_mm"], 1) if math.isfinite(res["width_mm"]) else "",
        fmt(res["step_mm"], 1) if math.isfinite(res["step_mm"]) else "",
        fmt(res["n_eff"], 2), dx, dy, on,
        fmt(res["m1_mm"], 3) if math.isfinite(res["m1_mm"]) else "",
        fmt(res["iqr_mm"], 3) if math.isfinite(res["iqr_mm"]) else "",
    ]


# ---------------------------------------------------------------- point 2

def window_size_px(z_mm):
    px = F_PX / z_mm
    return int(round(WIN_W_MM * px)), int(round(WIN_H_MM * px))


def window_samples_table():
    rows = []
    for d_m, _, z0 in DISTANCES:
        wpx, hpx = window_size_px(z0)
        for s in SPACINGS:
            n_eff = wpx * hpx / s ** 2
            rows.append([d_m, str(z0), str(wpx), str(hpx), str(wpx * hpx), str(s), fmt(n_eff, 1),
                         *("yes" if n_eff >= t else "no" for t in THRESHOLDS),
                         *(fmt(100.0 * t / n_eff, 1) for t in THRESHOLDS)])
    return rows


def threshold_precision_table():
    rows = []
    shapes = {200: (10, 20), 400: (20, 20), 800: (20, 40)}
    for index, n in enumerate(THRESHOLDS):
        gh, gw = shapes[n]
        gen = generator(3, index)
        z = 1000.0 + normal(gen, (REPLICATES_THRESHOLD, gh * gw))
        rows.append(precision_row(n, "independent", z, gh, gw))
    # Correlated: 2x2 moving average of independent noise on the sample grid, rescaled to unit variance.
    gh, gw = shapes[THRESHOLD]
    gen = generator(3, 9)
    e = normal(gen, (REPLICATES_THRESHOLD, gh + 1, gw + 1))
    corr = (e[:, :-1, :-1] + e[:, 1:, :-1] + e[:, :-1, 1:] + e[:, 1:, 1:]) / 2.0
    rows.append(precision_row(THRESHOLD, "correlated (2x2 moving average)", 1000.0 + corr.reshape(
        REPLICATES_THRESHOLD, -1), gh, gw))
    return rows


def precision_row(n, noise, z, gh, gw):
    rows, cols = np.meshgrid(np.arange(gh) * 2.0, np.arange(gw) * 2.0, indexing="ij")
    m1 = m1_from_samples(cols.ravel(), rows.ravel(), z)   # unit noise: M1 / sigma
    p2, p50, p97 = np.percentile(m1, [2.5, 50, 97.5])
    half = (p97 - p2) / 2.0
    n_equiv = 3.0 + (1.96 / half) ** 2 / 2.0
    return [str(n), noise, str(z.shape[0]), fmt(100 * ci_halfwidth(n), 2), fmt(p2, 4), fmt(p50, 4),
            fmt(p97, 4), fmt(100 * half, 2), fmt(n_equiv, 0)]


# ---------------------------------------------------------------- point 3

SURFACES = ("sheet", "face")
SHEET_SLOPES = (0.25, 0.25)
FACE_SLOPE = 0.25


def surface_depth(surface, z0, u, v, slope=None, shift_mm=0.0):
    """Noise-free depth (mm) at pixel coordinates u, v. Planes pass through depth z0 on the optical axis. The face
    window is centred on the axis, 110 mm below the head top, or shift_mm lower."""
    xt, yt = (u - CX) / F_PX, (v - CY) / F_PX
    if surface == "plane":
        return z0 / (1.0 - slope * xt)
    if surface == "sheet":
        return z0 / (1.0 - SHEET_SLOPES[0] * xt - SHEET_SLOPES[1] * yt)
    if surface == "face":
        mmpp = z0 / F_PX
        return z0 / (1.0 - FACE_SLOPE * xt) + face_relief((u - CX) * mmpp, (v - CY) * mmpp + 110.0 + shift_mm)
    raise ValueError(surface)


def window_origin(wpx, hpx, centre_u=CX):
    return int(round(centre_u - wpx / 2.0)), int(round(CY - hpx / 2.0))


def block_map(surface, z0, s, wpx, hpx, gen=None, replicates=1, average_from=None):
    """Pixel window (replicates, hpx, wpx) with blocks of s px aligned with the window origin.

    Block value = depth at the block centre (+ noise, rounded to mm). average_from = 2 builds 4 px blocks as the
    mean of the 2x2 blocks of 2 px they contain (noise added to the 2 px samples, rounding after averaging).
    """
    u0, v0 = window_origin(wpx, hpx)
    gw, gh = -(-wpx // s), -(-hpx // s)
    if average_from:
        f = s // average_from
        sub = block_values(surface, z0, average_from, u0, v0, gw * f, gh * f, gen, replicates, rounded=False)
        vals = sub.reshape(replicates, gh, f, gw, f).mean(axis=(2, 4))
        vals = np.rint(vals) if gen is not None else vals
    else:
        vals = block_values(surface, z0, s, u0, v0, gw, gh, gen, replicates, rounded=gen is not None)
    full = np.repeat(np.repeat(vals, s, axis=1), s, axis=2)
    return full[:, :hpx, :wpx]


def block_values(surface, z0, s, u0, v0, gw, gh, gen, replicates, rounded):
    u = u0 + np.arange(gw) * s + (s - 1) / 2.0
    v = v0 + np.arange(gh) * s + (s - 1) / 2.0
    z = np.broadcast_to(surface_depth(surface, z0, u[None, :], v[:, None]), (gh, gw))[None, :, :]
    if gen is None:
        return np.broadcast_to(z, (replicates, gh, gw)).copy()
    noisy = z + noise_sd(z) * normal(gen, (replicates, gh, gw))
    return np.rint(noisy) if rounded else noisy


SIDE_COLUMN_PX = 1500.0   # window centre column of the off-axis case (side third of the frame)
PLANE_CASES = (
    ("plane tilted 27 deg about the vertical axis", "plane", 0.5, CX),
    ("plane tilted 45 deg about the vertical axis", "plane", 1.0, CX),
    ("plane tilted 45 deg, window centred at column 1500", "plane", 1.0, SIDE_COLUMN_PX),
    ("synthetic face", "face", None, CX),
)


def plane_fit_table():
    """Noise-free surfaces, 2 px blocks: M1 with the plane fitted in 1/Z, in Z, refined; before and after rounding
    to 1 mm; and M1 on all pixels (count corrected to samples) for 2 and 4 px blocks, before rounding."""
    rows = []
    for d_m, _, z0 in DISTANCES:
        wpx, hpx = window_size_px(z0)
        for label, surface, slope, centre_u in PLANE_CASES:
            vals = {}
            for rounded in (False, True):
                maps = block_map_noise_free(surface, z0, 2, wpx, hpx, slope, rounded, centre_u)
                for fit in ("inverse", "z", "refined"):
                    m1, count = m1_strided(maps, 2, fit)
                    vals[(fit, rounded)] = float(m1[0])
            all_px = [float(m1_pixels(block_map_noise_free(surface, z0, s, wpx, hpx, slope, False, centre_u), s)[0])
                      for s in (2, 4)]
            rows.append([d_m, str(z0), label, fmt(count, 1),
                         fmt(vals[("inverse", False)], 3), fmt(vals[("inverse", True)], 3),
                         fmt(vals[("z", False)], 3), fmt(vals[("z", True)], 3),
                         fmt(vals[("refined", True)], 3), fmt(all_px[0], 3), fmt(all_px[1], 3)])
    return rows


SHIFTS_MM = (0, 10, 20, 40)


def window_shift_table():
    """M1 of the synthetic face (noise-free, rounded to 1 mm, 2 px blocks) with the window moved down."""
    rows = []
    for d_m, _, z0 in DISTANCES:
        wpx, hpx = window_size_px(z0)
        base = None
        for shift in SHIFTS_MM:
            maps = block_map_noise_free("face", z0, 2, wpx, hpx, None, True, CX, shift)
            m1 = float(m1_strided(maps, 2)[0][0])
            base = m1 if base is None else base
            rows.append([d_m, str(z0), str(shift), fmt(m1, 3), fmt(m1 / base, 3)])
    return rows


def block_map_noise_free(surface, z0, s, wpx, hpx, slope, rounded, centre_u=CX, shift_mm=0.0):
    u0, v0 = window_origin(wpx, hpx, centre_u)
    gw, gh = -(-wpx // s), -(-hpx // s)
    u = u0 + np.arange(gw) * s + (s - 1) / 2.0
    v = v0 + np.arange(gh) * s + (s - 1) / 2.0
    z = np.broadcast_to(surface_depth(surface, z0, u[None, :], v[:, None], slope, shift_mm), (gh, gw))
    if rounded:
        z = np.rint(z)
    full = np.repeat(np.repeat(z, s, axis=0), s, axis=1)[None, :hpx, :wpx]
    return full


SPACING_CONFIGS = (
    ("2 px native, stride 2", 2, None, 2, False),
    ("3 px native, stride 3", 3, None, 3, False),
    ("4 px native, stride 4", 4, None, 4, False),
    ("2 px decimated to 3 px density, stride 3", 2, None, 3, False),
    ("2 px decimated to 4 px density, stride 4", 2, None, 4, False),
    ("4 px as mean of 2x2 samples of 2 px, stride 4", 4, 2, 4, False),
    ("2 px, all pixels (n_eff = pixels / 4)", 2, None, 1, True),
    ("4 px, all pixels (n_eff = pixels / 16)", 4, None, 1, True),
)


def m1_spacing_table():
    rows = []
    for d_index, (d_m, _, z0) in enumerate(DISTANCES):
        wpx, hpx = window_size_px(z0)
        for s_index, surface in enumerate(SURFACES):
            medians = {}
            for c_index, (label, s, avg, stride, all_px) in enumerate(SPACING_CONFIGS):
                gen = generator(4, d_index, s_index, c_index)
                maps = block_map(surface, z0, s, wpx, hpx, gen, REPLICATES_M1, average_from=avg)
                if all_px:
                    m1 = m1_pixels(maps, s)
                    count = wpx * hpx / s ** 2
                else:
                    m1, count = m1_strided(maps, stride)
                p2, p50, p97 = np.percentile(m1, [2.5, 50, 97.5])
                medians[label] = p50
                rows.append([d_m, str(z0), surface, label, fmt(count, 1), fmt(p50, 3), fmt(p2, 3), fmt(p97, 3)])
            base = medians[SPACING_CONFIGS[0][0]]
            for row in rows[-len(SPACING_CONFIGS):]:
                row.append(fmt(medians[row[3]] / base, 3))
    noise = {d_m: noise_sd(z0) for d_m, _, z0 in DISTANCES}
    for row in rows:
        row.insert(3, fmt(noise[row[0]], 3))
    return rows


# ---------------------------------------------------------------- tables

HEADERS = {
    "synthetic_region_scenes.csv": [
        "group", "scene", "distance_m", "presentation", "hair_missing_mm", "expected", "decision_t200",
        "decision_t400", "decision_t800", "z_ref_mm", "z_head_mm", "window_w_px", "window_h_px", "width_mm",
        "step_mm", "n_eff", "centre_error_x_mm", "centre_error_y_mm", "window_on_target_pct", "m1_mm", "iqr_mm"],
    "synthetic_region_summary.csv": [
        "band_mm", "distance_m", "presentation", "scenes", "excluded_t200", "excluded_t400", "excluded_t800",
        "median_abs_error_y_mm", "max_abs_error_y_mm", "max_abs_error_x_mm", "min_window_on_target_pct",
        "median_n_eff"],
    "synthetic_window_samples.csv": [
        "distance_m", "z_mm", "window_w_px", "window_h_px", "window_px", "spacing_px", "n_eff",
        "meets_200", "meets_400", "meets_800", "min_valid_pct_200", "min_valid_pct_400", "min_valid_pct_800"],
    "synthetic_threshold_precision.csv": [
        "samples", "noise", "replicates", "formula_halfwidth_pct", "m1_over_sigma_p2_5", "m1_over_sigma_p50",
        "m1_over_sigma_p97_5", "empirical_halfwidth_pct", "equivalent_independent_samples"],
    "synthetic_plane_fit.csv": [
        "distance_m", "z_mm", "surface", "samples_per_phase", "m1_inverse_exact_mm", "m1_inverse_rounded_mm",
        "m1_z_exact_mm", "m1_z_rounded_mm", "m1_refined_rounded_mm", "m1_all_pixels_2px_exact_mm",
        "m1_all_pixels_4px_exact_mm"],
    "synthetic_window_shift.csv": [
        "distance_m", "z_mm", "shift_down_mm", "m1_rounded_mm", "ratio_to_no_shift"],
    "synthetic_degenerate_phases.csv": [
        "group", "case", "k", "phases_total", "phases_used", "spread_ratio_min", "m1_mm", "iqr_mm", "windows",
        "windows_with_degenerate_phase", "windows_m1_defined", "m1_over_sigma_p2_5", "m1_over_sigma_p50",
        "m1_over_sigma_p97_5"],
    "synthetic_m1_spacing.csv": [
        "distance_m", "z_mm", "surface", "noise_sd_mm", "configuration", "samples_per_phase_median", "m1_median_mm",
        "m1_p2_5_mm", "m1_p97_5_mm", "ratio_to_2px_native"],
}


THIN_WINDOW_PX = (80, 64)     # rows, columns: a window of about 2 m (63 x 78 px)
THIN_CASES = ((2, 1), (2, 2), (2, 3), (4, 1), (4, 8), (4, 12), (4, 15))   # (k, phases thinned)
THIN_SAMPLES = (4, 50)
REPLICATES_THIN = 200


def supervisor_mask(k, size=128):
    """Mask of the regression case: phase (0, 0) keeps only row 0, so its samples lie on one line."""
    mask = np.ones((size, size), dtype=bool)
    mask[::k, ::k] = False
    mask[0, ::k] = True
    return mask


def degenerate_phase_table():
    """Phase rule shown on hand-made windows and a simulation (PROTOCOL_ADDENDUM.md, point 3)."""
    rows = []

    def single(group, case, k, win, mask):
        m1, iqr, used, spread = m1_window(win, mask, k)
        rows.append([group, case, str(k), str(k * k), str(used), fmt(spread, 6) if math.isfinite(spread) else "",
                     fmt(m1, 3) if math.isfinite(m1) else "", fmt(iqr, 3) if math.isfinite(iqr) else "",
                     "", "", "", "", "", ""])

    # The supervisor's case: the phase on row 0 has 64 samples on a line at k = 2 (not used: spread ratio 0) and 32
    # at k = 4 (not used: fewer than 50); on 256 x 256 at k = 4 it has 64 samples and the spread ratio decides.
    for size, k, why in ((128, 2, "64 samples on a line, spread ratio 0"), (128, 4, "32 samples, fewer than 50"),
                         (256, 4, "64 samples on a line, spread ratio 0")):
        single("regression", f"constant 1000 mm, {size} x {size}, phase (0, 0) on row 0 only ({why})", k,
               np.full((size, size), 1000.0), supervisor_mask(k, size))
    # Edge of the spread criterion: R x C samples at stride 1 have spread ratio (R^2 - 1) / (C^2 - 1); with R = 2,
    # C = 54 gives 3 / 2915 = 0.001029 (used) and C = 55 gives 3 / 3024 = 0.000992 (not used).
    for cols in (54, 55):
        ii, jj = np.meshgrid(np.arange(2), np.arange(cols), indexing="ij")
        win = 1000.0 + ((ii + jj) % 2)
        single("spread edge", f"2 x {cols} samples, stride 1", 1, win, np.ones((2, cols), bool))
    e_index = [i for i, e in enumerate(EXCLUSION_SCENES) if e[0] == "too_few_samples"][0]
    for d_index, (d_m, nominal, z0) in enumerate(DISTANCES):
        gen = generator(2, e_index, d_index)
        depth, _, _ = make_region_scene("bona fide", z0, 960.0, 300.0, 0.0, gen, variant="too_few_samples")
        res = locate_face_window(depth, 1, nominal, 2, BAND_MM)
        rows.append(["strip", f"valid samples in a strip at {d_m} m (exclusion scene)", "2", "4",
                     str(res["phases_used"]), fmt(res["spread_min"], 6), fmt(res["m1_mm"], 3),
                     fmt(res["iqr_mm"], 3), "", "", "", "", "", ""])
    h, w = THIN_WINDOW_PX
    for c_index, (k, thinned) in enumerate(THIN_CASES):
        for m in THIN_SAMPLES:
            for rule, (min_samples, min_fraction) in (("rule", (PHASE_MIN_SAMPLES, PHASE_MIN_FRACTION)),
                                                      ("no minimum", (4, 0.0))):
                gen = generator(9, c_index, m)
                values, degenerate = [], 0
                for _ in range(REPLICATES_THIN):
                    win = 1000.0 + normal(gen, (h, w))
                    mask = np.ones((h, w), bool)
                    for index in range(thinned):
                        a, b = divmod(index, k)
                        sub = mask[a::k, b::k]
                        keep = np.zeros(sub.size, bool)
                        keep[np.argsort(uniform(gen, (sub.size,)), kind="stable")[:m]] = True
                        mask[a::k, b::k] = keep.reshape(sub.shape)
                    spreads = []
                    for index in range(thinned):
                        a, b = divmod(index, k)
                        rr, cc = np.nonzero(mask[a::k, b::k])
                        spreads.append(phase_spread(cc * k + b + 0.0, rr * k + a + 0.0))
                    degenerate += min(spreads) < SPREAD_MIN if spreads else 0
                    m1 = m1_window(win, mask, k, "inverse", min_samples, min_fraction)[0]
                    if math.isfinite(m1):
                        values.append(m1)
                cells = ["", "", ""]
                if values:
                    cells = [fmt(x, 3) for x in np.percentile(values, [2.5, 50, 97.5])]
                rows.append(["thin phases", f"{thinned} of {k * k} phases with {m} samples, {rule}", str(k),
                             str(k * k), "", "", "", "", str(REPLICATES_THIN), str(degenerate), str(len(values)),
                             *cells])
    return rows


def build_tables():
    scenes, summary = region_experiment()
    return {
        "synthetic_region_scenes.csv": scenes,
        "synthetic_region_summary.csv": summary,
        "synthetic_window_samples.csv": window_samples_table(),
        "synthetic_threshold_precision.csv": threshold_precision_table(),
        "synthetic_plane_fit.csv": plane_fit_table(),
        "synthetic_window_shift.csv": window_shift_table(),
        "synthetic_m1_spacing.csv": m1_spacing_table(),
        "synthetic_degenerate_phases.csv": degenerate_phase_table(),
    }


def write_csv(handle, header, rows):
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)


def new_file_mode(folder):
    """Permission bits of a file newly created in folder (0o666 less the umask on POSIX), read from a probe file."""
    for attempt in range(100):
        probe = folder / f".probe_{os.getpid()}_{attempt}"
        try:
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        os.close(fd)
        try:
            return stat.S_IMODE(os.stat(probe).st_mode)
        finally:
            os.remove(probe)
    raise OSError("no free name for a probe file")


def check_output(out_dir):
    """Before any computation: the output folder exists, tables/ is a writable folder and every output table is
    either absent or a writable regular file. Returns tables/ and the permission bits of a new file there."""
    if not out_dir.is_dir():
        raise OutputError(f"output folder not found: {out_dir}")
    tables = out_dir / "tables"
    try:
        tables.mkdir(exist_ok=True)
        mode = new_file_mode(tables)
    except OSError as exc:
        raise OutputError(f"output folder not writable: {tables} ({exc.strerror or exc})") from None
    for name in TABLE_NAMES:
        path = tables / name
        if os.path.lexists(path) and (path.is_symlink() or not path.is_file() or not os.access(path, os.W_OK)):
            raise OutputError(f"output not a writable regular file: tables/{name}")
    return tables, mode


def write_tables(tables_dir, tables, mode):
    """Write every table to a temporary file in tables/ with the permission bits of a new file (mkstemp would
    give 0600), then rename them all; on error remove the temporaries."""
    pending = []
    try:
        for name in TABLE_NAMES:
            fd, tmp = tempfile.mkstemp(dir=tables_dir, prefix=".tmp_", suffix=".csv")
            pending.append((tmp, tables_dir / name))
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                write_csv(handle, HEADERS[name], tables[name])
            os.chmod(tmp, mode)
        while pending:
            tmp, final = pending[0]
            os.replace(tmp, final)
            pending.pop(0)
    finally:
        for tmp, _ in pending:
            if os.path.exists(tmp):
                os.remove(tmp)


def build_parser():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=here,
                        help="existing folder where tables/ is written (default: this script's folder)")
    return parser


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    try:
        tables_dir, mode = check_output(args.out_dir)
        tables = build_tables()
        write_tables(tables_dir, tables, mode)
    except OutputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RoundingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001
        print(f"unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"tables: {len(TABLE_NAMES)}; wrote " + ", ".join(f"tables/{n}" for n in TABLE_NAMES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
