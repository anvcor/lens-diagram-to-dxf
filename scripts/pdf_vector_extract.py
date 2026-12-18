#!/usr/bin/env python3
"""General-purpose vector PDF optical cross-section extractor for lens-diagram-to-dxf.

Zero lens-specific hardcoding. Automatically detects the optical cross-section
diagram on a PDF page, recovers the exact symmetry axis from lens geometry
(eliminating decorative dashed-axis offsets), strips flat vertical mounting rims,
classifies glass elements / air gaps / cemented interfaces / STO / ASPH / ED /
cover glass (CG) / image plane (SI), fits exact spheres and even aspheres,
and exports:
  - <out>_exact.json   (complete surface & element metadata)
  - <out>_layout.seq   (CODE V .seq layout with BSC7_HOYA glass placeholders)
  - <out>_overlay.png  (high-resolution visual verification overlay)

Usage:
  python pdf_vector_extract.py input.pdf -o out_prefix [options]
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy import ndimage
import pymupdf
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Vector path sampling & geometric helpers
# ---------------------------------------------------------------------------

def _sample_cubic_bezier(p0, p1, p2, p3, step_pt=0.25, min_n=16, max_n=200):
    """Densely sample a cubic Bezier curve into line segments."""
    chord = (
        math.hypot(p1.x - p0.x, p1.y - p0.y)
        + math.hypot(p2.x - p1.x, p2.y - p1.y)
        + math.hypot(p3.x - p2.x, p3.y - p2.y)
    )
    n = max(min_n, min(max_n, int(math.ceil(chord / max(step_pt, 1e-3)))))
    t = np.linspace(0.0, 1.0, n + 1)
    mt = 1.0 - t
    x = (mt ** 3) * p0.x + 3.0 * (mt ** 2) * t * p1.x + 3.0 * mt * (t ** 2) * p2.x + (t ** 3) * p3.x
    y = (mt ** 3) * p0.y + 3.0 * (mt ** 2) * t * p1.y + 3.0 * mt * (t ** 2) * p2.y + (t ** 3) * p3.y
    segs = []
    for k in range(n):
        segs.append((float(x[k]), float(y[k]), float(x[k + 1]), float(y[k + 1])))
    return segs


def _drawing_to_segments(d, bezier_step_pt=0.25):
    """Expand a PyMuPDF drawing dict into a list of (x0, y0, x1, y1) segments."""
    segs = []
    for it in d.get("items", ()):
        kind = it[0]
        if kind == "l":
            p0, p1 = it[1], it[2]
            segs.append((float(p0.x), float(p0.y), float(p1.x), float(p1.y)))
        elif kind == "c":
            segs.extend(_sample_cubic_bezier(it[1], it[2], it[3], it[4], step_pt=bezier_step_pt))
        elif kind == "re":
            r = it[1]
            x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
            segs.extend([
                (x0, y0, x1, y0),
                (x1, y0, x1, y1),
                (x1, y1, x0, y1),
                (x0, y1, x0, y0),
            ])
        elif kind == "qu":
            q = it[1]
            pts = [q.ul, q.ur, q.lr, q.ll]
            for k in range(4):
                a, b = pts[k], pts[(k + 1) % 4]
                segs.append((float(a.x), float(a.y), float(b.x), float(b.y)))
    return segs


def _is_dashed(d):
    ds = d.get("dashes")
    if not ds:
        return False
    s = str(ds).strip()
    return s not in ("", "[] 0", "[]", "None")


def _rect_in_page(r, page_rect, pad=5.0):
    return (
        r.x1 >= page_rect.x0 - pad
        and r.x0 <= page_rect.x1 + pad
        and r.y1 >= page_rect.y0 - pad
        and r.y0 <= page_rect.y1 + pad
    )


def _is_diag_hatch_drawing(d):
    """Check if a single-segment line drawing is a candidate diagonal hatch line."""
    items = d.get("items", ())
    if len(items) != 1 or items[0][0] != "l":
        return False
    p0, p1 = items[0][1], items[0][2]
    dx = abs(p1.x - p0.x)
    dy = abs(p1.y - p0.y)
    if dx < 1.5 or dy < 1.5:
        return False
    ratio = dy / dx
    return 0.25 < ratio < 4.0


def _filter_parallel_hatches(cand_hatches):
    """Keep diagonal candidates that belong to a parallel hatch family (>= 3 parallel lines)
    or are clearly long isolated diagonals (length > 5 pt, near 45 deg)."""
    if not cand_hatches:
        return set()
    angles = []
    for idx, x0, y0, x1, y1 in cand_hatches:
        dx, dy = x1 - x0, y1 - y0
        if dx < 0:
            dx, dy = -dx, -dy
        ang = math.degrees(math.atan2(dy, dx))
        length = math.hypot(dx, dy)
        angles.append((idx, ang, length))

    confirmed = set()
    for i, (idx, ang, length) in enumerate(angles):
        peers = sum(1 for _, a2, _ in angles if abs(a2 - ang) < 4.0)
        if peers >= 3 or (length > 5.0 and 30.0 <= abs(ang) <= 60.0):
            confirmed.add(idx)
    return confirmed


# ---------------------------------------------------------------------------
# 2. Tangent-aware & path-aware curve chaining
# ---------------------------------------------------------------------------

def _chain_segments(seg_records, eps_v=0.008):
    """Chain non-horizontal segments into smooth individual surface curves.

    seg_records: list of (x0, y0, x1, y1, path_id)
    Handles:
      - Illustrator 1-segment-per-drawing exploded polylines (gap ~0.0003-0.002 pt)
      - Thin cement glue layers (~0.025 pt apart) without merging
      - Vertex-touching distinct surfaces (degree-4 tangent touch at r=0) via
        same-path priority AND non-crossing left-to-right branch pairing!
    Returns list of components, each a list of (x0, y0, x1, y1).
    """
    n = len(seg_records)
    if n == 0:
        return []

    # 1. Cluster endpoints into vertices within eps_v using spatial grid
    cell = max(eps_v * 2.5, 0.02)
    grid = defaultdict(list)
    v_parent = list(range(2 * n))

    def vfind(a):
        while v_parent[a] != a:
            v_parent[a] = v_parent[v_parent[a]]
            a = v_parent[a]
        return a

    def vunion(a, b):
        ra, rb = vfind(a), vfind(b)
        if ra != rb:
            v_parent[ra] = rb

    ep_xy = np.empty((2 * n, 2), dtype=np.float64)
    for i, (x0, y0, x1, y1, _pid) in enumerate(seg_records):
        ep_xy[2 * i] = (x0, y0)
        ep_xy[2 * i + 1] = (x1, y1)

    for k in range(2 * n):
        x, y = ep_xy[k]
        cx, cy = int(math.floor(x / cell)), int(math.floor(y / cell))
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                for other in grid[(cx + ddx, cy + ddy)]:
                    if other // 2 == k // 2:
                        continue
                    if math.hypot(x - ep_xy[other, 0], y - ep_xy[other, 1]) < eps_v:
                        vunion(k, other)
        grid[(cx, cy)].append(k)

    # Map vertex root -> incident half-edges (seg_idx, end_idx 0 or 1)
    v_inc = defaultdict(list)
    for k in range(2 * n):
        v_inc[vfind(k)].append((k // 2, k % 2))

    # 2. Build segment-level union-find using degree-aware pairing at each vertex
    s_parent = list(range(n))

    def sfind(a):
        while s_parent[a] != a:
            s_parent[a] = s_parent[s_parent[a]]
            a = s_parent[a]
        return a

    def sunion(a, b):
        ra, rb = sfind(a), sfind(b)
        if ra != rb:
            s_parent[ra] = rb

    def out_vec(seg_idx, end_idx):
        x0, y0, x1, y1, _ = seg_records[seg_idx]
        if end_idx == 0:
            dx, dy = x1 - x0, y1 - y0
        else:
            dx, dy = x0 - x1, y0 - y1
        L = math.hypot(dx, dy)
        if L < 1e-12:
            return (0.0, 0.0)
        return (dx / L, dy / L)

    for vroot, inc in v_inc.items():
        deg = len(inc)
        if deg < 2:
            continue
        if deg == 2:
            sunion(inc[0][0], inc[1][0])
            continue

        # Degree >= 3 junction!
        # Priority 1: pair segments belonging to the SAME multi-segment PDF path
        remaining = list(inc)
        by_pid = defaultdict(list)
        for item in remaining:
            pid = seg_records[item[0]][4]
            if pid >= 0:
                by_pid[pid].append(item)
        paired_flags = set()
        for pid, items in by_pid.items():
            if len(items) == 2:
                sunion(items[0][0], items[1][0])
                paired_flags.add(items[0])
                paired_flags.add(items[1])
        rem = [it for it in remaining if it not in paired_flags]

        # Priority 2: if exactly 4 remaining (or even count) with half going UP (uy < 0) and half DOWN (uy > 0),
        # use non-crossing left-to-right pairing (handles tangent-touching optical surfaces like THI=0!)
        if len(rem) >= 4 and len(rem) % 2 == 0:
            ups = []
            downs = []
            for it in rem:
                ux, uy = out_vec(it[0], it[1])
                if uy < -1e-4:
                    ups.append((ux / abs(uy), it))
                elif uy > 1e-4:
                    downs.append((ux / abs(uy), it))
            if len(ups) == len(downs) and len(ups) * 2 == len(rem):
                # Sort both up-branches and down-branches left-to-right by x/abs(dy)
                ups.sort(key=lambda t: t[0])
                downs.sort(key=lambda t: t[0])
                for (_, a), (_, b) in zip(ups, downs):
                    sunion(a[0], b[0])
                rem = []

        # Priority 3: greedy straight-through tangent pairing (most negative dot product)
        while len(rem) >= 2:
            best_dot = 2.0
            best_pair = None
            for i in range(len(rem)):
                ui = out_vec(rem[i][0], rem[i][1])
                for j in range(i + 1, len(rem)):
                    uj = out_vec(rem[j][0], rem[j][1])
                    dot = ui[0] * uj[0] + ui[1] * uj[1]
                    if dot < best_dot:
                        best_dot = dot
                        best_pair = (i, j)
            if best_pair is None or best_dot > -0.2:
                break
            i, j = best_pair
            sunion(rem[i][0], rem[j][0])
            rem.pop(j)
            rem.pop(i)

    comps = defaultdict(list)
    for i, (x0, y0, x1, y1, _pid) in enumerate(seg_records):
        comps[sfind(i)].append((x0, y0, x1, y1))
    return list(comps.values())


def _component_polyline(seg_list, dedup_tol=0.002):
    """Convert a list of segments into a sorted (by y ascending) deduplicated Nx2 point array."""
    pts = np.empty((2 * len(seg_list), 2), dtype=np.float64)
    for i, (x0, y0, x1, y1) in enumerate(seg_list):
        pts[2 * i] = (x0, y0)
        pts[2 * i + 1] = (x1, y1)
    pts = pts[np.argsort(pts[:, 1])]
    dedup = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > dedup_tol:
            dedup.append(p)
    return np.asarray(dedup, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Auto-detect lens cross-section diagram bbox on a PDF page
# ---------------------------------------------------------------------------

def _is_vertically_symmetric_curve(pts):
    """Check whether a curve polyline (sorted by y) is vertically symmetric about y_mid.
    Returns (is_sym, is_curved, y_mid, height, x_span)."""
    ymin, ymax = float(pts[0, 1]), float(pts[-1, 1])
    h = ymax - ymin
    if h < 10.0:
        return False, False, 0.5 * (ymin + ymax), h, 0.0
    x_span = float(np.ptp(pts[:, 0]))
    if h < 0.25 * x_span:
        return False, False, 0.5 * (ymin + ymax), h, x_span
    y_mid = 0.5 * (ymin + ymax)

    # Sample symmetric heights r in [0.1, 0.9] * h/2
    fracs = np.linspace(0.1, 0.9, 9)
    rs = fracs * (0.5 * h)
    x_up = np.interp(y_mid - rs, pts[:, 1], pts[:, 0])
    x_dn = np.interp(y_mid + rs, pts[:, 1], pts[:, 0])
    sym_err = float(np.max(np.abs(x_up - x_dn)))
    tol = max(1.0, 0.08 * x_span)
    if sym_err > tol:
        return False, False, y_mid, h, x_span

    # Curved if x deviates noticeably from a straight line connecting top & bottom
    x_mid = float(np.interp(y_mid, pts[:, 1], pts[:, 0]))
    x_end = 0.5 * (float(pts[0, 0]) + float(pts[-1, 0]))
    sag = abs(x_mid - x_end)
    # Also check deviation at mid-aperture (e.g. inflection aspheres)
    dev_max = float(np.max(np.abs(pts[:, 0] - x_end)))
    is_curved = (len(pts) >= 5) and (max(sag, dev_max) > 0.25)
    return True, is_curved, y_mid, h, x_span


def detect_diagram_bbox(page):
    """Auto-detect the lens cross-section diagram bounding box on a PyMuPDF page.

    Returns dict(rect=pymupdf.Rect, score=float, y_band=float, y_dashed=float|None,
                 n_curved=int, n_sym=int) or None if no lens diagram found.
    """
    pr = page.rect
    all_drw = page.get_drawings()
    if len(all_drw) < 4:
        return None

    # Filter out-of-page and page-border drawings
    drw = []
    for d in all_drw:
        r = d["rect"]
        if not _rect_in_page(r, pr, pad=5.0):
            continue
        if r.width > 0.85 * pr.width and r.height > 0.5 * pr.height:
            continue
        if r.width > 0.85 * pr.width and r.height < 2.0 and not _is_dashed(d):
            continue
        drw.append(d)

    # Identify dashed horizontal lines (possible optical axis)
    dashed_h_ys = []
    for d in drw:
        if _is_dashed(d) and d["rect"].height < 1.5 and d["rect"].width > 0.5:
            dashed_h_ys.append((float(d["rect"].y0), float(d["rect"].x0), float(d["rect"].x1)))

    # Identify candidate diagonal hatch drawings
    cand_h = []
    for idx, d in enumerate(drw):
        if d.get("color") is not None and _is_diag_hatch_drawing(d):
            p0, p1 = d["items"][0][1], d["items"][0][2]
            cand_h.append((idx, p0.x, p0.y, p1.x, p1.y))
    hatch_idx = _filter_parallel_hatches(cand_h)

    # Collect stroked non-horizontal segments (fallback to filled if no strokes)
    has_strokes = any(d.get("color") is not None for d in drw)
    seg_map = {}
    for idx, d in enumerate(drw):
        if idx in hatch_idx:
            continue
        if has_strokes and d.get("color") is None:
            continue
        if _is_dashed(d):
            continue
        segs = _drawing_to_segments(d, bezier_step_pt=0.6)
        pid = idx if len(segs) > 1 else -1
        for x0, y0, x1, y1 in segs:
            dy = abs(y1 - y0)
            dx = abs(x1 - x0)
            if dy < 0.02 or (dx > 0.2 and dy / max(dx, 1e-9) < 0.02):
                continue
            a = (round(x0, 3), round(y0, 3))
            b = (round(x1, 3), round(y1, 3))
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key not in seg_map:
                seg_map[key] = (x0, y0, x1, y1, pid)

    if not seg_map:
        return None

    comps = _chain_segments(list(seg_map.values()), eps_v=0.012)

    # Collect symmetric vertical/curved candidate surfaces
    sym_items = []
    for sl in comps:
        pts = _component_polyline(sl, dedup_tol=0.01)
        is_sym, is_curved, y_mid, h, x_span = _is_vertically_symmetric_curve(pts)
        if not is_sym:
            continue
        sym_items.append({
            "y_mid": y_mid,
            "x_min": float(pts[:, 0].min()),
            "x_max": float(pts[:, 0].max()),
            "y_min": float(pts[0, 1]),
            "y_max": float(pts[-1, 1]),
            "h": h,
            "is_curved": is_curved,
        })

    if len(sym_items) < 4:
        return None

    # Cluster sym_items by y_mid within +/- 3.0 pt
    ys_sorted = sorted(it["y_mid"] for it in sym_items)
    best_cluster = None
    best_score = -1.0

    tested_y = []
    for y_seed in ys_sorted:
        if tested_y and abs(y_seed - tested_y[-1]) < 1.0:
            continue
        tested_y.append(y_seed)
        band = [it for it in sym_items if abs(it["y_mid"] - y_seed) <= 3.0]
        if len(band) < 4:
            continue

        # Split band horizontally into x-clusters (allow BFL gap up to max(60pt, 0.55*max_h))
        band.sort(key=lambda it: 0.5 * (it["x_min"] + it["x_max"]))
        max_h_band = max(it["h"] for it in band)
        max_gap = max(65.0, 0.65 * max_h_band)
        x_clusters = [[band[0]]]
        for it in band[1:]:
            prev_xmax = max(c["x_max"] for c in x_clusters[-1])
            if it["x_min"] - prev_xmax > max_gap:
                x_clusters.append([it])
            else:
                x_clusters[-1].append(it)

        for cl in x_clusters:
            n_curved = sum(1 for it in cl if it["is_curved"])
            n_sym = len(cl)
            x0 = min(it["x_min"] for it in cl)
            x1 = max(it["x_max"] for it in cl)
            if n_curved < 2 or n_sym < 4 or (x1 - x0) < 25.0:
                continue
            y_med = float(np.median([it["y_mid"] for it in cl]))
            # Check for dashed axis near y_med overlapping [x0, x1]
            near_dashed = [
                dy for dy, dx0, dx1 in dashed_h_ys
                if abs(dy - y_med) < 3.5 and dx1 > x0 - 15.0 and dx0 < x1 + 15.0
            ]
            has_dashed = len(near_dashed) > 0
            score = 3.0 * n_curved + 1.0 * n_sym + (10.0 if has_dashed else 0.0)
            if score > best_score:
                best_score = score
                best_cluster = (cl, y_med, float(np.median(near_dashed)) if has_dashed else None, n_curved, n_sym)

    if best_cluster is None:
        return None

    cl, y_med, y_dashed, n_curved, n_sym = best_cluster
    x0 = min(it["x_min"] for it in cl)
    x1 = max(it["x_max"] for it in cl)
    y0 = min(it["y_min"] for it in cl)
    y1 = max(it["y_max"] for it in cl)
    pad = max(8.0, 0.08 * (y1 - y0))
    rect = pymupdf.Rect(
        max(pr.x0, x0 - pad),
        max(pr.y0, y0 - pad),
        min(pr.x1, x1 + pad),
        min(pr.y1, y1 + pad),
    )
    return {
        "rect": rect,
        "score": float(best_score),
        "y_band": y_med,
        "y_dashed": y_dashed,
        "n_curved": n_curved,
        "n_sym": n_sym,
    }


def select_page_and_bbox(doc, page_arg="auto", clip_override=None):
    """Select target page and lens diagram bounding box."""
    if page_arg is not None and str(page_arg).lower() != "auto":
        pno = int(page_arg)
        page = doc[pno]
        if clip_override is not None:
            return pno, page, pymupdf.Rect(*clip_override), None
        det = detect_diagram_bbox(page)
        if det is None:
            raise RuntimeError(f"No lens cross-section diagram detected on page {pno}. Try --clip x0,y0,x1,y1.")
        return pno, page, det["rect"], det

    # Auto mode: check page 0 first, then scan remaining pages if page 0 has no lens diagram
    for pno in range(len(doc)):
        page = doc[pno]
        if clip_override is not None:
            return pno, page, pymupdf.Rect(*clip_override), None
        det = detect_diagram_bbox(page)
        if det is not None:
            return pno, page, det["rect"], det
    raise RuntimeError("No lens cross-section diagram detected on any page of the PDF.")


# ---------------------------------------------------------------------------
# 4. Rim stripping & Exact Sphere / Even-Asphere Fitting
# ---------------------------------------------------------------------------

def strip_vertical_rim(z_pts, r_pts, scale_pt_per_mm=2.5):
    """Strip flat vertical mounting rim segments (constant-z outer shoulder) from a curved profile.

    Immune to sub-micron endpoint jitter on Illustrator-exported polylines AND safe on
    ultra-weakly curved surfaces (e.g. R = -2373 mm, edge |dz/dr| = 0.0084) because it
    verifies BOTH near-zero cumulative z-drift across the rim AND a genuine slope increase
    immediately inside the kink.

    Returns (z_opt, r_opt, r_clear_mm, has_rim_flat).
    """
    if len(r_pts) < 8 or float(np.ptp(z_pts)) < 0.005:
        r_max = float(np.max(np.abs(r_pts)))
        return z_pts, r_pts, r_max, False

    pos = np.where(r_pts >= -1e-6)[0]
    neg = np.where(r_pts <= 1e-6)[0]
    p_ord = pos[np.argsort(r_pts[pos])]
    n_ord = neg[np.argsort(-r_pts[neg])]  # ascending in |r|

    z_drift_tol = max(0.005, 0.012 / max(scale_pt_per_mm, 0.5))

    def find_clear_r(idx_ord):
        rr = np.abs(r_pts[idx_ord])
        zz = z_pts[idx_ord]
        n = len(rr)
        if n < 8:
            return float(rr[-1]), False

        z_end = float(zz[-1])
        r_end = float(rr[-1])
        k = n - 1
        while k > 4:
            dr_step = abs(float(rr[k] - rr[k - 1]))
            dz_step = abs(float(zz[k] - zz[k - 1]))
            cum_dz = abs(float(zz[k - 1]) - z_end)
            cum_dr = max(r_end - float(rr[k - 1]), 1e-9)
            # Stay on rim while point stays within z_drift_tol of z_end AND
            # either micro-step (jitter) or strictly flat vertical rim slope (< 0.005)
            if cum_dz < z_drift_tol and (dr_step < 0.01 or (dz_step / dr_step < 0.005 and cum_dz / cum_dr < 0.005)):
                k -= 1
            else:
                break

        rim_dr = r_end - float(rr[k])
        if k == n - 1 or rim_dr < 0.02:
            return r_end, False

        # Macroscopic rim slope over entire stripped shoulder
        rim_chord_slope = abs(float(zz[k]) - z_end) / max(rim_dr, 1e-9)

        # Macroscopic interior slope immediately inside kink k (skip micro-steps < 0.02 mm)
        j = k - 1
        while j > 1 and (float(rr[k]) - float(rr[j])) < 0.02:
            j -= 1
        dr_in = float(rr[k]) - float(rr[j])
        slope_in = abs(float(zz[k]) - float(zz[j])) / max(dr_in, 1e-9)

        # Confirm vertical rim if:
        #   (a) strictly flat (rim_chord_slope < 0.004) AND interior slope is clearly larger (> 2.5x and > 0.006), OR
        #   (b) clear kink (rim_chord_slope < 0.015 AND slope_in > max(0.015, 4.0 * rim_chord_slope))
        is_rim = (
            (rim_chord_slope < 0.004 and slope_in > max(0.006, 2.5 * rim_chord_slope))
            or (rim_chord_slope < 0.015 and slope_in > max(0.015, 4.0 * rim_chord_slope))
        )
        if not is_rim:
            return r_end, False
        return float(rr[k]), True

    r_cl_p, has_p = find_clear_r(p_ord)
    r_cl_n, has_n = find_clear_r(n_ord)
    has_flat = bool(has_p or has_n)
    if not has_flat:
        return z_pts, r_pts, float(np.max(np.abs(r_pts))), False

    r_cl = min(r_cl_p, r_cl_n)
    mask = np.abs(r_pts) <= r_cl - 1e-3
    if int(np.sum(mask)) < 10:
        mask = np.abs(r_pts) <= r_cl + 1e-4
    return z_pts[mask], r_pts[mask], r_cl, True


def fit_circle_vert(z, r):
    """Fit exact sphere sag z = z0 + c*r^2 / (1 + sqrt(1 - c^2*r^2))."""
    if float(np.ptp(z)) < 0.005:
        return float(np.median(z)), 0.0, 0.0, 0.0

    rmax = float(np.max(np.abs(r)))
    c_lim = 0.995 / max(rmax, 1e-3)

    # Candidate 1: parabolic initial guess
    A = np.column_stack([np.ones_like(r), 0.5 * r * r])
    p0, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
    inits = [(float(p0[0]), max(-c_lim, min(c_lim, float(p0[1]))))]

    # Candidate 2: algebraic circle fit initial guess (better for steep curves!)
    try:
        z_v0 = float(np.interp(0.0, r[np.argsort(r)], z[np.argsort(r)]))
        Ac = np.column_stack([2.0 * z, np.ones_like(z)])
        bc = z * z + r * r
        zc, _ = np.linalg.lstsq(Ac, bc, rcond=None)[0]
        if abs(zc - z_v0) > 1e-6:
            c_alg = 1.0 / (zc - z_v0)
            inits.append((z_v0, max(-c_lim, min(c_lim, float(c_alg)))))
    except Exception:
        pass

    def res(p):
        z0, c = p
        rad = 1.0 - (c * r) ** 2
        if np.any(rad <= 1e-9):
            return np.full_like(r, 1e6)
        return (z0 + c * r * r / (1.0 + np.sqrt(rad))) - z

    best_sol = None
    best_cost = 1e30
    for init in inits:
        sol = least_squares(
            res, init,
            bounds=([-1e5, -c_lim], [1e5, c_lim]),
            ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=2000,
        )
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_sol = sol

    z0, c = float(best_sol.x[0]), float(best_sol.x[1])
    rms = float(np.sqrt(np.mean(best_sol.fun ** 2)))
    rad_r = 0.0 if abs(c) < 1e-9 else 1.0 / c
    return z0, c, rad_r, rms


def fit_even_asph(z, r, order=4, allow_conic_fallback=True):
    """Fit even asphere z = z0 + c*r^2/(1+sqrt(1-(1+K)*c^2*r^2)) + sum A_{2k+2} r^{2k+2}.

    Defaults to K=0 (standard Hasselblad / CODE V layout convention).
    If K=0 fit has RMS > 1.5 um (e.g., hyperhemispheric conic asphere with |R| < rmax),
    tries freeing K in [-5, 5] and accepts K != 0 only if it reduces RMS by > 3x.
    Returns (z0, c, R, K, coeffs_list, rms).
    """
    if float(np.ptp(z)) < 0.005:
        return float(np.median(z)), 0.0, 0.0, 0.0, [0.0] * order, 0.0

    z0_s, c_s, _, _ = fit_circle_vert(z, r)
    rmax = float(np.max(np.abs(r)))
    u = r / max(rmax, 1e-3)
    c_lim = 0.995 / max(rmax, 1e-3)

    p_init = np.zeros(2 + order, dtype=np.float64)
    p_init[0] = z0_s
    p_init[1] = max(-c_lim, min(c_lim, c_s))
    lb = [-1e5, -c_lim] + [-1e4] * order
    ub = [1e5, c_lim] + [1e4] * order

    def res_k0(p):
        z0, c = p[0], p[1]
        rad = 1.0 - (c * r) ** 2
        if np.any(rad <= 1e-9):
            return np.full_like(r, 1e6)
        sag = z0 + c * r * r / (1.0 + np.sqrt(rad))
        for k in range(order):
            sag = sag + p[2 + k] * (u ** (2 * k + 4))
        return sag - z

    sol = least_squares(
        res_k0, p_init, bounds=(lb, ub),
        ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=4000,
    )
    z0, c = float(sol.x[0]), float(sol.x[1])
    K_best = 0.0
    coeffs = [float(sol.x[2 + k] / (rmax ** (2 * k + 4))) for k in range(order)]
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))

    # Fallback: free conic K if K=0 residual exceeds 1.5 um (e.g. steep conic meniscus!)
    if allow_conic_fallback and rms * 1e3 > 1.5:
        # Paraxial vertex curvature initial estimate from inner 40% of aperture
        inner = np.abs(r) <= 0.4 * rmax
        if np.sum(inner) >= 6:
            Ai = np.column_stack([np.ones(np.sum(inner)), 0.5 * r[inner] ** 2])
            pi, *_ = np.linalg.lstsq(Ai, z[inner], rcond=None)
            c_v_init = float(pi[1])
        else:
            c_v_init = c_s
        c_lim_k = 5.0 / max(rmax, 1e-3)
        p_k = np.zeros(3 + order, dtype=np.float64)
        p_k[0] = z0
        p_k[1] = max(-c_lim_k, min(c_lim_k, c_v_init))
        p_k[2] = -0.5 if abs(c_v_init * rmax) > 0.85 else 0.0
        lb_k = [-1e5, -c_lim_k, -5.0] + [-1e4] * order
        ub_k = [1e5, c_lim_k, 5.0] + [1e4] * order

        def res_k(p):
            z0k, ck, Kk = p[0], p[1], p[2]
            rad = 1.0 - (1.0 + Kk) * (ck * r) ** 2
            if np.any(rad <= 1e-6):
                return np.full_like(r, 1e6)
            sag = z0k + ck * r * r / (1.0 + np.sqrt(rad))
            for k in range(order):
                sag = sag + p[3 + k] * (u ** (2 * k + 4))
            return sag - z

        try:
            sol_k = least_squares(
                res_k, p_k, bounds=(lb_k, ub_k),
                ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=6000,
            )
            rms_k = float(np.sqrt(np.mean(sol_k.fun ** 2)))
            if rms_k < rms / 3.0:
                z0 = float(sol_k.x[0])
                c = float(sol_k.x[1])
                K_best = float(sol_k.x[2])
                coeffs = [float(sol_k.x[3 + k] / (rmax ** (2 * k + 4))) for k in range(order)]
                rms = rms_k
        except Exception:
            pass

    rad_r = 0.0 if abs(c) < 1e-9 else 1.0 / c
    return z0, c, rad_r, K_best, coeffs, rms


# ---------------------------------------------------------------------------
# 5. Color & Hatch Classification for ASPH / ED
# ---------------------------------------------------------------------------

def _classify_rgb(rgb):
    """Classify an RGB (0..1) fill color into (is_warm_asph, is_cool_ed)."""
    if rgb is None or len(rgb) < 3:
        return False, False
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    # Warm orange / amber / reddish / gold -> ASPH candidate
    is_warm = (r > 0.55) and ((r - b) > 0.22) and ((r - g) > -0.15)
    # Cool blue / cyan / teal / greenish -> ED glass
    is_cool = ((b - r) > 0.10 or (g - r) > 0.12) and (max(b, g) > 0.35) and not is_warm
    return is_warm, is_cool


def _polygon_axial_span(segs, y_val):
    """Intersect a closed polygon's segments with horizontal line y = y_val.
    Returns (x_min, x_max) or None."""
    xs = []
    for x0, y0, x1, y1 in segs:
        if (y0 <= y_val < y1) or (y1 <= y_val < y0):
            t = (y_val - y0) / (y1 - y0)
            xs.append(x0 + t * (x1 - x0))
    if len(xs) < 2:
        return None
    return float(min(xs)), float(max(xs))


def _point_in_element_interval(px, py, sf_pts, sb_pts, y_axis, margin_pt=0.3):
    """Check if (px, py) lies strictly between front surface sf_pts and back surface sb_pts."""
    y_min = max(float(sf_pts[0, 1]), float(sb_pts[0, 1])) + margin_pt
    y_max = min(float(sf_pts[-1, 1]), float(sb_pts[-1, 1])) - margin_pt
    if py < y_min or py > y_max:
        return False
    xf = float(np.interp(py, sf_pts[:, 1], sf_pts[:, 0]))
    xb = float(np.interp(py, sb_pts[:, 1], sb_pts[:, 0]))
    return (xf + margin_pt) < px < (xb - margin_pt)


def _detect_element_visual_tags(page, diag_rect, raw_surfs, glass_intervals, y_axis, y_dashed,
                                filled_elems, hatch_segs, clip_boxes):
    """Detect (cand_asph, is_ed) for each glass interval (i, i+1) combining:
      1. Vector fill colors
      2. Vector diagonal hatch segments inside element
      3. PDF tiling-pattern clip boxes matching element bbox
      4. Rendered 200-DPI eroded interior color & diagonal hatch stroke check
    """
    tags = {i: {"cand_asph": False, "is_ed": False} for i in glass_intervals}
    if not glass_intervals:
        return tags

    # 1. Vector fill colors matched to interval i
    for i, rgb in filled_elems.items():
        if i in tags:
            w, c = _classify_rgb(rgb)
            if w:
                tags[i]["cand_asph"] = True
            if c:
                tags[i]["is_ed"] = True

    # 2. Vector diagonal hatch segments inside element
    if hatch_segs:
        for i in glass_intervals:
            sf_pts = raw_surfs[i]["pts_pt"]
            sb_pts = raw_surfs[i + 1]["pts_pt"]
            cnt = 0
            for x0, y0, x1, y1 in hatch_segs:
                # Check midpoint AND quarter-points (handles clipped hatches extending outside)
                for frac in (0.25, 0.5, 0.75):
                    mx = x0 + frac * (x1 - x0)
                    my = y0 + frac * (y1 - y0)
                    if _point_in_element_interval(mx, my, sf_pts, sb_pts, y_axis, margin_pt=0.2):
                        cnt += 1
                        break
            if cnt >= 3:
                tags[i]["is_ed"] = True

    # 3. Rendered 200-DPI eroded interior pixel check (catches PDF tiling patterns,
    #    rasterized fills, gradient/pattern hatches, and any non-standard fills!)
    dpi = 200
    zoom = dpi / 72.0
    pix = page.get_pixmap(clip=diag_rect, dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    H, W = img.shape[:2]
    rgb_img = img[:, :, :3].astype(np.float32) / 255.0
    gray_img = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)

    # Compute background luminance from image border pixels
    border = np.concatenate([gray_img[0, :], gray_img[-1, :], gray_img[:, 0], gray_img[:, -1]])
    bg_luma = float(np.median(border))

    # Build optical axis exclusion row band (+/- 2.5 pt around Y_AXIS and Y_DASHED)
    axis_excl_px = max(4, int(math.ceil(2.5 * zoom)))
    ay_px = int(round((y_axis - diag_rect.y0) * zoom))
    yd_px = int(round((y_dashed - diag_rect.y0) * zoom)) if y_dashed is not None else ay_px

    for i in glass_intervals:
        sf = raw_surfs[i]
        sb = raw_surfs[i + 1]
        # Skip flat-flat cover glasses (don't misclassify thin CG plates)
        if sf.get("is_flat") and sb.get("is_flat"):
            continue
        sf_pts = sf["pts_pt"]
        sb_pts = sb["pts_pt"]

        # Polygon in pixel coords: sf top->bottom, then sb bottom->top
        poly_pt = np.vstack([sf_pts, sb_pts[::-1]])
        poly_px = [
            (float((p[0] - diag_rect.x0) * zoom), float((p[1] - diag_rect.y0) * zoom))
            for p in poly_pt
        ]
        mask_im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask_im).polygon(poly_px, fill=1)
        mask = np.asarray(mask_im, dtype=bool)

        # Erode inward by ~1.3 pt (at least 3 px) so outline strokes never bleed into interior
        erode_px = max(3, int(round(1.3 * zoom)))
        # For very thin elements, scale down erosion slightly if needed
        eroded = ndimage.binary_erosion(mask, iterations=erode_px)
        if int(eroded.sum()) < 40:
            eroded = ndimage.binary_erosion(mask, iterations=max(2, erode_px // 2))

        # Exclude horizontal bands around Y_AXIS and Y_DASHED
        r_lo1, r_hi1 = max(0, ay_px - axis_excl_px), min(H, ay_px + axis_excl_px + 1)
        r_lo2, r_hi2 = max(0, yd_px - axis_excl_px), min(H, yd_px + axis_excl_px + 1)
        eroded[r_lo1:r_hi1, :] = False
        eroded[r_lo2:r_hi2, :] = False

        n_px = int(eroded.sum())
        if n_px < 30:
            continue

        # Base color: use upper-quartile brightness pixels inside element (immune to dark hatch lines!)
        g_in = gray_img[eroded]
        l_hi = float(np.percentile(g_in, 75))
        bright_sel = g_in >= (l_hi - 15.0)
        rgb_in = rgb_img[eroded]
        base_rgb = np.median(rgb_in[bright_sel], axis=0) if np.any(bright_sel) else np.median(rgb_in, axis=0)
        w, c = _classify_rgb(base_rgb)
        if w:
            tags[i]["cand_asph"] = True
        if c:
            tags[i]["is_ed"] = True

        # Diagonal hatch detection on rendered interior pixels:
        # Compare dark pixels against element's own base brightness (works on white AND orange+hatched!)
        l_base = float(np.percentile(g_in, 85))
        dark_in = g_in < (l_base - 35.0)
        dark_frac = float(np.mean(dark_in))
        l_std = float(np.std(g_in))
        if 0.03 < dark_frac < 0.65 and l_std > 14.0:
            # Verify stripes are distributed vertically across multiple rows AND have diagonal gradients
            # (rejects vertical/horizontal artifacts where |gx| or |gy| vanishes!)
            dark_map = np.zeros((H, W), dtype=bool)
            dark_map[eroded] = dark_in
            rows_with_dark = int(np.sum(np.any(dark_map, axis=1)))
            elem_rows = int(np.sum(np.any(eroded, axis=1)))
            if elem_rows > 0 and (rows_with_dark / elem_rows) > 0.35:
                gx = np.abs(ndimage.sobel(gray_img, axis=1))
                gy = np.abs(ndimage.sobel(gray_img, axis=0))
                er_inner = ndimage.binary_erosion(eroded, iterations=1)
                if int(er_inner.sum()) >= 20:
                    mx = float(np.mean(gx[er_inner]))
                    my = float(np.mean(gy[er_inner]))
                    iso = min(mx, my) / max(mx, my, 1e-6)
                    if iso > 0.25 and min(mx, my) > 8.0:
                        tags[i]["is_ed"] = True

        # 4. Also check tight PDF clip-box match (Illustrator tiling patterns)
        if clip_boxes:
            ex0 = min(float(sf_pts[:, 0].min()), float(sb_pts[:, 0].min()))
            ex1 = max(float(sf_pts[:, 0].max()), float(sb_pts[:, 0].max()))
            ey0 = min(float(sf_pts[:, 1].min()), float(sb_pts[:, 1].min()))
            ey1 = max(float(sf_pts[:, 1].max()), float(sb_pts[:, 1].max()))
            e_area = max((ex1 - ex0) * (ey1 - ey0), 1e-6)
            for cr, has_pat_hatch in clip_boxes:
                if not has_pat_hatch:
                    continue
                ix0, iy0 = max(ex0, cr.x0), max(ey0, cr.y0)
                ix1, iy1 = min(ex1, cr.x1), min(ey1, cr.y1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    union = e_area + cr.width * cr.height - inter
                    if inter / max(union, 1e-6) > 0.65:
                        tags[i]["is_ed"] = True

    return tags


# ---------------------------------------------------------------------------
# 6. Core extraction pipeline
# ---------------------------------------------------------------------------

def _min_dist_point_to_polyline(px, py, pts):
    """Minimum Euclidean distance from (px, py) to polyline vertices (fast)."""
    d = np.hypot(pts[:, 0] - px, pts[:, 1] - py)
    return float(d.min())


def _closest_surface_to_point(raw_surfs, px, py, tol=0.08):
    """Find the single surface index whose polyline passes closest to (px, py) within tol.
    Handles both vertex closeness and vertical-segment crossings at y=py."""
    best_idx = None
    best_d = tol
    for idx_s, s in enumerate(raw_surfs):
        pts = s["pts_pt"]
        # Quick y-range reject
        if py < pts[0, 1] - tol or py > pts[-1, 1] + tol:
            continue
        # Vertex distance
        d_v = float(np.min(np.hypot(pts[:, 0] - px, pts[:, 1] - py)))
        d = d_v
        # Crossing at y = py (handles long vertical segments whose vertices are far in y!)
        if pts[0, 1] <= py <= pts[-1, 1]:
            x_at_y = float(np.interp(py, pts[:, 1], pts[:, 0]))
            d = min(d, abs(x_at_y - px))
        if d < best_d:
            best_d = d
            best_idx = idx_s
    return best_idx


def _detect_stop_pair(non_span_comps, y_axis, x_lens_min, x_lens_max):
    """Detect symmetric stop blades above & below Y_AXIS inside [x_lens_min, x_lens_max].
    Returns (x_sto_pt, sto_semi_pt, stop_parts_pts) or None."""
    top_cands = []
    bot_cands = []
    for pts in non_span_comps:
        xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        xc = 0.5 * (xmin + xmax)
        if xc < x_lens_min - 1.0 or xc > x_lens_max + 1.0:
            continue
        w = xmax - xmin
        h = ymax - ymin
        if h < 1.0:
            continue
        # Stop blade should be mostly vertical or narrow T/arrow blade
        if w > max(6.0, 1.5 * h):
            continue
        if ymax < y_axis - 0.5:
            # Top blade: inner tip is ymax
            top_cands.append((float(np.median(pts[:, 0])), y_axis - ymax, h, pts))
        elif ymin > y_axis + 0.5:
            # Bottom blade: inner tip is ymin
            bot_cands.append((float(np.median(pts[:, 0])), ymin - y_axis, h, pts))

    if not top_cands or not bot_cands:
        return None

    best_pair = None
    best_err = 1e9
    for xt, rt, ht, pt in top_cands:
        for xb, rb, hb, pb in bot_cands:
            dx = abs(xt - xb)
            dr = abs(rt - rb)
            dh = abs(ht - hb)
            if dx < 1.5 and dr < 1.5 and dh < max(1.5, 0.35 * max(ht, hb)):
                err = dx + dr + 0.2 * dh
                if err < best_err:
                    best_err = err
                    best_pair = (0.5 * (xt + xb), 0.5 * (rt + rb), [pt, pb])
    return best_pair


def extract_pdf_lens(
    pdf_path,
    page_arg="auto",
    clip_override=None,
    scale_override=None,
    oal_mm=None,
    max_dia_mm=None,
    cg_pattern=None,
    asph_thresh_um=2.5,
    asph_cand_thresh_um=1.0,
    fno=2.0,
    ymax=None,
    title=None,
    quiet=False,
):
    """Extract exact vector optical geometry from a PDF datasheet.

    Returns result dict suitable for JSON serialization, SEQ generation, and overlay plotting.
    """
    t0 = time.perf_counter()
    doc = pymupdf.open(pdf_path)
    pno, page, diag_rect, det_info = select_page_and_bbox(doc, page_arg=page_arg, clip_override=clip_override)

    # Extract drawings inside diag_rect
    all_drw = page.get_drawings()
    drw = [
        d for d in all_drw
        if d["rect"].x1 >= diag_rect.x0 - 1.0
        and d["rect"].x0 <= diag_rect.x1 + 1.0
        and d["rect"].y1 >= diag_rect.y0 - 1.0
        and d["rect"].y0 <= diag_rect.y1 + 1.0
        and not (d["rect"].width > 0.9 * page.rect.width and d["rect"].height > 0.4 * page.rect.height)
    ]

    # Collect extended clip boxes (for Illustrator PDF tiling-pattern ED hatching)
    clip_boxes = []
    try:
        edrw = page.get_drawings(extended=True)
        for idx_e, d in enumerate(edrw):
            if d.get("type") == "clip":
                cr = d.get("scissor")
                if cr is None:
                    continue
                if (cr.x0 >= diag_rect.x0 - 2 and cr.x1 <= diag_rect.x1 + 2
                        and cr.y0 >= diag_rect.y0 - 2 and cr.y1 <= diag_rect.y1 + 2
                        and cr.width < 0.5 * diag_rect.width and cr.height > 10.0):
                    # Check if followed by diagonal lines or nested tiling clip
                    has_pat = False
                    lvl = d.get("level", 0)
                    for nxt in edrw[idx_e + 1 : idx_e + 40]:
                        if nxt.get("level", 0) < lvl:
                            break
                        if nxt.get("type") == "clip" and nxt.get("level", 0) > lvl:
                            has_pat = True
                            break
                        if nxt.get("type") == "s" and _is_diag_hatch_drawing(nxt):
                            has_pat = True
                            break
                    clip_boxes.append((cr, has_pat))
    except Exception:
        pass

    # Detect dashed optical axis y-coordinate (for reporting & filtering)
    dashed_ys = []
    for d in drw:
        if _is_dashed(d) and d["rect"].height < 1.5 and d["rect"].width > 0.5:
            dashed_ys.append(float(0.5 * (d["rect"].y0 + d["rect"].y1)))
    y_dashed = float(np.median(dashed_ys)) if dashed_ys else (det_info["y_dashed"] if det_info else None)
    y_band = det_info["y_band"] if det_info else (y_dashed if y_dashed is not None else 0.5 * (diag_rect.y0 + diag_rect.y1))

    # Identify diagonal hatch drawings
    cand_h = []
    for idx, d in enumerate(drw):
        if d.get("color") is not None and _is_diag_hatch_drawing(d):
            p0, p1 = d["items"][0][1], d["items"][0][2]
            cand_h.append((idx, float(p0.x), float(p0.y), float(p1.x), float(p1.y)))
    hatch_idx = _filter_parallel_hatches(cand_h)
    hatch_segs = [(x0, y0, x1, y1) for idx, x0, y0, x1, y1 in cand_h if idx in hatch_idx]

    # Separate filled paths (for element color & fill-polygon glass connectivity)
    filled_paths = []
    for d in drw:
        fcol = d.get("fill")
        if fcol is None:
            continue
        r = d["rect"]
        # Skip background rectangles covering most of diagram
        if r.width > 0.75 * diag_rect.width and r.height > 0.75 * diag_rect.height:
            continue
        if r.height < 6.0 or r.width < 0.008:
            continue
        if r.y0 < y_band - 1.5 and r.y1 > y_band + 1.5:
            segs_f = _drawing_to_segments(d, bezier_step_pt=0.35)
            filled_paths.append((fcol, r, segs_f))

    # Collect structural segments (prefer stroked paths; fallback to filled if stroke-free PDF)
    has_strokes = any(d.get("color") is not None and not _is_dashed(d) for d in drw)
    horiz_map = {}
    nonh_map = {}
    seen_multipaths = set()
    for idx, d in enumerate(drw):
        if idx in hatch_idx:
            continue
        if _is_dashed(d):
            continue
        if has_strokes and d.get("color") is None:
            continue
        # Skip huge background box strokes if any
        r = d["rect"]
        if r.width > 0.92 * diag_rect.width and r.height > 0.92 * diag_rect.height and len(d.get("items", ())) <= 4:
            continue
        segs = _drawing_to_segments(d, bezier_step_pt=0.25)
        if not segs:
            continue
        pid = idx if len(segs) > 1 else -1
        # Deduplicate identically repeated multi-segment paths (e.g. double-stroked exports),
        # while allowing two DISTINCT multi-segment paths (e.g. THI=0 tangent surfaces) to share a vertex segment!
        if pid >= 0:
            s0, sm, s1 = segs[0], segs[len(segs) // 2], segs[-1]
            p_sig = (
                len(segs),
                round(r.x0, 3), round(r.y0, 3), round(r.x1, 3), round(r.y1, 3),
                round(s0[0], 3), round(s0[1], 3),
                round(sm[0], 3), round(sm[1], 3),
                round(s1[2], 3), round(s1[3], 3),
            )
            if p_sig in seen_multipaths:
                continue
            seen_multipaths.add(p_sig)
        for x0, y0, x1, y1 in segs:
            a = (round(x0, 4), round(y0, 4))
            b = (round(x1, 4), round(y1, 4))
            if a == b:
                continue
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            ym = 0.5 * (y0 + y1)
            # Filter horizontal optical axis lines
            if dy < 0.02 and (abs(ym - y_band) < 2.0 or (y_dashed is not None and abs(ym - y_dashed) < 1.0)):
                continue
            ekey = (a, b) if a < b else (b, a)
            # Horizontal or slightly beveled rim (< ~7 deg off horizontal; real optical curves have |dy/dx| > 0.5)
            if dy < 0.02 or (dx > 0.15 and dy / max(dx, 1e-9) < 0.12):
                if ekey not in horiz_map:
                    horiz_map[ekey] = (min(x0, x1), max(x0, x1), ym)
            else:
                nkey = (pid, ekey) if pid >= 0 else (-1, ekey)
                if nkey not in nonh_map:
                    nonh_map[nkey] = (x0, y0, x1, y1, pid)

    horiz_segs = list(horiz_map.values())
    nonh_records = list(nonh_map.values())

    # Chain non-horizontal segments into smooth optical surfaces & stop parts
    comps = _chain_segments(nonh_records, eps_v=0.008)

    raw_surfs = []
    non_span = []
    for sl in comps:
        pts = _component_polyline(sl, dedup_tol=0.005)
        ymin, ymax_p = float(pts[0, 1]), float(pts[-1, 1])
        h = ymax_p - ymin
        ymid = 0.5 * (ymin + ymax_p)
        if ymin < y_band - 2.0 and ymax_p > y_band + 2.0 and abs(ymid - y_band) < max(3.5, 0.2 * h):
            x_span = float(np.ptp(pts[:, 0]))
            raw_surfs.append({
                "pts_pt": pts,
                "ymin_pt": ymin,
                "ymax_pt": ymax_p,
                "ymid_pt": ymid,
                "semi_mech_pt": 0.5 * h,
                "x_span_pt": x_span,
                "is_flat": x_span < 0.05,
            })
        else:
            non_span.append(pts)

    if len(raw_surfs) < 2:
        raise RuntimeError(f"Only {len(raw_surfs)} full-spanning optical surfaces found in diagram bbox.")

    # Exact symmetry axis Y_AXIS from median of lens surface midpoints!
    y_axis = float(np.median([s["ymid_pt"] for s in raw_surfs]))

    # Compute vertex x at Y_AXIS and sort surfaces left-to-right (with tie-breaker for THI=0 touching surfaces!)
    for s in raw_surfs:
        pts = s["pts_pt"]
        s["x_vert_pt"] = float(np.interp(y_axis, pts[:, 1], pts[:, 0]))
        s["semi_mech_pt"] = 0.5 * ((y_axis - s["ymin_pt"]) + (s["ymax_pt"] - y_axis))
        # Mid-height x for deterministic tie-breaking when two surfaces touch at r=0 (THI=0)
        r_probe = 0.5 * s["semi_mech_pt"]
        x_u = float(np.interp(y_axis - r_probe, pts[:, 1], pts[:, 0]))
        x_d = float(np.interp(y_axis + r_probe, pts[:, 1], pts[:, 0]))
        s["x_mid_pt"] = 0.5 * (x_u + x_d)

    # Sort with exact tie-breaking
    raw_surfs.sort(key=lambda s: (round(s["x_vert_pt"], 2), s["x_mid_pt"]))
    # Refine adjacent swap if two surfaces are nearly tangent at vertex (|dx_vert| < 0.02 pt)
    for _ in range(len(raw_surfs)):
        swapped = False
        for k in range(len(raw_surfs) - 1):
            a, b = raw_surfs[k], raw_surfs[k + 1]
            if abs(a["x_vert_pt"] - b["x_vert_pt"]) < 0.02:
                r_p = 0.5 * min(a["semi_mech_pt"], b["semi_mech_pt"])
                xa = 0.5 * (
                    float(np.interp(y_axis - r_p, a["pts_pt"][:, 1], a["pts_pt"][:, 0]))
                    + float(np.interp(y_axis + r_p, a["pts_pt"][:, 1], a["pts_pt"][:, 0]))
                )
                xb = 0.5 * (
                    float(np.interp(y_axis - r_p, b["pts_pt"][:, 1], b["pts_pt"][:, 0]))
                    + float(np.interp(y_axis + r_p, b["pts_pt"][:, 1], b["pts_pt"][:, 0]))
                )
                if xa > xb + 1e-4:
                    raw_surfs[k], raw_surfs[k + 1] = b, a
                    swapped = True
        if not swapped:
            break

    # Detect STOP blades
    x_lens_min = raw_surfs[0]["x_vert_pt"]
    x_lens_max = raw_surfs[-1]["x_vert_pt"]
    stop_det = _detect_stop_pair(non_span, y_axis, x_lens_min, x_lens_max)
    x_sto_pt = None
    sto_semi_pt = None
    if stop_det is not None:
        x_sto_pt, sto_semi_pt, _stop_parts = stop_det
        # Refine sto_semi_pt with horizontal T-bar ticks if present at x_sto_pt
        sto_h_ys = []
        clean_horiz = []
        for xa, xb, yh in horiz_segs:
            xm = 0.5 * (xa + xb)
            if abs(xm - x_sto_pt) < 3.0 and abs(abs(yh - y_axis) - sto_semi_pt) < 1.5 and (xb - xa) < 8.0:
                sto_h_ys.append(abs(yh - y_axis))
            else:
                clean_horiz.append((xa, xb, yh))
        horiz_segs = clean_horiz
        if len(sto_h_ys) >= 2:
            sto_semi_pt = float(np.mean(sorted(sto_h_ys)[:2]))

    # ------------------------------------------------------------------
    # Auto-detect GLASS intervals, CEMENTED interfaces, CG, SI
    # ------------------------------------------------------------------
    n_raw = len(raw_surfs)
    top_conn = set()
    bot_conn = set()

    # Check A: Symmetric horizontal rim segment connectivity
    # Match left endpoint (xa, yh) and right endpoint (xb, yh) to their single closest surfaces
    # within tight vector tolerance (0.08 pt), plus any surface strictly crossing inside (xa, xb).
    for xa, xb, yh in horiz_segs:
        if xb - xa < 0.008:
            continue
        il = _closest_surface_to_point(raw_surfs, xa, yh, tol=0.08)
        ir = _closest_surface_to_point(raw_surfs, xb, yh, tol=0.08)
        if il is None or ir is None or ir <= il:
            continue
        chain_idx = [il]
        for k in range(il + 1, ir):
            pts = raw_surfs[k]["pts_pt"]
            if pts[0, 1] - 0.08 <= yh <= pts[-1, 1] + 0.08:
                xk = float(np.interp(yh, pts[:, 1], pts[:, 0]))
                if xa + 0.005 < xk < xb - 0.005:
                    chain_idx.append(k)
        chain_idx.append(ir)
        for m in range(len(chain_idx) - 1):
            i1, i2 = chain_idx[m], chain_idx[m + 1]
            if i2 == i1 + 1:
                if yh < y_axis:
                    top_conn.add(i1)
                else:
                    bot_conn.add(i1)

    glass_from_rim = top_conn & bot_conn

    # Check B: Filled element polygons (matched across 3 heights to disambiguate THI=0 vertex touches!)
    glass_from_fill = set()
    filled_elems = {}
    for fcol, rect, segs_f in filled_paths:
        h_p = 0.5 * (rect.y1 - rect.y0)
        y_probes = [y_axis, y_axis - 0.35 * h_p, y_axis + 0.35 * h_p]
        spans = []
        for yp in y_probes:
            sp = _polygon_axial_span(segs_f, yp)
            if sp is not None and sp[1] - sp[0] >= 0.008:
                spans.append((yp, sp[0], sp[1]))
        if not spans:
            continue
        # Score each surface by mean |x_surf(yp) - xl| and |x_surf(yp) - xr| across valid probe heights
        err_l = np.full(n_raw, 1e9, dtype=np.float64)
        err_r = np.full(n_raw, 1e9, dtype=np.float64)
        for idx_s, s in enumerate(raw_surfs):
            pts = s["pts_pt"]
            dl_list, dr_list = [], []
            for yp, xl, xr in spans:
                if pts[0, 1] - 0.5 <= yp <= pts[-1, 1] + 0.5:
                    xs_y = float(np.interp(yp, pts[:, 1], pts[:, 0]))
                    dl_list.append(abs(xs_y - xl))
                    dr_list.append(abs(xs_y - xr))
            if len(dl_list) == len(spans):
                err_l[idx_s] = float(np.mean(dl_list))
                err_r[idx_s] = float(np.mean(dr_list))
        il = int(np.argmin(err_l))
        ir = int(np.argmin(err_r))
        w_span = float(np.mean([xr - xl for _, xl, xr in spans]))
        tol_m = max(0.8, 0.35 * w_span)
        if err_l[il] < tol_m and err_r[ir] < tol_m and ir > il:
            for k in range(il, ir):
                glass_from_fill.add(k)
                # Prefer more saturated fill color if multiple overlays exist
                if k not in filled_elems or _classify_rgb(fcol) != (False, False):
                    filled_elems[k] = fcol

    glass_intervals = sorted(glass_from_rim | glass_from_fill)
    glass_set = set(glass_intervals)

    # Collapse duplicate coincident cemented surfaces (two separate elements drawn with gap < 0.015 pt
    # and identical curvature, NOT separated by a glass/glue fill)
    # Only runs if an air interval has ~0 gap AND identical curves
    merge_drop = set()
    for i in range(1, n_raw - 1):
        if (i - 1) in glass_set and i not in glass_set and (i + 1) in glass_set:
            sa, sb = raw_surfs[i], raw_surfs[i + 1]
            if abs(sa["x_vert_pt"] - sb["x_vert_pt"]) < 0.015 and abs(sa["semi_mech_pt"] - sb["semi_mech_pt"]) < 0.5:
                r_probe = np.linspace(-0.8, 0.8, 9) * min(sa["semi_mech_pt"], sb["semi_mech_pt"])
                xa = np.interp(y_axis + r_probe, sa["pts_pt"][:, 1], sa["pts_pt"][:, 0])
                xb = np.interp(y_axis + r_probe, sb["pts_pt"][:, 1], sb["pts_pt"][:, 0])
                if float(np.max(np.abs(xa - xb))) < 0.03:
                    merge_drop.add(i + 1)

    if merge_drop:
        new_surfs = []
        old_to_new = {}
        for idx_s, s in enumerate(raw_surfs):
            if idx_s in merge_drop:
                old_to_new[idx_s] = len(new_surfs) - 1
            else:
                old_to_new[idx_s] = len(new_surfs)
                new_surfs.append(s)
        new_glass = set()
        new_filled = {}
        for k in glass_set:
            nk = old_to_new[k]
            if nk < len(new_surfs) - 1:
                new_glass.add(nk)
                if k in filled_elems:
                    new_filled[nk] = filled_elems[k]
        raw_surfs = new_surfs
        n_raw = len(raw_surfs)
        glass_set = new_glass
        glass_intervals = sorted(glass_set)
        filled_elems = new_filled

    # Detect SI (rightmost flat surface preceded by air)
    has_si = bool(raw_surfs[-1]["is_flat"] and (n_raw - 2) not in glass_set)

    # Detect rear flat Cover Glass plates (CG) walking backward before SI
    cg_intervals = []
    scan_idx = n_raw - 2 if has_si else n_raw - 1
    while scan_idx >= 1:
        # Look for flat-flat glass interval (k, k+1) immediately before scan_idx (across air)
        if (scan_idx - 1) in glass_set:
            k = scan_idx - 1
            # Must be flat on both front & back, and NOT cemented to a curved lens element
            if (raw_surfs[k]["is_flat"] and raw_surfs[k + 1]["is_flat"]
                    and (k - 1) not in glass_set and (k + 1) not in glass_set):
                cg_intervals.append(k)
                scan_idx = k - 1
                continue
        break
    cg_intervals.reverse()
    cg_set = set(cg_intervals)

    # Label elements L1..Lm and CG1..CGc
    elem_name = {}
    l_cnt = 0
    for k in glass_intervals:
        if k in cg_set:
            continue
        l_cnt += 1
        elem_name[k] = f"L{l_cnt}"
    for c_i, k in enumerate(cg_intervals, 1):
        elem_name[k] = f"CG{c_i}"

    # Detect ASPH candidate & ED tags for each glass element
    vis_tags = _detect_element_visual_tags(
        page, diag_rect, raw_surfs, glass_intervals, y_axis, y_dashed,
        filled_elems, hatch_segs, clip_boxes,
    )

    # ------------------------------------------------------------------
    # Scale calibration (pt/mm)
    # ------------------------------------------------------------------
    scale = None
    scale_source = None
    if scale_override is not None:
        scale = float(scale_override)
        scale_source = "cli_scale"
    elif oal_mm is not None:
        span_pt = raw_surfs[-1]["x_vert_pt"] - raw_surfs[0]["x_vert_pt"]
        scale = float(span_pt / float(oal_mm))
        scale_source = "cli_oal"
    elif max_dia_mm is not None:
        lens_surfs_idx = [
            i for i in range(n_raw)
            if not (has_si and i == n_raw - 1)
            and i not in cg_set and (i - 1) not in cg_set
        ]
        max_dia_pt = max(2.0 * raw_surfs[i]["semi_mech_pt"] for i in lens_surfs_idx)
        scale = float(max_dia_pt / float(max_dia_mm))
        scale_source = "cli_max_dia"
    else:
        # Try explicit --cg-pattern or auto-detect standard 2-plate Hasselblad/mirrorless CG [0.8, 1.0, 1.0, 1.0]
        pat = None
        auto_cg = False
        if cg_pattern is not None:
            pat = np.array([float(x.strip()) for x in str(cg_pattern).split(",") if x.strip()], dtype=np.float64)
        elif has_si and len(cg_intervals) >= 2:
            pat = np.array([0.8, 1.0, 1.0, 1.0], dtype=np.float64)
            auto_cg = True

        if pat is not None and len(pat) >= 1 and n_raw >= len(pat) + 1:
            # Match the last (len(pat)+1) flat surfaces ending at SI
            k_start = n_raw - (len(pat) + 1)
            if all(raw_surfs[k]["is_flat"] for k in range(k_start, n_raw)):
                x_cg = np.array([raw_surfs[k]["x_vert_pt"] for k in range(k_start, n_raw)], dtype=np.float64)
                d_cg_pt = np.diff(x_cg)
                cand_scale = float(np.sum(d_cg_pt) / np.sum(pat))
                max_rel = float(np.max(np.abs(d_cg_pt / cand_scale - pat) / np.maximum(pat, 1e-6)))
                if (not auto_cg) or (max_rel < 0.025):
                    scale = cand_scale
                    scale_source = (
                        f"{'auto' if auto_cg else 'cli'}_cg_pattern"
                        f"(max_err={float(np.max(np.abs(d_cg_pt/scale - pat)))*1e3:.3f}um)"
                    )

    if scale is None:
        scale = 1.0
        scale_source = "uncalibrated_pt"
        if not quiet:
            print("[WARN] No scale reference matched; outputting coordinates in raw PDF points (scale=1.0).")

    # ------------------------------------------------------------------
    # Fit all surfaces (with 1-pass OAL scale refinement when --oal given)
    # ------------------------------------------------------------------
    def _fit_all(cur_scale):
        x0_pt = raw_surfs[0]["x_vert_pt"]

        # Determine STO insertion slot (between surface k and k+1 in air gap, or by x_sto_pt)
        sto_after_raw = None
        if x_sto_pt is not None:
            # Find the air interval bracketing x_sto_pt; fallback to x_vert_pt order
            for k in range(n_raw - 1):
                if raw_surfs[k]["x_vert_pt"] <= x_sto_pt <= raw_surfs[k + 1]["x_vert_pt"]:
                    sto_after_raw = k
                    break
            if sto_after_raw is None:
                # Place by nearest vertex order
                sto_after_raw = max(0, int(np.searchsorted([s["x_vert_pt"] for s in raw_surfs], x_sto_pt)) - 1)
            # If x_sto_pt fell numerically inside a curved lens's vertex x-range (e.g. tucked inside concave meniscus),
            # snap to the nearest adjacent AIR interval!
            if sto_after_raw in glass_set:
                best_air = None
                best_d = 1e9
                for k in range(n_raw - 1):
                    if k not in glass_set:
                        mid_k = 0.5 * (raw_surfs[k]["x_vert_pt"] + raw_surfs[k + 1]["x_vert_pt"])
                        d_k = abs(mid_k - x_sto_pt)
                        if d_k < best_d:
                            best_d = d_k
                            best_air = k
                if best_air is not None:
                    sto_after_raw = best_air

        ordered = []
        for idx_s in range(n_raw):
            ordered.append(("SURF", idx_s))
            if sto_after_raw is not None and idx_s == sto_after_raw:
                ordered.append(("STO", -1))

        fitted = []
        for s_num, (kind, ridx) in enumerate(ordered, 1):
            if kind == "STO":
                z_mm = (x_sto_pt - x0_pt) / cur_scale
                s_mm = sto_semi_pt / cur_scale
                fitted.append({
                    "surf": s_num, "raw_idx": None, "elem": "STO", "glass": "",
                    "is_stop": True, "is_cg": False, "is_si": False,
                    "is_asph": False, "cand_asph": False, "is_ed": False, "is_cem": False,
                    "has_rim_flat": False,
                    "z_mm": z_mm, "thi_mm": 0.0, "cir_mm": s_mm, "mech_mm": s_mm,
                    "R_mm": 0.0, "c_mm": 0.0, "K": 0.0, "R_sph_mm": 0.0,
                    "asph": [0.0, 0.0, 0.0, 0.0],
                    "sph_rms_um": 0.0, "asph_rms_um": 0.0,
                    "tags": ["STO"],
                })
                continue

            rs = raw_surfs[ridx]
            is_si = bool(has_si and ridx == n_raw - 1)
            is_cg_front = ridx in cg_set
            is_cg_back = (ridx - 1) in cg_set
            is_cg = bool(is_cg_front or is_cg_back)
            has_gl = ridx in glass_set
            is_cem = bool(ridx >= 1 and (ridx - 1) in glass_set and ridx in glass_set)
            elem = "SI" if is_si else elem_name.get(ridx, "")
            gl = "BSC7_HOYA" if has_gl else ""

            # Element-level visual tags (cand_asph applies to BOTH front and back of an ASPH element;
            # is_ed applies to the glass surface starting the ED element!)
            cand_asph = bool(
                (ridx in vis_tags and vis_tags[ridx]["cand_asph"])
                or ((ridx - 1) in vis_tags and vis_tags[ridx - 1]["cand_asph"])
            )
            is_ed = bool(ridx in vis_tags and vis_tags[ridx]["is_ed"])

            pts = rs["pts_pt"]
            z_pts = (pts[:, 0] - x0_pt) / cur_scale
            r_pts = (y_axis - pts[:, 1]) / cur_scale  # +r UP
            mech_mm = rs["semi_mech_pt"] / cur_scale

            if is_si or is_cg or rs["is_flat"]:
                z_v = float(np.median(z_pts))
                tags_list = []
                if is_si:
                    tags_list.append("SI")
                elif is_cg_front:
                    tags_list.append("CG")
                if is_ed:
                    tags_list.append("ED")
                if is_cem:
                    tags_list.append("CEM")
                fitted.append({
                    "surf": s_num, "raw_idx": ridx, "elem": elem, "glass": gl,
                    "is_stop": False, "is_cg": is_cg, "is_si": is_si,
                    "is_asph": False, "cand_asph": False, "is_ed": is_ed, "is_cem": is_cem,
                    "has_rim_flat": False,
                    "z_mm": z_v, "thi_mm": 0.0, "cir_mm": mech_mm, "mech_mm": mech_mm,
                    "R_mm": 0.0, "c_mm": 0.0, "K": 0.0, "R_sph_mm": 0.0,
                    "asph": [0.0, 0.0, 0.0, 0.0],
                    "sph_rms_um": 0.0, "asph_rms_um": 0.0,
                    "tags": tags_list,
                })
                continue

            z_opt, r_opt, cir_mm, has_flat = strip_vertical_rim(z_pts, r_pts, scale_pt_per_mm=cur_scale)
            z0_s, c_s, R_s, rms_s = fit_circle_vert(z_opt, r_opt)
            z0_a, c_a, R_a, K_a, coeffs_a, rms_a = fit_even_asph(z_opt, r_opt, order=4)
            sph_rms_um = rms_s * 1e3
            asph_rms_um = rms_a * 1e3

            use_asph = bool(
                (cand_asph and sph_rms_um > asph_cand_thresh_um)
                or (sph_rms_um > asph_thresh_um and asph_rms_um < 0.35 * sph_rms_um)
            )
            tags_list = []
            if is_ed:
                tags_list.append("ED")
            if is_cem:
                tags_list.append("CEM")
            if use_asph:
                tags_list.append("ASPH_SURF")
            elif cand_asph:
                tags_list.append("ASPH_ELEM_SPH_SIDE")

            fitted.append({
                "surf": s_num, "raw_idx": ridx, "elem": elem, "glass": gl,
                "is_stop": False, "is_cg": False, "is_si": False,
                "is_asph": use_asph, "cand_asph": cand_asph, "is_ed": is_ed, "is_cem": is_cem,
                "has_rim_flat": has_flat,
                "z_mm": z0_a if use_asph else z0_s,
                "thi_mm": 0.0,
                "cir_mm": cir_mm,
                "mech_mm": mech_mm,
                "R_mm": R_a if use_asph else R_s,
                "c_mm": c_a if use_asph else c_s,
                "K": K_a if use_asph else 0.0,
                "R_sph_mm": R_s,
                "asph": coeffs_a if use_asph else [0.0, 0.0, 0.0, 0.0],
                "sph_rms_um": sph_rms_um,
                "asph_rms_um": asph_rms_um,
                "tags": tags_list,
            })

        # Re-zero z_mm strictly at S1 fitted vertex and compute THI
        z_s1 = fitted[0]["z_mm"]
        for s in fitted:
            s["z_mm"] = s["z_mm"] - z_s1
        for k in range(len(fitted) - 1):
            fitted[k]["thi_mm"] = fitted[k + 1]["z_mm"] - fitted[k]["z_mm"]
        fitted[-1]["thi_mm"] = 0.0
        return fitted, x0_pt + z_s1 * cur_scale

    fitted, x0_s1_pt = _fit_all(scale)

    # Pass-2 exact OAL scale refinement (eliminates polyline vertex interpolation bias at S1)
    if oal_mm is not None and len(fitted) >= 2:
        oal_cur = fitted[-1]["z_mm"] - fitted[0]["z_mm"]
        if oal_cur > 1e-6 and abs(oal_cur - float(oal_mm)) / float(oal_mm) > 1e-7:
            scale = scale * (oal_cur / float(oal_mm))
            fitted, x0_s1_pt = _fit_all(scale)

    # Summary statistics
    oal_s1_si = float(fitted[-1]["z_mm"] - fitted[0]["z_mm"])
    n_elements = sum(1 for k in glass_intervals if k not in cg_set)
    n_groups = sum(
        1 for k in glass_intervals
        if k not in cg_set and (k - 1) not in glass_set
    )
    stop_rec = next((s for s in fitted if s["is_stop"]), None)
    si_rec = fitted[-1] if fitted[-1]["is_si"] else None
    axis_offset_mm = (y_axis - y_dashed) / scale if y_dashed is not None else 0.0
    elapsed_s = time.perf_counter() - t0

    result = {
        "source_pdf": os.path.abspath(pdf_path),
        "title": title or os.path.splitext(os.path.basename(pdf_path))[0],
        "page": pno,
        "clip_pt": [float(diag_rect.x0), float(diag_rect.y0), float(diag_rect.x1), float(diag_rect.y1)],
        "scale_pt_per_mm": float(scale),
        "scale_source": scale_source,
        "y_axis_pt": float(y_axis),
        "y_dashed_pt": float(y_dashed) if y_dashed is not None else None,
        "axis_offset_mm": float(axis_offset_mm),
        "x0_s1_pt": float(x0_s1_pt),
        "oal_s1_si_mm": oal_s1_si,
        "fno": float(fno),
        "ymax_mm": float(ymax) if ymax is not None else (float(si_rec["cir_mm"]) if si_rec else 21.63),
        "elapsed_s": round(elapsed_s, 4),
        "summary": {
            "n_surfaces": len(fitted),
            "n_elements": n_elements,
            "n_groups": n_groups,
            "n_cg": len(cg_intervals),
            "n_asph_surfaces": sum(1 for s in fitted if s["is_asph"]),
            "n_ed_elements": sum(1 for s in fitted if s["is_ed"]),
            "n_cemented": sum(1 for s in fitted if s["is_cem"]),
            "stop_surf": stop_rec["surf"] if stop_rec else None,
            "stop_semi_mm": round(stop_rec["cir_mm"], 4) if stop_rec else None,
            "si_semi_mm": round(si_rec["cir_mm"], 4) if si_rec else None,
        },
        "surfaces": fitted,
    }

    doc.close()
    return result


# ---------------------------------------------------------------------------
# 7. Exporters: JSON, CODE V .seq, High-Res Overlay PNG
# ---------------------------------------------------------------------------

def export_json(result, json_path):
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2)


def export_seq(result, seq_path):
    os.makedirs(os.path.dirname(os.path.abspath(seq_path)), exist_ok=True)
    ymax = float(result.get("ymax_mm", 21.63))
    fno = float(result.get("fno", 2.0))
    title = str(result.get("title", "Extracted Lens")).replace("'", "")
    yri_vals = [f"{ymax * k / 9.0:.4f}" for k in range(10)]
    lines = [
        "RDM;LEN",
        f"TITLE '{title} - exact vector PDF layout (BSC7 placeholder)'",
        f"FNO   {fno:.3f}",
        "DIM   M",
        "WL    656.3 587.6 546.1 486.1 435.8",
        "REF   3",
        "WTW   10 27 29 23 11",
        "XRI   0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
        "YRI   " + " ".join(yri_vals),
        "WTF   2.3 2.0 2.0 2.0 2.0 1.5 1.5 1.5 1.0 2.5",
        "SO    0.0 0.1e19",
    ]
    for s in result["surfaces"]:
        head = "SI" if s["is_si"] else "S "
        r_val = 0.0 if abs(s["R_mm"]) < 1e-12 else s["R_mm"]
        gl = f" {s['glass']}" if s["glass"] else ""
        notes = []
        if s["elem"]:
            notes.append(s["elem"])
        if s["is_stop"]:
            notes.append(f"(semi={s['cir_mm']:.3f} mm)")
        if s["is_ed"]:
            notes.append("ED")
        if s["is_cem"]:
            notes.append("CEM")
        if s["is_cg"] and s["glass"]:
            notes.append("CG")
        if s["is_asph"]:
            notes.append("ASPH_SURF")
        cmt = (" ! " + " ".join(notes)) if notes else ""
        lines.append(f"{head}    {r_val:.6f} {s['thi_mm']:.6f}{gl}{cmt}")
        if s["is_stop"]:
            lines.append("  STO")
        else:
            lines.append(f"  CIR {s['cir_mm']:.4f}")
        if s["is_asph"]:
            a = s["asph"]
            lines.append("  ASP")
            lines.append(f"  K   {s.get('K', 0.0):.8g}")
            lines.append("  CUF 0.0")
            lines.append(f"  A   {a[0]:.10e}; B {a[1]:.10e}; C {a[2]:.10e}; D {a[3]:.10e}")
    lines.append("GO")
    with open(seq_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def export_overlay_png(result, png_path, dpi=300):
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    doc = pymupdf.open(result["source_pdf"])
    page = doc[result["page"]]
    x0, y0, x1, y1 = result["clip_pt"]
    pad = 10.0
    clip = pymupdf.Rect(
        max(page.rect.x0, x0 - pad),
        max(page.rect.y0, y0 - pad),
        min(page.rect.x1, x1 + pad),
        min(page.rect.y1, y1 + pad),
    )
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()

    scale = result["scale_pt_per_mm"]
    y_axis = result["y_axis_pt"]
    x0_pt = result["x0_s1_pt"]

    aspect = clip.width / max(clip.height, 1.0)
    fig_w = 11.0
    fig_h = max(4.5, min(9.0, fig_w / max(aspect, 0.8)))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0])

    # Optical axis
    ax.axhline(y_axis, color="#888888", ls=":", lw=0.7, alpha=0.6)

    for s in result["surfaces"]:
        if s["is_stop"]:
            x_s = x0_pt + s["z_mm"] * scale
            r_s = s["cir_mm"] * scale
            tick = max(3.5, 0.06 * clip.height)
            ax.plot([x_s, x_s], [y_axis - r_s, y_axis - r_s - tick], color="#ff00cc", lw=1.8)
            ax.plot([x_s, x_s], [y_axis + r_s, y_axis + r_s + tick], color="#ff00cc", lw=1.8)
            ax.text(x_s, y_axis - r_s - tick - 2.0, "STO", color="#cc00aa", fontsize=6.5,
                    ha="center", va="bottom", fontweight="bold")
            continue

        rmax = s["cir_mm"]
        rs = np.linspace(-rmax, rmax, 201)
        c = s["c_mm"]
        K = s.get("K", 0.0)
        rad = np.maximum(1.0 - (1.0 + K) * (c * rs) ** 2, 1e-9)
        zs = s["z_mm"] + c * rs * rs / (1.0 + np.sqrt(rad))
        if s["is_asph"]:
            for m, ak in enumerate(s["asph"]):
                zs = zs + ak * (rs ** (2 * m + 4))

        if s["is_si"]:
            col = "#ff2244"
        elif s["is_cg"]:
            col = "#ffaa00"
        elif s["is_asph"]:
            col = "#00dd66"
        else:
            col = "#00aaff"

        xs_pt = x0_pt + zs * scale
        ys_pt = y_axis - rs * scale
        ax.plot(xs_pt, ys_pt, color=col, lw=1.1, alpha=0.92)

        # Highlight stripped vertical mounting rims if present
        if s.get("has_rim_flat") and s["mech_mm"] > rmax + 0.02:
            z_edge = float(zs[-1])
            x_edge = x0_pt + z_edge * scale
            ax.plot([x_edge, x_edge], [y_axis - rmax * scale, y_axis - s["mech_mm"] * scale],
                    color="#ffee00", ls="--", lw=1.0, alpha=0.85)
            ax.plot([x_edge, x_edge], [y_axis + rmax * scale, y_axis + s["mech_mm"] * scale],
                    color="#ffee00", ls="--", lw=1.0, alpha=0.85)

        # Element label along top (stagger slightly for thin/CG/SI to avoid overlap)
        if s["elem"] and not s["is_stop"]:
            lbl = s["elem"]
            if s["is_ed"]:
                lbl += "\nED"
            if s["is_cem"]:
                lbl += "*"
            z_edge_f = float(zs[-1])
            if s["is_si"]:
                x_lbl = x0_pt + s["z_mm"] * scale
                y_lbl = y_axis - s["mech_mm"] * scale - 2.0
            elif s["is_cg"]:
                x_lbl = x0_pt + (s["z_mm"] + 0.5 * s["thi_mm"]) * scale
                cg_n = int(s["elem"][2:]) if s["elem"][2:].isdigit() else 1
                y_lbl = y_axis - s["mech_mm"] * scale - (2.0 if cg_n % 2 == 1 else 7.5)
            else:
                # Place near top edge center between front & back edge x
                x_lbl = x0_pt + (z_edge_f + 0.35 * s["thi_mm"]) * scale
                y_lbl = y_axis - s["mech_mm"] * scale - 2.0
            ax.text(x_lbl, y_lbl, lbl, color="#222222", fontsize=5.3,
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.65))

    sm = result["summary"]
    ax.set_title(
        f"{result['title']} | {sm['n_elements']}E/{sm['n_groups']}G, {sm['n_surfaces']}S, "
        f"ASPH={sm['n_asph_surfaces']}S, ED={sm['n_ed_elements']}E, CEM={sm['n_cemented']}, "
        f"OAL={result['oal_s1_si_mm']:.3f}mm, scale={scale:.5f}pt/mm\n"
        f"(cyan=sphere, green=asphere, magenta=STO, amber=CG, red=SI, yellow=stripped rim)",
        fontsize=8.5,
    )
    ax.set_xlim(clip.x0, clip.x1)
    ax.set_ylim(clip.y1, clip.y0)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(png_path, dpi=180)
    plt.close(fig)


def print_summary_table(result):
    sm = result["summary"]
    print(f"PDF: {result['source_pdf']} (page {result['page']}, clip={[round(v,1) for v in result['clip_pt']]})")
    print(f"Scale: {result['scale_pt_per_mm']:.7f} pt/mm [{result['scale_source']}] | "
          f"Y_AXIS={result['y_axis_pt']:.4f} pt (dashed={result['y_dashed_pt']}, offset={result['axis_offset_mm']:+.4f} mm)")
    print(f"Detected: {sm['n_elements']} elements / {sm['n_groups']} groups, {sm['n_surfaces']} surfaces, "
          f"STO=S{sm['stop_surf']} (semi={sm['stop_semi_mm']} mm), CG={sm['n_cg']}, "
          f"ASPH={sm['n_asph_surfaces']} surfs, ED={sm['n_ed_elements']} elems, CEM={sm['n_cemented']} | "
          f"OAL={result['oal_s1_si_mm']:.4f} mm ({result['elapsed_s']:.2f}s)")
    print(f"{'Surf':<5} {'Elem':<4} {'z_v(mm)':>8} {'THI(mm)':>8} {'CIR(mm)':>7} {'Mech':>7} "
          f"{'R_sph(mm)':>10} {'sph_rms':>8} {'R_asph':>10} {'asph_rms':>9} {'Tags'}")
    for s in result["surfaces"]:
        rs_str = "INF" if abs(s["R_sph_mm"]) < 1e-12 else f"{s['R_sph_mm']:10.4f}"
        ra_str = "-" if not s["is_asph"] else f"{s['R_mm']:10.4f}"
        tstr = " ".join(s["tags"])
        if s.get("has_rim_flat"):
            tstr = (tstr + " RIM").strip()
        if abs(s.get("K", 0.0)) > 1e-9:
            tstr = (tstr + f" K={s['K']:.4f}").strip()
        print(f"S{s['surf']:<4d} {s['elem']:<4} {s['z_mm']:8.4f} {s['thi_mm']:8.4f} {s['cir_mm']:7.3f} {s['mech_mm']:7.3f} "
              f"{rs_str:>10} {s['sph_rms_um']:7.3f}u {ra_str:>10} {s['asph_rms_um']:8.3f}u {tstr}")


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="General-purpose vector PDF optical cross-section extractor (zero lens hardcoding)."
    )
    ap.add_argument("pdf", help="Input vector PDF file")
    ap.add_argument("-o", "--out", required=True, help="Output path prefix (writes _exact.json, _layout.seq, _overlay.png)")
    ap.add_argument("--page", default="auto", help="0-based PDF page index or 'auto' (default: auto, checks page 0 first)")
    ap.add_argument("--clip", default=None, help="Optional diagram clip box override 'x0,y0,x1,y1' in PDF points")
    ap.add_argument("--scale", type=float, default=None, help="Known scale in pt/mm")
    ap.add_argument("--oal", type=float, default=None, help="Known OAL (S1 vertex -> SI) in mm")
    ap.add_argument("--max-dia", type=float, default=None, help="Known largest optical element full diameter in mm")
    ap.add_argument("--cg-pattern", default=None, help="Comma-separated rear cover glass + air thickness pattern in mm (e.g. 0.8,1.0,1.0,1.0)")
    ap.add_argument("--asph-thresh", type=float, default=2.5, help="Sphere RMS threshold (um) for unlabeled asphere detection (default: 2.5)")
    ap.add_argument("--asph-cand-thresh", type=float, default=1.0, help="Sphere RMS threshold (um) for color-highlighted ASPH candidates (default: 1.0)")
    ap.add_argument("--fno", type=float, default=2.0, help="Placeholder FNO for .seq header (default: 2.0)")
    ap.add_argument("--ymax", type=float, default=None, help="Image semi-height (mm) for .seq YRI (default: auto from SI)")
    ap.add_argument("--title", default=None, help="Optional lens title")
    ap.add_argument("--dpi", type=int, default=300, help="Overlay PNG render DPI (default: 300)")
    ap.add_argument("--no-overlay", action="store_true", help="Skip generating _overlay.png")
    ap.add_argument("--quiet", action="store_true", help="Suppress table printout")
    args = ap.parse_args(argv)

    clip_override = None
    if args.clip:
        vals = [float(v.strip()) for v in args.clip.split(",")]
        if len(vals) != 4:
            ap.error("--clip must have exactly 4 comma-separated floats: x0,y0,x1,y1")
        clip_override = vals

    result = extract_pdf_lens(
        pdf_path=args.pdf,
        page_arg=args.page,
        clip_override=clip_override,
        scale_override=args.scale,
        oal_mm=args.oal,
        max_dia_mm=args.max_dia,
        cg_pattern=args.cg_pattern,
        asph_thresh_um=args.asph_thresh,
        asph_cand_thresh_um=args.asph_cand_thresh,
        fno=args.fno,
        ymax=args.ymax,
        title=args.title,
        quiet=args.quiet,
    )

    json_path = f"{args.out}_exact.json"
    seq_path = f"{args.out}_layout.seq"
    png_path = f"{args.out}_overlay.png"

    export_json(result, json_path)
    export_seq(result, seq_path)
    if not args.no_overlay:
        export_overlay_png(result, png_path, dpi=args.dpi)

    if not args.quiet:
        print_summary_table(result)
        print(f"\nExported:\n  {json_path}\n  {seq_path}")
        if not args.no_overlay:
            print(f"  {png_path}")


if __name__ == "__main__":
    main()
