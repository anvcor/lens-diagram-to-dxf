#!/usr/bin/env python3
"""Comprehensive verification suite for pdf_vector_extract.py:

  Test A (Real Official Vector PDFs):
    - Hasselblad XCD 2,5/55V datasheet PDF vs verified XCD55V_layout.seq
    - Hasselblad XCD 1,7/65E multi-page datasheet PDF vs verified XCD65E_layout.seq
    (ZERO lens-specific overrides: auto page, auto bbox, auto CG scale calibration)

  Test B (10-Lens Synthetic Vector PDF Round-Trip Stress Test):
    - Renders 10 diverse production lenses from E:\\Download\\lens-bench\\lenses\\
      into realistic A4 vector PDFs using PyMuPDF (page.new_shape()), injecting:
        * outer flat vertical mounting rims on meniscus & unequal-CIR elements
        * shifted decorative dashed optical axis (+0.12 mm offset!)
        * color-coded fills (orange=ASPH, blue=ED, orange+hatch=ASPH+ED, gray=normal)
        * both polyline ('l') and piecewise cubic Hermite Bezier ('c') curves
        * cemented doublets/triplets, stop blades (STO), cover glasses (CG), SI
        * full A4 header/footer rules & corner legend box
    - Runs pdf_vector_extract.py blindly with ONLY --oal <true_oal>
    - Measures exact recovery error vs ground truth across all 10 lenses.
"""

import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import pymupdf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, r"E:\Download\lensopt_f90\python")

import pdf_vector_extract as pve
from lensbench_io import LensBenchGlassDB, load_lensbench_json

OUT_DIR = r"E:\Download\lens-diagram-to-dxf\out_pdf_test"
LENSBENCH_DIR = r"E:\Download\lens-bench\lenses"

TEST_B_LENSES = [
    "sony-fe-85mm-f1-4-gm-ii.json",
    "nikon-z-135mm-f1-8-plena.json",
    "sony-fe-24mm-f1-4-gm.json",
    "sony-fe-50mm-f1-2-gm.json",
    "sony-fe-14mm-f1-8-gm.json",
    "sigma-85mm-f1-4-dn-art.json",
    "nikon-z-85mm-f1-8-s.json",
    "hasselblad-xcd-90mm-f2-5-v.json",
    "leica-apo-summicron-m-35mm-f2-asph.json",
    "canon-rf-85mm-f1-4-l-vcm.json",
]


# ---------------------------------------------------------------------------
# Helpers: Parse CODE V .seq layout & exact sag evaluation
# ---------------------------------------------------------------------------

def parse_codev_seq(seq_path):
    """Parse a CODE V layout .seq file into a list of surface dicts."""
    surfs = []
    cur = None
    with open(seq_path, encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                continue
            code_part, _, comment = line.partition("!")
            code_part = code_part.strip()
            comment = comment.strip()
            tokens = code_part.split()
            if not tokens:
                continue
            head = tokens[0].upper()
            if head in ("S", "SI"):
                r_val = float(tokens[1])
                thi_val = float(tokens[2])
                glass = tokens[3] if len(tokens) >= 4 else ""
                cmt_toks = set(comment.upper().replace("+", " ").split())
                cur = {
                    "surf": len(surfs) + 1,
                    "is_si": head == "SI",
                    "R_mm": r_val,
                    "thi_mm": thi_val,
                    "glass": glass,
                    "cir_mm": 0.0,
                    "is_stop": False,
                    "is_asph": False,
                    "K": 0.0,
                    "asph": [0.0, 0.0, 0.0, 0.0],
                    "is_ed": "ED" in cmt_toks,
                    "is_cem": "CEM" in cmt_toks,
                    "is_cg": "CG" in cmt_toks or any(t.startswith("CG") for t in cmt_toks),
                    "comment": comment,
                }
                surfs.append(cur)
            elif cur is not None:
                if head == "STO":
                    cur["is_stop"] = True
                elif head == "CIR" and len(tokens) >= 2:
                    cur["cir_mm"] = float(tokens[1])
                elif head == "ASP":
                    cur["is_asph"] = True
                elif head == "K" and len(tokens) >= 2:
                    cur["K"] = float(tokens[1])
                elif head == "A":
                    # Parse "A val; B val; C val; D val"
                    for m in re.finditer(r"([ABCD])\s+([-+0-9.eE]+)", code_part):
                        idx = "ABCD".index(m.group(1))
                        cur["asph"][idx] = float(m.group(2))
    # Compute cumulative z and infer CEM if not explicitly in comment (consecutive glass surfaces)
    z = 0.0
    for i, s in enumerate(surfs):
        s["z_mm"] = z
        z += s["thi_mm"]
        if i >= 1 and surfs[i - 1]["glass"] and s["glass"]:
            s["is_cem"] = True
    return surfs


def eval_sag(r, c, K, asph_coeffs):
    r2 = r * r
    disc = np.maximum(1.0 - (1.0 + K) * (c * c) * r2, 1e-12)
    z = c * r2 / (1.0 + np.sqrt(disc))
    for idx, a in enumerate(asph_coeffs):
        if a != 0.0:
            z = z + a * (r ** (2 * idx + 4))
    return z


def eval_dsag_dr(r, c, K, asph_coeffs):
    r2 = r * r
    disc = np.maximum(1.0 - (1.0 + K) * (c * c) * r2, 1e-12)
    dz = c * r / np.sqrt(disc)
    for idx, a in enumerate(asph_coeffs):
        if a != 0.0:
            p = 2 * idx + 4
            dz = dz + a * p * (r ** (p - 1))
    return dz


# ---------------------------------------------------------------------------
# Test A: Real Official Hasselblad Vendor Vector PDFs
# ---------------------------------------------------------------------------

def run_test_a():
    print("=" * 92)
    print("TEST A: Real Official Vendor Vector PDFs (ZERO lens-specific overrides)")
    print("=" * 92)

    cases = [
        (
            "XCD_55V",
            r"E:\Download\Hasselblad_XCD_55F25V\00_raw\xcd_55v_lens_datasheet_en.pdf",
            r"E:\Download\Hasselblad_XCD_55F25V\XCD55V_layout.seq",
        ),
        (
            "XCD_65E",
            r"E:\Download\Hasselblad_XCD_65F17E\00_source\xcd_65e_datasheet_multi.pdf",
            r"E:\Download\Hasselblad_XCD_65F17E\XCD65E_layout.seq",
        ),
    ]

    results_a = {}
    for name, pdf_path, ref_seq_path in cases:
        out_prefix = os.path.join(OUT_DIR, f"testA_{name.lower()}")
        t0 = time.perf_counter()
        # Invoke via CLI subprocess with ZERO lens-specific overrides to verify CLI end-to-end!
        cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "pdf_vector_extract.py"),
            pdf_path,
            "-o", out_prefix,
            "--quiet",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed on {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        ext = json.load(open(f"{out_prefix}_exact.json", encoding="utf-8"))
        ref_surfs = parse_codev_seq(ref_seq_path)
        ext_surfs = ext["surfaces"]

        n_match = (len(ext_surfs) == len(ref_surfs))
        ref_oal = ref_surfs[-1]["z_mm"] - ref_surfs[0]["z_mm"]
        ext_oal = ext["oal_s1_si_mm"]
        oal_err_um = abs(ext_oal - ref_oal) * 1e3

        thi_errs_um = []
        r_rel_errs_pct = []
        cir_errs_um = []
        asph_sag_rms_um = []
        fit_rms_all_um = []

        ref_sto = [s["surf"] for s in ref_surfs if s["is_stop"]]
        ext_sto = [s["surf"] for s in ext_surfs if s["is_stop"]]
        ref_asph = [s["surf"] for s in ref_surfs if s["is_asph"]]
        ext_asph = [s["surf"] for s in ext_surfs if s["is_asph"]]
        ref_ed = [s["surf"] for s in ref_surfs if s["is_ed"]]
        ext_ed = [s["surf"] for s in ext_surfs if s["is_ed"]]
        ref_cem = [s["surf"] for s in ref_surfs if s["is_cem"]]
        ext_cem = [s["surf"] for s in ext_surfs if s["is_cem"]]

        if n_match:
            for rs, es in zip(ref_surfs, ext_surfs):
                if not rs["is_si"]:
                    thi_errs_um.append(abs(es["thi_mm"] - rs["thi_mm"]) * 1e3)
                if not rs["is_stop"] and rs["cir_mm"] > 0:
                    cir_errs_um.append(abs(es["cir_mm"] - rs["cir_mm"]) * 1e3)
                if not rs["is_stop"] and not rs["is_si"] and not rs["is_cg"]:
                    fit_rms_all_um.append(es["asph_rms_um"] if es["is_asph"] else es["sph_rms_um"])
                if not rs["is_asph"] and abs(rs["R_mm"]) > 1e-6:
                    r_rel_errs_pct.append(abs(es["R_mm"] - rs["R_mm"]) / abs(rs["R_mm"]) * 100.0)
                if rs["is_asph"] and es["is_asph"]:
                    rmax = min(rs["cir_mm"], es["cir_mm"])
                    rgrid = np.linspace(-rmax, rmax, 201)
                    c_ref = 0.0 if abs(rs["R_mm"]) < 1e-12 else 1.0 / rs["R_mm"]
                    z_ref = eval_sag(rgrid, c_ref, rs["K"], rs["asph"])
                    z_ext = eval_sag(rgrid, es["c_mm"], es.get("K", 0.0), es["asph"])
                    asph_sag_rms_um.append(float(np.sqrt(np.mean((z_ext - z_ref) ** 2))) * 1e3)

        rec = {
            "name": name,
            "page": ext["page"],
            "scale_pt_per_mm": ext["scale_pt_per_mm"],
            "scale_source": ext["scale_source"],
            "axis_offset_mm": ext["axis_offset_mm"],
            "n_surfs_ext": len(ext_surfs),
            "n_surfs_ref": len(ref_surfs),
            "n_match": n_match,
            "oal_ext_mm": ext_oal,
            "oal_ref_mm": ref_oal,
            "oal_err_um": oal_err_um,
            "sto_match": ref_sto == ext_sto,
            "sto_ext": ext_sto,
            "asph_match": ref_asph == ext_asph,
            "asph_ext": ext_asph,
            "asph_ref": ref_asph,
            "ed_match": ref_ed == ext_ed,
            "ed_ext": ext_ed,
            "ed_ref": ref_ed,
            "cem_match": ref_cem == ext_cem,
            "cem_ext": ext_cem,
            "cem_ref": ref_cem,
            "thi_max_um": float(np.max(thi_errs_um)) if thi_errs_um else None,
            "thi_med_um": float(np.median(thi_errs_um)) if thi_errs_um else None,
            "sph_R_max_pct": float(np.max(r_rel_errs_pct)) if r_rel_errs_pct else None,
            "sph_R_med_pct": float(np.median(r_rel_errs_pct)) if r_rel_errs_pct else None,
            "cir_max_um": float(np.max(cir_errs_um)) if cir_errs_um else None,
            "asph_vs_ref_sag_max_um": float(np.max(asph_sag_rms_um)) if asph_sag_rms_um else None,
            "fit_rms_max_um": float(np.max(fit_rms_all_um)) if fit_rms_all_um else None,
            "fit_rms_med_um": float(np.median(fit_rms_all_um)) if fit_rms_all_um else None,
            "wall_s": round(wall_s, 3),
            "overlay_png": f"{out_prefix}_overlay.png",
        }
        results_a[name] = rec
        print(
            f"[{name}] page={rec['page']} N={rec['n_surfs_ext']}/{rec['n_surfs_ref']} "
            f"OAL={rec['oal_ext_mm']:.4f} vs {rec['oal_ref_mm']:.4f} mm (err={rec['oal_err_um']:.2f} um) | "
            f"STO={rec['sto_match']} ASPH={rec['asph_match']} ED={rec['ed_match']} CEM={rec['cem_match']}"
        )
        print(
            f"         THI err med/max={rec['thi_med_um']:.2f}/{rec['thi_max_um']:.2f} um | "
            f"Sph R err med/max={rec['sph_R_med_pct']:.4f}/{rec['sph_R_max_pct']:.4f}% | "
            f"CIR max={rec['cir_max_um']:.2f} um | "
            f"Asph sag vs ref max={rec['asph_vs_ref_sag_max_um']:.3f} um | "
            f"Fit RMS med/max={rec['fit_rms_med_um']:.3f}/{rec['fit_rms_max_um']:.3f} um | t={rec['wall_s']:.2f}s"
        )
    return results_a


# ---------------------------------------------------------------------------
# Test B: Synthetic Vector PDF Renderer (with realistic datasheet traps!)
# ---------------------------------------------------------------------------

def _curve_points_mm(z_v, c, K, asph_coeffs, r_opt, r_mech=None, n_half=80):
    """Build symmetric (z, r) profile from r=-r_mech to +r_mech with optional flat vertical rim."""
    rs = np.linspace(-r_opt, r_opt, 2 * n_half + 1)
    zs = z_v + eval_sag(rs, c, K, asph_coeffs)
    pts = list(zip(zs.tolist(), rs.tolist()))
    if r_mech is not None and r_mech > r_opt + 1e-4:
        z_edge = float(zs[-1])
        pts = [(z_edge, -r_mech)] + pts + [(z_edge, r_mech)]
    return pts


def _draw_curve_path(shape, z_v, c, K, asph_coeffs, r_opt, r_mech, x0_pt, y_axis_pt, scale,
                     use_bezier=False, reverse=False):
    """Draw a surface curve onto a PyMuPDF Shape (top->bottom if not reverse, bottom->top if reverse).
    Supports BOTH dense polyline ('l') AND exact piecewise cubic Hermite Bezier ('c')!"""
    def to_pt(z_mm, r_mm):
        return pymupdf.Point(x0_pt + z_mm * scale, y_axis_pt - r_mm * scale)

    is_flat = (abs(c) < 1e-10 and all(abs(a) < 1e-20 for a in asph_coeffs))
    has_rim = (not is_flat) and (r_mech is not None) and (r_mech > r_opt + 1e-4)

    if is_flat:
        r_hi = r_mech if r_mech is not None else r_opt
        p_top = to_pt(z_v, r_hi)
        p_bot = to_pt(z_v, -r_hi)
        if reverse:
            shape.draw_line(p_bot, p_top)
            return p_bot, p_top
        shape.draw_line(p_top, p_bot)
        return p_top, p_bot

    z_edge = float(z_v + eval_sag(np.array([r_opt]), c, K, asph_coeffs)[0])

    if not use_bezier:
        # Dense polyline (+r_mech down to -r_mech, or reversed)
        rs = np.linspace(r_opt, -r_opt, 161)
        zs = z_v + eval_sag(rs, c, K, asph_coeffs)
        pts = [to_pt(float(z), float(r)) for z, r in zip(zs, rs)]
        if has_rim:
            pts = [to_pt(z_edge, r_mech)] + pts + [to_pt(z_edge, -r_mech)]
        if reverse:
            pts.reverse()
        shape.draw_polyline(pts)
        return pts[0], pts[-1]

    # Piecewise cubic Hermite Bezier (12 segments per half-aperture = 24 cubics total, <0.01 um exact!)
    knots = np.linspace(r_opt, -r_opt, 25)
    if reverse:
        knots = knots[::-1]
    z_knots = z_v + eval_sag(knots, c, K, asph_coeffs)
    dz_knots = eval_dsag_dr(knots, c, K, asph_coeffs)

    start_pt = to_pt(z_edge, -r_mech if reverse else r_mech) if has_rim else to_pt(float(z_knots[0]), float(knots[0]))
    end_pt = to_pt(z_edge, r_mech if reverse else -r_mech) if has_rim else to_pt(float(z_knots[-1]), float(knots[-1]))

    if has_rim:
        shape.draw_line(start_pt, to_pt(float(z_knots[0]), float(knots[0])))

    for k in range(len(knots) - 1):
        r0, r1 = float(knots[k]), float(knots[k + 1])
        z0, z1 = float(z_knots[k]), float(z_knots[k + 1])
        dr = r1 - r0
        d0, d1 = float(dz_knots[k]), float(dz_knots[k + 1])
        p0 = to_pt(z0, r0)
        p3 = to_pt(z1, r1)
        p1 = to_pt(z0 + (dr / 3.0) * d0, r0 + dr / 3.0)
        p2 = to_pt(z1 - (dr / 3.0) * d1, r1 - dr / 3.0)
        shape.draw_bezier(p0, p1, p2, p3)

    if has_rim:
        shape.draw_line(to_pt(float(z_knots[-1]), float(knots[-1])), end_pt)

    return start_pt, end_pt


def render_synthetic_lens_pdf(lens, meta, out_pdf, use_bezier=False):
    """Render a lens-bench prescription into a realistic A4 vector PDF with datasheet traps:
      - Outer flat vertical mounting rims on meniscus & unequal-aperture elements
      - Shifted decorative dashed optical axis (+0.12 mm offset!)
      - Color-coded fills (orange=ASPH, blue=ED, orange+hatch=ASPH+ED, light gray=normal glass)
      - Cemented doublets/triplets, stop blades (STO), cover glass (CG), SI
      - Full A4 header/footer rules, title text, and legend box
    Returns dict of exact ground-truth surface records for evaluation.
    """
    ns = lens["ns"]
    istop = meta["istop"]
    thi = lens["thi"][:, 0]
    curv = lens["curv"]
    conic = lens["conic"]
    is_asph = lens["is_asph"]
    asph_arr = lens["asph"]
    cir = lens["cir"]
    gt_glasses = meta["gt_glasses"]
    cg_surfs = set(meta["cg_surfs"])

    # Compute exact z_vert for s = 1..ns
    z_vert = np.zeros(ns + 1, dtype=np.float64)
    for s in range(1, ns):
        z_vert[s + 1] = z_vert[s] + float(thi[s])
    oal_true = float(z_vert[ns] - z_vert[1])

    # Determine mechanical outer semi-diameter per surface (and mounting rims!)
    # Identify glass elements (s -> s+1 where s in gt_glasses)
    r_mech = np.array([float(cir[s - 1]) for s in range(ns + 1)], dtype=np.float64)  # 1-based [1..ns]
    # Note index shift: cir is 0-based length ns, so build 1-based cleanly
    r_opt_1 = np.zeros(ns + 1, dtype=np.float64)
    r_mech_1 = np.zeros(ns + 1, dtype=np.float64)
    for s in range(1, ns + 1):
        r_opt_1[s] = float(cir[s - 1])
        r_mech_1[s] = float(cir[s - 1])

    # Stop semi-diameter = 0.80 * min adjacent optical CIRs
    adj_cirs = [r_opt_1[s] for s in (istop - 1, istop + 1) if 1 <= s <= ns and r_opt_1[s] > 0]
    sto_semi = 0.80 * min(adj_cirs) if adj_cirs else 10.0
    r_opt_1[istop] = sto_semi
    r_mech_1[istop] = sto_semi

    # For every glass element (s, s+1):
    # - Natural mechanical radius = max(r_opt[s], r_opt[s+1])
    # - Also inject explicit +0.8 mm vertical mounting rim on meniscus elements (c_f * c_b > 0)
    #   when it does not collide with adjacent elements!
    elem_rmech = {}
    for s in sorted(gt_glasses.keys()):
        if s in cg_surfs:
            rm = max(r_opt_1[s], r_opt_1[s + 1])
            elem_rmech[s] = rm
            r_mech_1[s] = max(r_mech_1[s], rm)
            r_mech_1[s + 1] = max(r_mech_1[s + 1], rm)
            continue
        rm = max(r_opt_1[s], r_opt_1[s + 1])
        # Inject extra vertical rim on standalone meniscus elements with nearly equal CIR
        is_meniscus = (curv[s - 1] * curv[s] > 0)
        is_standalone = ((s - 1) not in gt_glasses) and ((s + 1) not in gt_glasses)
        if is_meniscus and is_standalone and abs(r_opt_1[s] - r_opt_1[s + 1]) < 0.25:
            # Verify no axial edge collision before extending
            zf_e = z_vert[s] + float(eval_sag(np.array([r_opt_1[s]]), curv[s - 1], conic[s - 1], asph_arr[:, s - 1])[0])
            zb_e = z_vert[s + 1] + float(eval_sag(np.array([r_opt_1[s + 1]]), curv[s], conic[s], asph_arr[:, s])[0])
            if zb_e - zf_e > 0.35:
                rm = rm + 0.85
        elem_rmech[s] = rm
        r_mech_1[s] = max(r_mech_1[s], rm)
        r_mech_1[s + 1] = max(r_mech_1[s + 1], rm)

    # Page layout: A4 portrait (595.3 x 841.9 pt), place diagram in lower-right/center region
    # Choose realistic scale ~ 2.6..3.2 pt/mm (large enough that even 0.0127 mm glue layer is >= 0.035 pt!)
    scale = min(3.2, max(2.4, 340.0 / max(oal_true, 50.0)))
    if any(0.0 < float(thi[s]) < 0.02 for s in range(1, ns)):
        scale = max(scale, 3.0)  # ensure 0.0127 mm glue layer = 0.038 pt > 0.008 pt vertex snap

    doc = pymupdf.open()
    page = doc.new_page(width=595.3, height=841.9)
    x0_pt = 135.0
    y_axis_pt = 500.0

    # Helper: stroke a single disconnected line without PyMuPDF auto-joining subpaths
    def stroke_line(p1, p2, color=(0.05, 0.05, 0.05), width=0.55, dashes=None):
        sh = page.new_shape()
        sh.draw_line(p1, p2)
        if dashes:
            sh.finish(color=color, width=width, dashes=dashes, closePath=False)
        else:
            sh.finish(color=color, width=width, closePath=False)
        sh.commit()

    # 1. Decorative A4 header/footer rules, title text, and corner legend box (tests bbox isolation!)
    stroke_line(pymupdf.Point(36, 52), pymupdf.Point(559, 52), color=(0.55, 0.55, 0.55), width=0.6)
    stroke_line(pymupdf.Point(36, 800), pymupdf.Point(559, 800), color=(0.55, 0.55, 0.55), width=0.6)
    # Corner legend swatches
    sh_lg = page.new_shape()
    sh_lg.draw_rect(pymupdf.Rect(42, 745, 54, 753))
    sh_lg.finish(color=(0.1, 0.1, 0.1), fill=(0.93, 0.45, 0.08), width=0.5)
    sh_lg.draw_rect(pymupdf.Rect(42, 758, 54, 766))
    sh_lg.finish(color=(0.1, 0.1, 0.1), fill=(0.45, 0.72, 0.95), width=0.5)
    sh_lg.commit()

    page.insert_text(pymupdf.Point(38, 42), f"Synthetic Optical Datasheet: {meta['name']}", fontsize=11)
    page.insert_text(pymupdf.Point(58, 752), "ASPH", fontsize=7)
    page.insert_text(pymupdf.Point(58, 765), "ED", fontsize=7)

    # 2. Shifted decorative dashed optical axis (+0.12 mm offset trap!)
    y_dashed_pt = y_axis_pt + 0.12 * scale
    stroke_line(
        pymupdf.Point(x0_pt - 15.0, y_dashed_pt),
        pymupdf.Point(x0_pt + oal_true * scale + 15.0, y_dashed_pt),
        color=(0.25, 0.25, 0.25), width=0.45, dashes="[ 4 2 1 2 ] 0",
    )

    # 3. Draw every glass element (fill first, then crisp black strokes + optional ED cross-hatch)
    elem_by_surf = {e["surf"]: e for e in meta["elems"]}
    for s in sorted(gt_glasses.keys()):
        rm = elem_rmech[s]
        is_cg = s in cg_surfs
        einfo = elem_by_surf.get(s)
        is_a = bool(einfo["is_asph"]) if einfo else False
        is_e = bool(einfo["is_ed"]) if einfo else False

        if is_cg:
            fcol = (0.94, 0.94, 0.94)
        elif is_a:
            fcol = (0.93, 0.45, 0.08)  # orange for ASPH (and ASPH+ED)
        elif is_e:
            fcol = (0.45, 0.72, 0.95)  # cool blue for ED
        else:
            fcol = (0.88, 0.90, 0.92)  # neutral light gray for standard glass

        # Build ONE clean single-subpath closed polygon for element fill (no PyMuPDF moveto chords!)
        pts_f_mm = _curve_points_mm(
            z_vert[s], float(curv[s - 1]), float(conic[s - 1]), asph_arr[:, s - 1],
            r_opt_1[s], rm, n_half=80,
        )
        pts_b_mm = _curve_points_mm(
            z_vert[s + 1], float(curv[s]), float(conic[s]), asph_arr[:, s],
            r_opt_1[s + 1], rm, n_half=80,
        )
        # pts_f_mm runs bottom (-rm) -> top (+rm); pts_b_mm[::-1] runs top (+rm) -> bottom (-rm)
        poly_fill = [
            pymupdf.Point(x0_pt + z * scale, y_axis_pt - r * scale)
            for (z, r) in (pts_f_mm + pts_b_mm[::-1])
        ]
        sh_f = page.new_shape()
        sh_f.draw_polyline(poly_fill)
        sh_f.finish(color=None, fill=fcol, closePath=True)
        sh_f.commit()

        pf_bot = pymupdf.Point(x0_pt + pts_f_mm[0][0] * scale, y_axis_pt - pts_f_mm[0][1] * scale)
        pf_top = pymupdf.Point(x0_pt + pts_f_mm[-1][0] * scale, y_axis_pt - pts_f_mm[-1][1] * scale)
        pb_bot = pymupdf.Point(x0_pt + pts_b_mm[0][0] * scale, y_axis_pt - pts_b_mm[0][1] * scale)
        pb_top = pymupdf.Point(x0_pt + pts_b_mm[-1][0] * scale, y_axis_pt - pts_b_mm[-1][1] * scale)

        # If element is BOTH ASPH and ED, draw clipped diagonal hatch lines (like real XCD 65E L7!)
        if is_a and is_e:
            r_in = np.linspace(-rm * 0.92, rm * 0.92, 16)
            for rv in r_in:
                zf_1 = z_vert[s] + float(eval_sag(np.array([min(abs(rv), r_opt_1[s])]), curv[s - 1], conic[s - 1], asph_arr[:, s - 1])[0])
                zb_1 = z_vert[s + 1] + float(eval_sag(np.array([min(abs(rv), r_opt_1[s + 1])]), curv[s], conic[s], asph_arr[:, s])[0])
                w_loc = (zb_1 - zf_1) * scale
                if w_loc > 3.5:
                    xm = x0_pt + 0.5 * (zf_1 + zb_1) * scale
                    ym = y_axis_pt - rv * scale
                    dlt = min(0.35 * w_loc, 4.0)
                    stroke_line(pymupdf.Point(xm - dlt, ym + dlt), pymupdf.Point(xm + dlt, ym - dlt), color=(0.12, 0.12, 0.12), width=0.45)

        # Draw top & bottom horizontal rim strokes for this element (each as its own stroke!)
        stroke_line(pf_top, pb_top, color=(0.05, 0.05, 0.05), width=0.55)
        stroke_line(pf_bot, pb_bot, color=(0.05, 0.05, 0.05), width=0.55)

    # 4. Draw EVERY optical surface stroke as its own clean path (ensuring exact shared cemented curves
    #    and stepped rims on unequal-CIR cemented doublets!)
    for s in range(1, ns + 1):
        if s == istop:
            continue
        sh_s = page.new_shape()
        _draw_curve_path(
            sh_s, z_vert[s], float(curv[s - 1]), float(conic[s - 1]), asph_arr[:, s - 1],
            r_opt_1[s], r_mech_1[s], x0_pt, y_axis_pt, scale, use_bezier=use_bezier, reverse=False,
        )
        col = (0.1, 0.1, 0.1) if s < ns else (0.05, 0.05, 0.05)
        w = 0.55 if s < ns else 0.85
        sh_s.finish(color=col, width=w, closePath=False)
        sh_s.commit()

    # 5. Draw STOP blades (vertical shafts + horizontal T-bar caps above & below Y_AXIS, each disconnected!)
    x_sto = x0_pt + z_vert[istop] * scale
    r_sto_pt = sto_semi * scale
    blade_h = max(4.5, 0.12 * r_sto_pt)
    cap_w = 2.0
    stroke_line(pymupdf.Point(x_sto, y_axis_pt - r_sto_pt - blade_h), pymupdf.Point(x_sto, y_axis_pt - r_sto_pt), color=(0.05, 0.05, 0.05), width=0.7)
    stroke_line(pymupdf.Point(x_sto - cap_w, y_axis_pt - r_sto_pt), pymupdf.Point(x_sto + cap_w, y_axis_pt - r_sto_pt), color=(0.05, 0.05, 0.05), width=0.7)
    stroke_line(pymupdf.Point(x_sto, y_axis_pt + r_sto_pt), pymupdf.Point(x_sto, y_axis_pt + r_sto_pt + blade_h), color=(0.05, 0.05, 0.05), width=0.7)
    stroke_line(pymupdf.Point(x_sto - cap_w, y_axis_pt + r_sto_pt), pymupdf.Point(x_sto + cap_w, y_axis_pt + r_sto_pt), color=(0.05, 0.05, 0.05), width=0.7)

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    doc.save(out_pdf)
    doc.close()

    # Ground-truth summary
    gt = {
        "ns": ns,
        "oal_mm": oal_true,
        "scale_pt_per_mm": scale,
        "istop": istop,
        "sto_semi_mm": sto_semi,
        "asph_surfs": [s for s in range(1, ns) if is_asph[s - 1] != 0],
        "ed_surfs": sorted(e["surf"] for e in meta["elems"] if e["is_ed"]),
        "cem_surfs": sorted(
            s for s in gt_glasses.keys()
            if s not in cg_surfs and (s - 1) in gt_glasses and (s - 1) not in cg_surfs
        ),
        "cg_surfs": sorted(cg_surfs),
        "z_vert": z_vert,
        "r_opt": r_opt_1,
        "r_mech": r_mech_1,
    }
    return gt


def run_test_b():
    print("\n" + "=" * 92)
    print("TEST B: 10-Lens Synthetic Vector PDF Round-Trip Stress Test (ONLY --oal passed)")
    print("=" * 92)

    gdb = LensBenchGlassDB()
    synth_dir = os.path.join(OUT_DIR, "synthetic_b")
    os.makedirs(synth_dir, exist_ok=True)

    rows = []
    hdr = (
        f"{'Lens':<32} {'Mode':<4} {'N':>5} {'STO':>3} {'ASPH':>4} {'ED':>3} {'CEM':>3} "
        f"{'THI(um) m/M':>13} {'R(%) m/M':>13} {'Asph(um) M':>10} {'CIR(um) M':>9} {'t(s)':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    for idx_l, fn in enumerate(TEST_B_LENSES):
        jpath = os.path.join(LENSBENCH_DIR, fn)
        lens, meta = load_lensbench_json(jpath, gdb=gdb)
        stem = fn[:-5]
        use_bezier = (idx_l % 2 == 1)  # Alternate polyline ('l') and cubic Bezier ('c')!
        pdf_path = os.path.join(synth_dir, f"{stem}.pdf")
        out_prefix = os.path.join(synth_dir, f"{stem}_ext")

        gt = render_synthetic_lens_pdf(lens, meta, pdf_path, use_bezier=use_bezier)

        t0 = time.perf_counter()
        ext = pve.extract_pdf_lens(
            pdf_path=pdf_path,
            oal_mm=gt["oal_mm"],
            quiet=True,
        )
        pve.export_json(ext, f"{out_prefix}_exact.json")
        pve.export_seq(ext, f"{out_prefix}_layout.seq")
        pve.export_overlay_png(ext, f"{out_prefix}_overlay.png", dpi=200)
        wall_s = time.perf_counter() - t0

        esurfs = ext["surfaces"]
        n_ok = (len(esurfs) == gt["ns"])
        sto_ok = (ext["summary"]["stop_surf"] == gt["istop"])
        ext_asph = [s["surf"] for s in esurfs if s["is_asph"]]
        ext_ed = [s["surf"] for s in esurfs if s["is_ed"]]
        ext_cem = [s["surf"] for s in esurfs if s["is_cem"]]
        asph_ok = (ext_asph == gt["asph_surfs"])
        ed_ok = (ext_ed == gt["ed_surfs"])
        cem_ok = (ext_cem == gt["cem_surfs"])

        thi_errs_um = []
        r_rel_errs_pct = []
        asph_sag_rms_um = []
        cir_errs_um = []

        if n_ok:
            thi = lens["thi"][:, 0]
            curv = lens["curv"]
            conic = lens["conic"]
            asph_arr = lens["asph"]
            for s in range(1, gt["ns"] + 1):
                es = esurfs[s - 1]
                if s < gt["ns"]:
                    thi_errs_um.append(abs(es["thi_mm"] - float(thi[s])) * 1e3)
                if s != gt["istop"]:
                    # On curved surfaces, rim-stripped CIR must recover exact optical r_opt;
                    # on plano surfaces (R=0), a vertical rim is colinear with the plane so drawn height == r_mech.
                    is_plano_s = (abs(curv[s - 1]) < 1e-10 and lens["is_asph"][s - 1] == 0)
                    cir_target = float(gt["r_mech"][s]) if is_plano_s else float(gt["r_opt"][s])
                    cir_errs_um.append(abs(es["cir_mm"] - cir_target) * 1e3)
                if s != gt["istop"] and s < gt["ns"] and s not in gt["cg_surfs"] and (s - 1) not in gt["cg_surfs"]:
                    if lens["is_asph"][s - 1] == 0:
                        c_gt = float(curv[s - 1])
                        if abs(c_gt) > 1e-9:
                            R_gt = 1.0 / c_gt
                            r_rel_errs_pct.append(abs(es["R_mm"] - R_gt) / abs(R_gt) * 100.0)
                    else:
                        # Compare fitted asphere sag directly against exact ground-truth prescription sag!
                        rmax = float(gt["r_opt"][s])
                        rgrid = np.linspace(-rmax, rmax, 201)
                        z_gt = eval_sag(rgrid, float(curv[s - 1]), float(conic[s - 1]), asph_arr[:, s - 1])
                        z_ext = eval_sag(rgrid, es["c_mm"], es.get("K", 0.0), es["asph"])
                        asph_sag_rms_um.append(float(np.sqrt(np.mean((z_ext - z_gt) ** 2))) * 1e3)

        rec = {
            "lens": stem,
            "mode": "bez" if use_bezier else "poly",
            "n_ext": len(esurfs),
            "n_gt": gt["ns"],
            "n_ok": n_ok,
            "sto_ok": sto_ok,
            "asph_ok": asph_ok,
            "asph_ext": ext_asph,
            "asph_gt": gt["asph_surfs"],
            "ed_ok": ed_ok,
            "ed_ext": ext_ed,
            "ed_gt": gt["ed_surfs"],
            "cem_ok": cem_ok,
            "cem_ext": ext_cem,
            "cem_gt": gt["cem_surfs"],
            "axis_offset_mm": round(ext["axis_offset_mm"], 5),
            "thi_med_um": float(np.median(thi_errs_um)) if thi_errs_um else None,
            "thi_max_um": float(np.max(thi_errs_um)) if thi_errs_um else None,
            "r_med_pct": float(np.median(r_rel_errs_pct)) if r_rel_errs_pct else None,
            "r_max_pct": float(np.max(r_rel_errs_pct)) if r_rel_errs_pct else None,
            "asph_med_um": float(np.median(asph_sag_rms_um)) if asph_sag_rms_um else None,
            "asph_max_um": float(np.max(asph_sag_rms_um)) if asph_sag_rms_um else None,
            "cir_med_um": float(np.median(cir_errs_um)) if cir_errs_um else None,
            "cir_max_um": float(np.max(cir_errs_um)) if cir_errs_um else None,
            "wall_s": round(wall_s, 3),
        }
        rows.append(rec)

        thi_s = f"{rec['thi_med_um']:.2f}/{rec['thi_max_um']:.2f}" if rec["thi_max_um"] is not None else "FAIL"
        r_s = f"{rec['r_med_pct']:.4f}/{rec['r_max_pct']:.4f}" if rec["r_max_pct"] is not None else "FAIL"
        a_s = f"{rec['asph_max_um']:.3f}" if rec["asph_max_um"] is not None else ("-" if not gt["asph_surfs"] else "FAIL")
        c_s = f"{rec['cir_max_um']:.2f}" if rec["cir_max_um"] is not None else "FAIL"
        print(
            f"{stem[:32]:<32} {rec['mode']:<4} {rec['n_ext']:>2}/{rec['n_gt']:<2} "
            f"{'OK' if sto_ok else 'NO':>3} {'OK' if asph_ok else 'NO':>4} "
            f"{'OK' if ed_ok else 'NO':>3} {'OK' if cem_ok else 'NO':>3} "
            f"{thi_s:>13} {r_s:>13} {a_s:>10} {c_s:>9} {rec['wall_s']:>5.2f}"
        )
        if not (n_ok and sto_ok and asph_ok and ed_ok and cem_ok):
            print(f"    MISMATCH DETAIL: asph={ext_asph} vs {gt['asph_surfs']} | ed={ext_ed} vs {gt['ed_surfs']} | cem={ext_cem} vs {gt['cem_surfs']} | sto={ext['summary']['stop_surf']} vs {gt['istop']}")

    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res_a = run_test_a()
    res_b = run_test_b()

    # Aggregate summary
    n_pass_a = sum(
        1 for r in res_a.values()
        if r["n_match"] and r["sto_match"] and r["asph_match"] and r["ed_match"] and r["cem_match"]
    )
    n_pass_b = sum(
        1 for r in res_b
        if r["n_ok"] and r["sto_ok"] and r["asph_ok"] and r["ed_ok"] and r["cem_ok"]
    )
    print("\n" + "=" * 92)
    print(f"OVERALL SUMMARY: Test A = {n_pass_a}/{len(res_a)} EXACT MATCH | Test B = {n_pass_b}/{len(res_b)} EXACT MATCH")
    if res_b and all(r["n_ok"] for r in res_b):
        all_thi_med = float(np.median([r["thi_med_um"] for r in res_b]))
        all_thi_max = float(np.max([r["thi_max_um"] for r in res_b]))
        all_r_med = float(np.median([r["r_med_pct"] for r in res_b]))
        all_r_max = float(np.max([r["r_max_pct"] for r in res_b]))
        asph_vals = [r["asph_max_um"] for r in res_b if r["asph_max_um"] is not None]
        all_a_med = float(np.median(asph_vals)) if asph_vals else 0.0
        all_a_max = float(np.max(asph_vals)) if asph_vals else 0.0
        avg_t = float(np.mean([r["wall_s"] for r in res_b]))
        print(
            f"Test B Aggregates: THI med/max = {all_thi_med:.3f} / {all_thi_max:.3f} um | "
            f"Sph R med/max = {all_r_med:.5f} / {all_r_max:.5f}% | "
            f"Asph sag RMS med/max = {all_a_med:.3f} / {all_a_max:.3f} um | "
            f"Mean runtime = {avg_t:.2f} s/PDF"
        )
    print("=" * 92)

    report_path = os.path.join(OUT_DIR, "roundtrip_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump({"test_a": res_a, "test_b": res_b}, fp, indent=2)
    print(f"Saved full report: {report_path}")


if __name__ == "__main__":
    main()
