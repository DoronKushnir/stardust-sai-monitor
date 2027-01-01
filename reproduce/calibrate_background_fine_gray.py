#!/usr/bin/env python3
"""Calibration of the undisturbed background: one fine sulfate mode and a gray term.

Round 127.  Rounds 21-126 described the 19-22 km composites of the 143
ACE-FTS occultations (20.1-25.0 N, June-August) with a fine and a coarse
sulfate mode whose 525-nm amplitudes sum to the matched GloSSAC slant optical
depth.  The coarse mode sat on the upper edge of its radius grid (1.5 um) and
is not a possible stratospheric sulfate population (its mass, its fall speed).
This script establishes what that component is and derives the calibration
that replaces it:

  1. the coarse-mode radius is not constrained: with the grid extended to
     8 um the anchor-constrained pair fit is equally good from 1.5 to 8 um,
     and a wavelength-independent (gray) term fits better than any of them;
  2. the gray term of an occultation is set by its cut-off altitude, the
     lowest tangent height at which the instrument still delivers a spectrum
     (the Sun is lost at an opaque cloud): occultations that reach below
     14 km carry little of it, those cut off at 18-20 km carry the most.  The
     difference of the two composites is flat from 2.45 to 12.2 um, the
     GloSSAC anchors of the two groups are equal, and the 1.02-um imager
     extinction in excess of GloSSAC follows the same split.  The gray term
     is therefore extinction by cloud within the instrument's field of view
     and not sulfate;
  3. on the occultations that reach below 14 km, a single fine mode at the
     full GloSSAC 525-nm amplitude describes the composite.  The mid-infrared
     fixes the mass per unit 525-nm extinction (a valley in the plane of
     median radius and width); the GloSSAC 452/525 and 1020/525 extinction
     ratios select the point on the valley.

Reads the shipped 19-22 km composite matrix (data/ace/revision20260909/
matrix_19_22.npz), the GloSSAC subset, the laboratory sulfuric-acid optical
constants (data/optics/h2so4_members/) and the per-occultation geometry file
data/ace_floor/ensemble_geometry.csv (occultation, latitude, longitude,
month, cut-off altitude, imager 1.02-um slant optical depth at 19-22 km).
That file is rebuilt from the ACE-FTS release extract when the extract is
present (fetch/README.md) and is read as shipped otherwise.

    python reproduce/calibrate_background_fine_gray.py

Output: outputs/ace_v52/background_fine_gray.json,
        figures/ace_gray_term.png (the cut-off dependence and the flat spectrum)
"""
import csv
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce" / "ace_floor"))
import revision_optics as RO                                    # noqa: E402
from revision_common import GRID, PRIM, regress, masks            # noqa: E402
from saimon.geometry import tangent_to_slant_paths                # noqa: E402
from saimon.glossac import GloSSACLoader                          # noqa: E402
from saimon.psd import LognormalPSD                               # noqa: E402
from saimon.sulfate_background import sulfate_solution_density_kg_m3  # noqa: E402

RO.HRI = ROOT / "data" / "optics" / "h2so4_members"
MATRIX = ROOT / "data" / "ace" / "revision20260909" / "matrix_19_22.npz"
EXTRACT = ROOT / "data" / "ace" / "v52_subset"
GEOM = ROOT / "data" / "ace_floor" / "ensemble_geometry.csv"
GLOSSAC = ROOT / "data" / "glossac" / "GloSSAC_V2.23_subset.nc"
OUT = ROOT / "outputs" / "ace_v52" / "background_fine_gray.json"
FIG = ROOT / "figures" / "ace_gray_term.png"
CACHE = ROOT / "cache" / "background_fine_gray_optics.npz"

WL = 1e4 / GRID
ALT = np.arange(0.0, 60001.0, 500.0)
RADII = [30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 170, 200, 250, 300]
SIGS = [1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2]
FINE = [(r, s) for r in RADII for s in SIGS]
COARSE = [(r, 1.8) for r in (700, 1000, 1500, 2000, 3000, 5000, 8000)]
MODES = FINE + COARSE
VIS = np.array([452.0, 525.0, 1020.0])
COLD = [m for m in RO.MEMBERS if m[2] <= 223]               # members at stratospheric temperatures
ADOPTED_MEMBER = "Lt65T223"                                 # the member of the adopted model (LM65T223 elsewhere)
EPOCH_MEMBER = {"quiet": "Lt65T223", "post_hunga": "Lt72T213"}  # post-Hunga: the 72 wt%, 213 K member (LM72T213 elsewhere)
# The solution density of each member is that of the forward model at the member's weight per cent and temperature
# (1621 kg m^-3 for 65 wt%, 223 K; 1718 for 72 wt%, 213 K).  Through round 138 a single rounded value of
# 1650 kg m^-3 was used for every member; it entered only the mass diagnostic, not the fits.
DENSITY_CONVENTION = "myhre_member"


def member_density_kg_m3(mem):
    return sulfate_solution_density_kg_m3(float(mem[1]), float(mem[2]))
CLEAN_BELOW_KM = 14.0                                       # 'deep' occultations: lowest spectrum below this altitude
TRUNC_ABOVE_KM = 18.0                                       # 'cut off' occultations: lowest spectrum at or above it
# The mid-infrared and the two GloSSAC color ratios constrain the effective radius of the fine mode and not its median
# radius and width separately (the valley printed by calibrate()).  The adopted point of the valley is the one with a
# median radius and width in the range of the in situ size distributions of the background; main() checks that it lies
# in the valley and the adopted-model robustness table carries the neighboring points.
REPRESENTATIVE = {"quiet": (60, 1.8), "post_hunga": (80, 1.8)}
FORMER_FINE = {"quiet": (60, 1.6), "post_hunga": (100, 1.5)}   # fine modes of the two-sulfate-mode calibration (rounds 21-126)
COLOR_TOL = 0.10                                            # both GloSSAC extinction ratios matched within this
EPOCHS = {"quiet": (2016.5, 2018.5), "post_hunga": (2022.1, 2023.5)}
CUT_BINS = [(0, 12), (12, 14), (14, 16), (16, 17), (17, 18), (18, 21)]
WINDOWS = [(2.3, 2.6), (3.4, 3.6), (3.9, 4.1), (4.6, 5.0), (5.5, 6.0), (7.0, 7.5), (8.0, 8.3), (8.75, 8.85),
           (9.0, 9.3), (10.2, 10.6), (11.0, 11.5), (12.0, 12.5)]


# ---------------------------------------------------------------- geometry file
def _imager_slant(occ, heights_km):
    f = EXTRACT / "imager" / f"{occ}_extinction-nirv5.2.asc.gz"
    if not f.exists():
        return np.nan
    rows = []
    for line in gzip.open(f, "rt").read().split("Aerosol extinction")[-1].splitlines():
        p = line.split()
        try:
            rows.append([float(p[0]), float(p[1])])
        except (ValueError, IndexError):
            pass
    a = np.array(rows)
    if len(a) < 5:
        return np.nan
    a = a[np.isfinite(a[:, 1]) & (a[:, 1] > -1)]
    prof = np.interp(ALT / 1000, a[:, 0], a[:, 1], left=0, right=0) / 1000
    return float(np.mean([c @ prof for c in tangent_to_slant_paths(np.asarray(heights_km, float) * 1e3, ALT)]))


def build_geometry(occs, heights):
    geo = {r["occultation_name"]: r for r in csv.DictReader(open(EXTRACT / "occultationlist.csv"))}
    with open(GEOM, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["occultation", "latitude", "longitude", "yyyymm", "cutoff_km", "imager_slant_od_1020"])
        for o, hh in zip(occs, heights):
            alts = []
            for p in (EXTRACT / "residual" / o).iterdir():
                try:
                    alts.append(float(p.name[:-3].split(".", 1)[1]) if p.name.endswith(".gz") else float(p.name.split(".", 1)[1]))
                except (ValueError, IndexError):
                    pass
            img = _imager_slant(o, hh)
            w.writerow([o, geo[o]["latitude"], geo[o]["longitude"], geo[o]["occultation_datetime"][:7].replace("-", ""),
                        f"{min(alts):.1f}", "" if not np.isfinite(img) else f"{img:.6f}"])


def load_geometry(occs):
    g = {r["occultation"]: r for r in csv.DictReader(open(GEOM))}
    f = lambda k: np.array([float(g[o][k]) if g[o][k] != "" else np.nan for o in occs])
    return dict(lat=f("latitude"), lon=f("longitude"), ym=f("yyyymm").astype(int), zmin=f("cutoff_km"),
                img=f("imager_slant_od_1020"))


# ---------------------------------------------------------------- optics
def _member(mem):
    """per mode: spectrum on GRID per unit 525-nm extinction; the three visible ratios; mass per 525-nm OD."""
    thin = np.r_[GRID[PRIM], GRID[~PRIM][::4]]
    wl = np.r_[VIS, 1e7 / thin] * 1e-9
    r = np.geomspace(1e-9, 150e-6, 1500); dr = np.gradient(r)
    w = np.array([LognormalPSD(a * 1e-9, s, n0_m3=1).dn_dr(r) * np.pi * r * r * dr for a, s in MODES])
    vol = np.array([np.sum(LognormalPSD(a * 1e-9, s, n0_m3=1).dn_dr(r) * 4 / 3 * np.pi * r ** 3 * dr) for a, s in MODES])
    mv = RO.ri_for(mem)(wl); cs = np.empty((len(MODES), len(wl)))
    for j, lam in enumerate(wl):
        cs[:, j] = w @ RO.batch_qext(2 * np.pi * r / lam, complex(mv[j]))
    return (RO.member_id(mem), np.array([np.interp(GRID, thin, c[3:] / c[1]) for c in cs]), cs[:, :3] / cs[:, 1:2],
            member_density_kg_m3(mem) * vol / cs[:, 1])


def library():
    if CACHE.exists():
        d = np.load(CACHE)
        if (list(d["modes"].ravel()) == list(np.array(MODES, float).ravel())
                and "density_convention" in d and str(d["density_convention"]) == DENSITY_CONVENTION):
            return dict(d)
    with Pool(min(6, len(COLD))) as p:
        res = p.map(_member, COLD)
    out = dict(modes=np.array(MODES, float), density_convention=np.array(DENSITY_CONVENTION))
    for k, spec, vis, mass in res:
        out[k + "_spec"] = spec; out[k + "_vis"] = vis; out[k + "_mass"] = mass
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


# ---------------------------------------------------------------- GloSSAC anchors
def glossac_slants(occs, heights, geo):
    """matched (month, latitude bin) GloSSAC slant optical depth of each occultation at its own tangent heights."""
    out = {}
    for w in (452, 525, 1020):
        d = GloSSACLoader(str(GLOSSAC)).load_raw_data(w)
        s = np.full(len(occs), np.nan)
        for i, hh in enumerate(heights):
            ti = int(np.argmin(np.abs(d["time"] - geo["ym"][i]))); li = int(np.argmin(np.abs(d["lat"] - geo["lat"][i])))
            prof = np.interp(ALT / 1000, d["alt"], np.ma.filled(d["ext"][ti, li, :], 0.0), left=0, right=0) / 1000
            if prof[41] <= 0:                 # channel absent at the 20.5-km level in this month
                continue
            s[i] = np.mean([c @ prof for c in tangent_to_slant_paths(np.asarray(hh, float) * 1e3, ALT)])
        out[w] = s
    return out


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def main():
    z = np.load(MATRIX, allow_pickle=True)
    M, years, occs, heights, sat = z["M"], z["years"], z["occs"].astype(str), z["heights"], z["sat"]
    # The geometry file is rebuilt only from a complete extract.  Without the imager files a rebuild would blank the
    # imager column of the stored file.
    if (EXTRACT / "occultationlist.csv").exists() and (EXTRACT / "imager").is_dir():
        build_geometry(occs, heights)
    geo = load_geometry(occs)
    lib = library()
    members = [RO.member_id(m) for m in COLD]
    _, C = regress(M); strict, _ = masks(C, sat); A = C[-1]
    sl = glossac_slants(occs, heights, geo)
    c525 = sl[525]
    Y = M - A
    res = dict(sample=dict(n=int(len(occs)), n_strict_bins=int(strict.sum()),
                           n_monsoon_sector_30_110E=int(((geo["lon"] >= 30) & (geo["lon"] <= 110)).sum()),
                           latitude_range=[float(geo["lat"].min()), float(geo["lat"].max())]),
               conventions=dict(clean_below_km=CLEAN_BELOW_KM, truncated_from_km=TRUNC_ABOVE_KM, color_tolerance=COLOR_TOL,
                                fine_grid_radii_nm=RADII, fine_grid_sigmas=SIGS, cold_members=members,
                                coarse_radii_nm=[c[0] for c in COARSE],
                                solution_density=DENSITY_CONVENTION))
    imode = {m: k for k, m in enumerate(MODES)}

    def spec(mem, mode):
        return lib[mem + "_spec"][imode[mode]]

    def per_occ(S, idx):
        """pinned (fine at the anchor, gray free) and free (both free) fits of each occultation in idx."""
        gp, r2p, Ff, gf, r2f = [], [], [], [], []
        for i in idx:
            m = strict & np.isfinite(Y[i]); y = Y[i][m]; c = c525[i]
            rr = y - c * S[m]; g = max(float(rr.mean()), 0.0)
            gp.append(g); r2p.append(np.mean((rr - g) ** 2))
            co = nnls(np.column_stack([S[m], np.ones(m.sum())]), y)[0]
            Ff.append(co[0]); gf.append(co[1]); r2f.append(np.mean((co[0] * S[m] + co[1] - y) ** 2))
        return np.array(gp), float(np.sqrt(np.mean(r2p))), np.array(Ff), np.array(gf), float(np.sqrt(np.mean(r2f)))

    # ---- 3 (done first: the adopted mode is used by 1 and 2). colour-constrained fine mode on the deep occultations
    def calibrate(sel, label, rep=None, member=ADOPTED_MEMBER):
        idx = np.where(sel)[0]
        R1020 = float(np.nanmedian(sl[1020][idx] / c525[idx]))
        n452 = int(np.isfinite(sl[452][idx]).sum())
        R452 = float(np.nanmedian(sl[452][idx] / c525[idx])) if n452 >= 3 else None
        recs = []
        for mem in members:
            for mode in FINE:
                gp, rp, Ff, gf, rf = per_occ(spec(mem, mode), idx)
                k = imode[mode]
                recs.append(dict(member=mem, r_nm=mode[0], sigma=mode[1], rms_pinned=rp, rms_free=rf,
                                 gray_over_anchor=float(np.median(gp / c525[idx])),
                                 fine_over_anchor_free=float(np.median(Ff / c525[idx])),
                                 gray_over_anchor_free=float(np.median(gf / c525[idx])),
                                 ratio_1020=float(lib[mem + "_vis"][k, 2]), ratio_452=float(lib[mem + "_vis"][k, 0]),
                                 mass_g_m2_per_od=float(lib[mem + "_mass"][k] * 1e3)))
        for r in recs:
            r["r_eff_nm"] = float(r["r_nm"] * np.exp(2.5 * np.log(r["sigma"]) ** 2))
            dev = [r["fine_over_anchor_free"], r["ratio_1020"] / R1020] + ([r["ratio_452"] / R452] if R452 else [])
            r["match"] = float(np.sqrt(np.mean(np.log(dev) ** 2)))      # rms log deviation of the amplitude and color ratios
        best_shape = min(recs, key=lambda r: r["rms_free"])
        own = [r for r in recs if r["member"] == member]
        floor = min(r["rms_free"] for r in own)
        adopted = min([r for r in own if r["rms_free"] <= 1.05 * floor], key=lambda r: r["match"])
        def within(r):
            return (abs(r["fine_over_anchor_free"] - 1) <= COLOR_TOL and abs(r["ratio_1020"] / R1020 - 1) <= COLOR_TOL
                    and (R452 is None or abs(r["ratio_452"] / R452 - 1) <= COLOR_TOL))
        valley = sorted([r for r in own if within(r) and r["rms_free"] <= 1.05 * floor], key=lambda r: r["r_nm"])
        flat = [r for r in own if r["rms_free"] <= 1.05 * floor]
        print(f"\n{label}: n = {len(idx)}, anchor median {np.median(c525[idx]):.3f}, GloSSAC 1020/525 = {R1020:.3f}, "
              f"452/525 = {R452 if R452 is None else round(R452, 3)} (n = {n452})")
        for nm, r in (("best spectral shape, any member", best_shape), (f"best match ({member})", adopted)):
            print(f"  {nm:32s} {r['member']:9s} {r['r_nm']:3d} nm, sigma {r['sigma']:.1f} (r_eff {r['r_eff_nm']:.0f} nm): rms free "
                  f"{r['rms_free']*1e3:.2f}e-3, fine/anchor {r['fine_over_anchor_free']:.2f}, gray/anchor pinned "
                  f"{r['gray_over_anchor']:.3f} free {r['gray_over_anchor_free']:.3f}, 1020/525 {r['ratio_1020']/R1020:.2f} G, 452/525 "
                  f"{(r['ratio_452']/R452 if R452 else np.nan):.2f} G, mass {r['mass_g_m2_per_od']:.3f} g m-2 per OD, match {r['match']:.3f}")
        print(f"  {len(flat)} of {len(own)} modes have a spectral rms within 5 % of the best ({floor*1e3:.2f}e-3); of these, amplitude "
              f"and both colors within {COLOR_TOL:.0%}: " + ", ".join(f"{r['r_nm']}/{r['sigma']}" for r in valley)
              + (f"; r_eff {min(r['r_eff_nm'] for r in valley):.0f}-{max(r['r_eff_nm'] for r in valley):.0f} nm" if valley else ""))
        if rep is not None:
            adopted = next(r for r in own if (r["r_nm"], r["sigma"]) == rep)
            adopted["in_valley"] = bool(within(adopted) and adopted["rms_free"] <= 1.05 * floor)
            r = adopted
            print(f"  representative {r['r_nm']} nm, sigma {r['sigma']} (r_eff {r['r_eff_nm']:.0f} nm), in the valley: {r['in_valley']}; "
                  f"rms free {r['rms_free']*1e3:.2f}e-3, fine/anchor {r['fine_over_anchor_free']:.2f}, gray/anchor pinned "
                  f"{r['gray_over_anchor']:.3f} free {r['gray_over_anchor_free']:.3f}, 1020/525 {r['ratio_1020']/R1020:.2f} G, "
                  f"452/525 {(r['ratio_452']/R452 if R452 else np.nan):.2f} G, mass {r['mass_g_m2_per_od']:.3f} g m-2 per OD")
        same = {m: next(r for r in recs if r["member"] == m and (r["r_nm"], r["sigma"]) == (adopted["r_nm"], adopted["sigma"]))
                for m in members}
        return dict(member=member, n=int(len(idx)), anchor_median=float(np.median(c525[idx])), glossac_ratio_1020=R1020,
                    glossac_ratio_452=R452, n_with_452=n452, best_shape=best_shape, adopted=adopted,
                    n_modes=len(own), n_modes_flat_rms=len(flat), rms_free_floor=floor,
                    valley=[dict(r_nm=r["r_nm"], sigma=r["sigma"], r_eff_nm=r["r_eff_nm"], match=r["match"],
                                 mass_g_m2_per_od=r["mass_g_m2_per_od"]) for r in valley],
                    members_at_adopted_mode={m: dict(rms_free=v["rms_free"], fine_over_anchor_free=v["fine_over_anchor_free"])
                                             for m, v in same.items()})

    zmin = geo["zmin"]
    clean = zmin < CLEAN_BELOW_KM; trunc = zmin >= TRUNC_ABOVE_KM
    cal = dict(deep=calibrate(clean, f"deep occultations (cut-off below {CLEAN_BELOW_KM:g} km), all years", REPRESENTATIVE["quiet"]))
    for e, (y0, y1) in EPOCHS.items():
        s = (years >= y0) & (years <= y1)
        cal[e + "_deep"] = calibrate(s & (zmin < 16.0), f"{e} epoch {y0}-{y1}, cut-off below 16 km", member=EPOCH_MEMBER[e])
        cal[e + "_all"] = calibrate(s, f"{e} epoch {y0}-{y1}, all occultations", REPRESENTATIVE[e], member=EPOCH_MEMBER[e])
    res["calibration"] = cal
    ad = cal["deep"]["adopted"]
    S_ad = spec(ADOPTED_MEMBER, (ad["r_nm"], ad["sigma"]))

    # ---- 1. the coarse-mode radius is not constrained
    scan = {}
    for e, (y0, y1) in EPOCHS.items():
        s = (years >= y0) & (years <= y1)
        tau = np.nanmedian(M[s], axis=0); d = tau - A; m = strict & np.isfinite(d); c = float(np.median(c525[s]))
        mem = EPOCH_MEMBER[e]; S_e = spec(mem, REPRESENTATIVE[e])
        row = {}; old_fine = spec(mem, FORMER_FINE[e])
        for mode in COARSE:
            Sc = spec(mem, mode)
            # amplitudes t, c - t >= 0 that sum to the anchor: one bounded parameter
            diff = old_fine[m] - Sc[m]
            t = float(np.clip(diff @ (d[m] - c * Sc[m]) / (diff @ diff), 0.0, c))
            row[str(mode[0])] = dict(rms=rms(t * old_fine[m] + (c - t) * Sc[m] - d[m]), coarse_share=(c - t) / c)
        g = max(float(np.mean(d[m] - c * old_fine[m])), 0.0)
        gray_old = dict(rms=rms(c * old_fine[m] + g - d[m]), gray_od=g, gray_over_anchor=g / c)
        g2 = max(float(np.mean(d[m] - c * S_e[m])), 0.0)
        gray_new = dict(rms=rms(c * S_e[m] + g2 - d[m]), gray_od=g2, gray_over_anchor=g2 / c)
        co = nnls(np.column_stack([S_e[m], np.ones(m.sum())]), d[m])[0]
        scan[e] = dict(n=int(s.sum()), anchor=c, member=mem, fine_mode=list(REPRESENTATIVE[e]), former_fine_mode=list(FORMER_FINE[e]), pair_former_fine_plus_coarse=row, former_fine_plus_gray=gray_old,
                       adopted_fine_plus_gray=gray_new,
                       adopted_fine_free_plus_gray=dict(fine_over_anchor=float(co[0] / c), gray_od=float(co[1]),
                                                        rms=rms(co[0] * S_e[m] + co[1] - d[m])))
        print(f"\n{e}: n = {s.sum()}, anchor {c:.3f}; pair rms [1e-3] by coarse radius: "
              + ", ".join(f"{k} nm {v['rms']*1e3:.2f}" for k, v in row.items())
              + f"; former fine mode + gray {gray_old['rms']*1e3:.2f} (g = {g:.4f}); adopted fine + gray {gray_new['rms']*1e3:.2f} "
              f"(g = {g2:.4f}, {g2/c:.3f} of the anchor)")
    res["coarse_radius_scan"] = scan

    # ---- 2. the gray term and the cut-off altitude
    gp, rp, Ff, gf, rf = per_occ(S_ad, np.arange(len(occs)))
    rho = lambda a, b: [float(v) for v in spearmanr(a, b, nan_policy="omit")]
    bins = []
    for lo, hi in CUT_BINS:
        s = (zmin >= lo) & (zmin < hi)
        if s.sum():
            bins.append(dict(cutoff_km=[lo, hi], n=int(s.sum()), gray_od_median=float(np.median(gp[s])),
                             gray_over_anchor_median=float(np.median(gp[s] / c525[s])),
                             fine_over_anchor_free_median=float(np.median(Ff[s] / c525[s]))))
    tc, tt = np.nanmedian(M[clean], axis=0), np.nanmedian(M[trunc], axis=0)
    m = strict & np.isfinite(tc) & np.isfinite(tt); dd = (tt - tc)[m]
    wins = []
    for a, b in WINDOWS:
        mm = m & (WL >= a) & (WL < b)
        if mm.sum():
            wins.append(dict(window_um=[a, b], n_bins=int(mm.sum()), difference=float((tt - tc)[mm].mean())))
    img_ex = geo["img"] - sl[1020]
    res["gray_term"] = dict(
        fine_mode=[ad["r_nm"], ad["sigma"]], member=ADOPTED_MEMBER,
        per_occultation=dict(gray_od_median=float(np.median(gp)), gray_od_p10_p90=[float(np.percentile(gp, 10)), float(np.percentile(gp, 90))],
                             gray_over_anchor_median=float(np.median(gp / c525)),
                             fine_over_anchor_free_median=float(np.median(Ff / c525)),
                             spearman_fine_free_vs_glossac=rho(Ff, c525), spearman_gray_vs_glossac=rho(gp, c525),
                             spearman_gray_vs_year=rho(gp, years), spearman_gray_vs_cutoff=rho(gp, zmin)),
        by_cutoff=bins,
        deep_vs_cut_off=dict(n_deep=int(clean.sum()), n_cut_off=int(trunc.sum()),
                             anchor_deep=float(np.median(c525[clean])), anchor_cut_off=float(np.median(c525[trunc])),
                             difference_mean=float(dd.mean()), difference_sd=float(dd.std()), n_bins=int(m.sum()),
                             difference_slope_per_1000cm=float(np.polyfit(GRID[m], dd, 1)[0] * 1000),
                             windows=wins, wavelength_range_um=[float(WL[m].min()), float(WL[m].max())],
                             imager_n=[int(np.isfinite(img_ex[clean]).sum()), int(np.isfinite(img_ex[trunc]).sum())],
                             imager_minus_glossac_1020_deep=float(np.nanmedian(img_ex[clean])),
                             imager_minus_glossac_1020_cut_off=float(np.nanmedian(img_ex[trunc])),
                             gray_od_deep=float(np.median(gp[clean])), gray_od_cut_off=float(np.median(gp[trunc]))))
    g = res["gray_term"]
    print(f"\nper occultation, adopted fine mode pinned at the anchor: gray OD median {g['per_occultation']['gray_od_median']:.4f} "
          f"(10-90 %: {g['per_occultation']['gray_od_p10_p90'][0]:.4f}-{g['per_occultation']['gray_od_p10_p90'][1]:.4f}); "
          f"Spearman gray vs cut-off {g['per_occultation']['spearman_gray_vs_cutoff'][0]:.2f}, vs GloSSAC "
          f"{g['per_occultation']['spearman_gray_vs_glossac'][0]:.2f}, vs year {g['per_occultation']['spearman_gray_vs_year'][0]:.2f}; "
          f"fine (free) vs GloSSAC {g['per_occultation']['spearman_fine_free_vs_glossac'][0]:.2f}, median ratio "
          f"{g['per_occultation']['fine_over_anchor_free_median']:.2f}")
    for b in bins:
        print(f"  cut-off {b['cutoff_km'][0]:2d}-{b['cutoff_km'][1]:2d} km: n = {b['n']:3d}, gray OD {b['gray_od_median']:.4f} "
              f"({b['gray_over_anchor_median']:.3f} of the anchor), fine/anchor (free) {b['fine_over_anchor_free_median']:.2f}")
    dv = g["deep_vs_cut_off"]
    print(f"  deep (n = {dv['n_deep']}) vs cut off (n = {dv['n_cut_off']}): composite difference {dv['difference_mean']:.4f} +- "
          f"{dv['difference_sd']:.4f} over {dv['n_bins']} bins ({dv['wavelength_range_um'][0]:.2f}-{dv['wavelength_range_um'][1]:.2f} um), "
          f"windows {min(w['difference'] for w in wins):.4f}-{max(w['difference'] for w in wins):.4f}; anchors {dv['anchor_deep']:.3f} / "
          f"{dv['anchor_cut_off']:.3f}; imager minus GloSSAC at 1.02 um {dv['imager_minus_glossac_1020_deep']:+.4f} / "
          f"{dv['imager_minus_glossac_1020_cut_off']:+.4f}")

    ph = cal["post_hunga_all"]["adopted"]
    assert ad["in_valley"] and ph["in_valley"], "a representative mode has left the valley"
    res["adopted"] = dict(
        quiet=dict(r_nm=ad["r_nm"], sigma=ad["sigma"], member=ADOPTED_MEMBER, gray_fraction=round(ad["gray_over_anchor"], 2),
                   gray_fraction_measured=ad["gray_over_anchor"]),
        post_hunga=dict(r_nm=ph["r_nm"], sigma=ph["sigma"], member=EPOCH_MEMBER["post_hunga"], gray_fraction=round(ph["gray_over_anchor"], 2),
                        gray_fraction_measured=ph["gray_over_anchor"]),
        cloud_affected_gray_fraction=round(scan["quiet"]["adopted_fine_plus_gray"]["gray_over_anchor"], 2))
    print("\nadopted:", json.dumps(res["adopted"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT}")

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 14,
                         "ytick.labelsize": 14})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    a = ax[0]
    a.plot(zmin, gp, "o", ms=5, color="0.35", mec="none", alpha=0.8)
    for b in bins:
        a.plot([max(b["cutoff_km"][0], np.nanmin(zmin) - 0.5), b["cutoff_km"][1]], [b["gray_od_median"]] * 2, color="C3", lw=2.6)
    a.set_xlim(np.nanmin(zmin) - 1.0, 21.5)
    a.set_xlabel("cut-off altitude [km]"); a.set_ylabel("gray slant optical depth")
    a.set_ylim(0, None); a.text(0.03, 0.93, "(a)", transform=a.transAxes)
    a = ax[1]
    o = np.argsort(WL[m])
    a.plot(WL[m][o], (tt - tc)[m][o], ".", ms=4, color="0.35")
    a.axhline(dv["difference_mean"], color="C3", lw=1.8)
    a.set_xlabel(r"wavelength [$\mu$m]"); a.set_ylabel("slant optical depth difference")
    a.set_ylim(0, 2 * dv["difference_mean"]); a.text(0.03, 0.93, "(b)", transform=a.transAxes)
    fig.tight_layout(); fig.savefig(FIG, dpi=300); print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
