"""
referee17_background_objective.py -- checks of the background-mode selection and of the gray term (referee report
17, comment 4).  The functions and constants of reproduce/calibrate_background_fine_gray.py are imported, not copied;
that script and its archive (outputs/ace_v52/background_fine_gray.json) are not modified.

  1. Objective of the mode selection on the 45 deep occultations, adopted member only (170 modes):
       per_occultation  each occultation fitted separately with nonnegative sulfate and gray amplitudes; score = square
                        root of the mean over occultations of the mean squared residual (the archived procedure);
       composite        the same fit on the median composite of the 45 (the referee's alternative).
     For both: best score, number of modes within 5 % of it, modes that also pass the anchor and color cuts.
  2. High-minus-deep composite difference: the archived spectral standard deviation over the trusted bins (flatness)
     and a sampling interval from resampling the occultations of each group (N_BOOT draws, seed SEED).
  3. Group counts (18 to below 21 km against at or above 18 km) and the 452-nm matches.
  4. Effective radius r_med exp(2.5 ln^2 sigma), sulfate mass per unit 525-nm optical depth and extinction in the
     8.80-um element per unit 525-nm extinction of the adopted modes and of the (100 nm, 1.6) comparison mode.

Reads the shipped composite matrix, geometry file, GloSSAC subset and optical constants; no ACE extract is needed and
the shipped geometry file is not rebuilt.  The Mie library is computed for the adopted member only (in memory).

Output: outputs/ace_v52/referee17_background_objective.json.   Run (~2 min):
    python reproduce/referee17_background_objective.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
import calibrate_background_fine_gray as C                      # noqa: E402
from revision_common import GRID, regress, masks                # noqa: E402
import revision_optics as RO                                    # noqa: E402

OUT = ROOT / "outputs" / "ace_v52" / "referee17_background_objective.json"
N_BOOT, SEED = 2000, 17
ELEMENT_UM = (8.75, 8.85)


def main():
    z = np.load(C.MATRIX, allow_pickle=True)
    M, occs, sat = z["M"], z["occs"].astype(str), z["sat"]
    heights = z["heights"]
    geo = C.load_geometry(occs)                                 # the shipped file, read only
    _, Cc = regress(M); strict, _ = masks(Cc, sat); A = Cc[-1]
    sl = C.glossac_slants(occs, heights, geo)
    c525 = sl[525]
    Y = M - A
    zmin = geo["zmin"]
    clean, trunc = zmin < C.CLEAN_BELOW_KM, zmin >= C.TRUNC_ABOVE_KM
    idx = np.where(clean)[0]

    mem = next(m for m in C.COLD if RO.member_id(m) == C.ADOPTED_MEMBER)
    _, spec, vis, mass = C._member(mem)
    imode = {m: k for k, m in enumerate(C.MODES)}
    R1020 = float(np.nanmedian(sl[1020][idx] / c525[idx]))
    n452 = int(np.isfinite(sl[452][idx]).sum())
    R452 = float(np.nanmedian(sl[452][idx] / c525[idx]))

    # ---- 1. the two objectives
    tau = np.nanmedian(M[clean], axis=0); d = tau - A
    mc = strict & np.isfinite(d); canchor = float(np.median(c525[idx]))
    recs = []
    for mode in C.FINE:
        S = spec[imode[mode]]
        r2, Ff = [], []
        for i in idx:
            m = strict & np.isfinite(Y[i]); y = Y[i][m]
            co = nnls(np.column_stack([S[m], np.ones(m.sum())]), y)[0]
            Ff.append(co[0]); r2.append(np.mean((co[0] * S[m] + co[1] - y) ** 2))
        co = nnls(np.column_stack([S[mc], np.ones(mc.sum())]), d[mc])[0]
        k = imode[mode]
        recs.append(dict(mode=mode, rms_per_occ=float(np.sqrt(np.mean(r2))),
                         amp_per_occ=float(np.median(np.array(Ff) / c525[idx])),
                         rms_composite=C.rms(co[0] * S[mc] + co[1] - d[mc]), amp_composite=float(co[0] / canchor),
                         c1020=float(vis[k, 2] / R1020), c452=float(vis[k, 0] / R452)))

    def select(rk, ak):
        floor = min(r[rk] for r in recs)
        flat = [r for r in recs if r[rk] <= 1.05 * floor]
        tol = C.COLOR_TOL
        val = [r for r in flat if abs(r[ak] - 1) <= tol and abs(r["c1020"] - 1) <= tol and abs(r["c452"] - 1) <= tol]
        best = min(recs, key=lambda r: r[rk])
        return dict(best_rms=floor, best_mode=list(best["mode"]), n_modes=len(recs), n_within_5pct=len(flat),
                    after_anchor_and_color_cuts=[list(r["mode"]) for r in sorted(val, key=lambda r: r["mode"][0])])
    res = dict(script="reproduce/referee17_background_objective.py", member=C.ADOPTED_MEMBER,
               library=dict(n_members=len(RO.MEMBERS), n_cold_members=len(C.COLD),
                            cold_members=[RO.member_id(m) for m in C.COLD]),
               deep=dict(n=int(len(idx)), n_with_452=n452, glossac_ratio_1020=R1020, glossac_ratio_452=R452),
               objective=dict(per_occultation=select("rms_per_occ", "amp_per_occ"),
                              composite=select("rms_composite", "amp_composite")))

    # ---- 2. the high-minus-deep difference: flatness and sampling interval
    tc, tt = np.nanmedian(M[clean], axis=0), np.nanmedian(M[trunc], axis=0)
    m = strict & np.isfinite(tc) & np.isfinite(tt); dd = (tt - tc)[m]
    rng = np.random.default_rng(SEED)
    ic, it = np.where(clean)[0], np.where(trunc)[0]
    boot = np.empty(N_BOOT)
    with np.errstate(all="ignore"):
        for b in range(N_BOOT):
            a = np.nanmedian(M[rng.choice(ic, len(ic))][:, m], axis=0)
            t = np.nanmedian(M[rng.choice(it, len(it))][:, m], axis=0)
            boot[b] = np.nanmean(t - a)
    res["high_minus_deep"] = dict(n_deep=int(clean.sum()), n_cut_off=int(trunc.sum()), n_bins=int(m.sum()),
                                  difference_mean=float(dd.mean()), spectral_sd_over_bins=float(dd.std()),
                                  bootstrap_sd=float(boot.std(ddof=1)),
                                  bootstrap_ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])], n_boot=N_BOOT, seed=SEED)

    # ---- 3. counts
    res["counts"] = dict(n_cutoff_18_to_below_21=int(((zmin >= 18) & (zmin < 21)).sum()), n_cutoff_at_or_above_18=int(trunc.sum()),
                         n_cutoff_at_or_above_21=int((zmin >= 21).sum()), cutoff_max_km=float(np.nanmax(zmin)),
                         n_cutoff_below_14=int(clean.sum()), n_cutoff_below_12=int((zmin < 12).sum()))

    # ---- 4. effective radius, mass and 8.80-um extinction per unit 525-nm extinction
    el = (C.WL >= ELEMENT_UM[0]) & (C.WL < ELEMENT_UM[1])
    modes = {}
    for mode in ((60, 1.8), (80, 1.8), (100, 1.6)):
        k = imode[mode]
        modes[f"{mode[0]}_{mode[1]}"] = dict(r_eff_nm=float(mode[0] * np.exp(2.5 * np.log(mode[1]) ** 2)),
                                             mass_g_m2_per_od525=float(mass[k] * 1e3),
                                             ext_880_per_ext_525=float(spec[k][el].mean()))
    a, b = modes["60_1.8"], modes["100_1.6"]
    res["modes"] = dict(member=C.ADOPTED_MEMBER, element_um=list(ELEMENT_UM), **modes,
                        ratio_60_1p8_over_100_1p6=dict(r_eff=a["r_eff_nm"] / b["r_eff_nm"],
                                                       mass_per_od525=a["mass_g_m2_per_od525"] / b["mass_g_m2_per_od525"],
                                                       ext_880_per_ext_525=a["ext_880_per_ext_525"] / b["ext_880_per_ext_525"]))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
