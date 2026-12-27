"""outer_elements_gas.py -- paper 1, round 84 (Doron's question after round 83): what would an
explicit gas model of the 32 outer elements (9.3-13.3 um) buy, and are the outer elements needed for the
coarse sulfate mode or only for the other materials?

Everything is evaluated with the adopted model of reproduce/adopted_model_engine.py at the 20-km
tangent (Table 2: radiometric term, per-line scatter on the 15 gas-modeled elements, measured ACE
discrepancy term with Gaussian inter-element correlation; flat aerosol prior), heritage triplet included
unless stated. Thresholds are 3 sigma per 0.5-km shell (slant amplitude x rho), as in the paper.

 [1] baseline: band (47) and the 15 gas-modeled elements alone.
 [2] which outer elements carry the information: the 15 plus one outer sub-band, and the band minus one
     outer sub-band.
 [3] is the gain the second block of the background? Silica threshold with the gray-term parameters (A_g, v_g;
     round 127, formerly the coarse sulfate mode A_c, r_c, s_c) or the sulfate-mode parameters held known, with and
     without the outer elements; marginal 1-sigma of the background parameters with and without them.
 [4] tolerance: an extra gas-removal error added to the outer elements only, as a fraction f of each
     element's gas optical depth (independent between elements, or fully correlated across the outer
     band), and as a multiplier on the discrepancy term of the outer elements only.
 [5] proxy explicit gas model: one free scaling per gas (H2O, CO2, O3, HNO3, CFC-11, CFC-12, N2O, CH4)
     on the outer elements, Jacobian d(-ln<T>)/ds_g = <tau_g T>/<T> over the 0.01-um landscape curve
     (outputs/slant_od_landscape_curves.npz, 20-km tangent, mean optical depth, NOT line-resolved), flat
     or 10 % priors. A proxy of what retrieving the gases costs, not of what modeling them buys.
 [6] gas optical depth per outer element and per gas (same landscape), for the tolerance of [4].
 [7] the other materials (prescribed profile x rho, Table 4 convention) with and without the outer
     elements, profiles from outputs/restored_results_adopted_profiles.npz.

 [8] one or two channels of the visible/NIR triplet in place of the triplet (round 127).

Output: outputs/outer_elements_gas.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))
import adopted_model_engine as E  # noqa: E402

C = E.C
OUT = ROOT / "outputs/outer_elements_gas.json"
t0 = time.time()
ref = E.REF
el = E.band_el
win, outer = E.win, E.outer
IA = list(range(E.I_AER.start, E.I_AER.stop))           # sil and the background parameters
NAMES = C.names[E.I_AER.start:E.I_AER.stop]
S_BASE = ref.cov_mir()


def log(*a):
    print(*a, flush=True)


def solve(tm, idx, S_mir=None, triplet=True, extra_cols=None, extra_prior_sd=None, fix=(), vis_scale=1.0, tri_rows=None):
    """posterior covariance of the joint fit on MIR rows idx (+ triplet); extra nuisance columns on the 47 rows
    (zero on the triplet) with prior SDs extra_prior_sd (None = flat); 'fix' = aerosol parameters held known."""
    S_mir = tm.cov_mir() if S_mir is None else S_mir
    idx = np.asarray(idx)
    K = tm.K_mir[idx]; S = S_mir[np.ix_(idx, idx)]
    Kt = tm.K_tri; St = tm.S_tri * vis_scale ** 2
    Sa_inv = E.S_A_INV.copy()
    if extra_cols is not None:
        k = extra_cols.shape[1]
        K = np.hstack([K, extra_cols[idx]]); Kt = np.hstack([Kt, np.zeros((3, k))])
        Z = np.zeros((E.N_STATE + k,) * 2); Z[:E.N_STATE, :E.N_STATE] = Sa_inv
        for j in range(k):
            sd = None if extra_prior_sd is None else extra_prior_sd[j]
            Z[E.N_STATE + j, E.N_STATE + j] = 1.0 / (sd ** 2) if sd else 1.0 / E.AER_FLAT ** 2
        Sa_inv = Z
    for name in fix:                                        # held known: a very tight prior
        j = E.I_AER.start + NAMES.index(name)
        Sa_inv[j, j] = 1e24
    if triplet:
        if tri_rows is not None:                            # a subset of the visible/NIR triplet (section [8])
            tr = np.asarray(tri_rows); Kt = Kt[tr]; St = St[np.ix_(tr, tr)]
        K = np.vstack([K, Kt]); S = C._blockdiag(S, St)
    Sinv = np.linalg.inv(S)
    return np.linalg.inv(K.T @ Sinv @ K + Sa_inv)


def thr(tm, idx, **kw):
    return float(3.0 * np.sqrt(solve(tm, idx, **kw)[E.I_SIL, E.I_SIL]) * tm.rho)


ALL = np.arange(E.n_mir)
res = dict(script="reproduce/outer_elements_gas.py", round=84, tangent_km=20.0,
           outer_elements_um=el[outer].tolist())

# ---------------------------------------------------------------- [1] baseline
b_band, b_15 = thr(ref, ALL), thr(ref, win)
b_band_alone, b_15_alone = thr(ref, ALL, triplet=False), thr(ref, win, triplet=False)
res["baseline"] = dict(band_triplet=b_band, gasmodeled15_triplet=b_15, band_alone=b_band_alone, gasmodeled15_alone=b_15_alone)
log(f"[1] band {b_band:.4f}, 15 gas-modeled {b_15:.4f} Tg (with triplet); alone {b_band_alone:.4f} / {b_15_alone:.4f}")

# ---------------------------------------------------------------- [2] sub-bands
SUB = {"10.0-10.9": (9.95, 10.95), "11.0-11.9": (10.95, 11.95), "12.0-13.3": (11.95, 13.4)}
res["subbands"] = {}
for key, (lo, hi) in SUB.items():
    sb = np.array([k for k in outer if lo <= el[k] < hi])
    plus = np.r_[win, sb]; minus = np.array([k for k in ALL if k not in set(sb)])
    r = dict(n=int(len(sb)), centres_um=el[sb].tolist(),
             gasmodeled_plus_this=thr(ref, plus), band_minus_this=thr(ref, minus),
             gasmodeled_plus_this_alone=thr(ref, plus, triplet=False), band_minus_this_alone=thr(ref, minus, triplet=False))
    res["subbands"][key] = r
    log(f"[2] {key} ({r['n']} el): 15 + it {r['gasmodeled_plus_this']:.4f}, band - it {r['band_minus_this']:.4f} "
        f"(alone {r['gasmodeled_plus_this_alone']:.4f} / {r['band_minus_this_alone']:.4f})")
# cumulative from the ozone core outward
res["cumulative_outward"] = {}
for cut in (10.45, 10.95, 11.45, 11.95, 12.45, 13.4):
    idx = np.r_[win, [k for k in outer if el[k] < cut]]
    res["cumulative_outward"][f"{cut:.2f}"] = thr(ref, idx)
log("[2] cumulative outward: " + ", ".join(f"<{k} um {v:.4f}" for k, v in res["cumulative_outward"].items()))

# ---------------------------------------------------------------- [3] coarse mode
# round 127: the second block of the background is the gray term (A_g and its visible/NIR offset v_g), or, under
# SAIMON_BACKGROUND=two_sulfate_modes, the former coarse sulfate mode.
FINE = ("A_f", "r_f", "s_f")
COARSE = tuple(n for n in NAMES[1:] if n not in FINE)
res["coarse_mode"] = {"second_block_parameters": list(COARSE)}
for lab, fix in (("none", ()), ("coarse_known", COARSE), ("fine_known", FINE), ("coarse_and_fine_known", COARSE + FINE)):
    res["coarse_mode"][lab] = dict(band=thr(ref, ALL, fix=fix), gasmodeled15=thr(ref, win, fix=fix),
                                   band_alone=thr(ref, ALL, fix=fix, triplet=False), gasmodeled15_alone=thr(ref, win, fix=fix, triplet=False))
    r = res["coarse_mode"][lab]
    log(f"[3] {lab:22s}: band {r['band']:.4f}, 15 {r['gasmodeled15']:.4f} | alone: band {r['band_alone']:.4f}, 15 {r['gasmodeled15_alone']:.4f}")
post = {}
for lab, idx, trip in (("band_triplet", ALL, True), ("15_triplet", win, True), ("band_alone", ALL, False), ("15_alone", win, False)):
    Sh = solve(ref, idx, triplet=trip)
    sd = np.sqrt(np.diag(Sh))[IA]
    corr = Sh[E.I_SIL, IA] / (np.sqrt(Sh[E.I_SIL, E.I_SIL]) * sd)
    post[lab] = dict(sd={n: float(s) for n, s in zip(NAMES, sd)}, corr_with_silica={n: float(c) for n, c in zip(NAMES, corr)})
res["posterior_aerosol"] = post
for lab in post:
    log(f"[3] {lab:12s} 1-sigma: " + ", ".join(f"{n} {post[lab]['sd'][n]:.3g}" for n in NAMES[1:]) +
        " | corr(sil,.): " + ", ".join(f"{n} {post[lab]['corr_with_silica'][n]:+.2f}" for n in NAMES[1:]))

# ---------------------------------------------------------------- [6] gas OD per outer element and gas (landscape, 20 km)
land = np.load(ROOT / "outputs/slant_od_landscape_curves.npz")
wl = land["p1_wl"]; tot = land["p1_gas"]
GASES = ["h2o", "co2", "o3", "hno3", "cfc11", "cfc12", "n2o", "ch4"]
jac = np.zeros((E.n_mir, len(GASES)))
y_el = np.zeros(E.n_mir)
gas_od = {}
for k in outer:
    m = (wl >= el[k] - 0.05 - 1e-9) & (wl <= el[k] + 0.05 + 1e-9)
    T = np.exp(-tot[m])
    y_el[k] = -np.log(T.mean())
    for j, g in enumerate(GASES):
        jac[k, j] = float((land[f"p1_gas_{g}"][m] * T).mean() / T.mean())
gas_od = {f"{el[k]:.2f}": dict(total=float(y_el[k]), **{g: float(jac[k, j]) for j, g in enumerate(GASES)},
                              disc_sd=float(np.sqrt(S_BASE[k, k]))) for k in outer}
res["outer_gas_od"] = dict(note="element observable -ln<T> of the 20-km landscape (mean OD at 0.01 um, not line-resolved); "
                                "per gas: d(-ln<T>)/ds_g = <tau_g T>/<T>; disc_sd = sqrt of the adopted covariance diagonal",
                           per_element=gas_od)
dom = {g: float(jac[outer, j].sum()) for j, g in enumerate(GASES)}
log("[6] outer gas OD (sum over 32 elements, element observable): " + ", ".join(f"{g} {v:.3f}" for g, v in sorted(dom.items(), key=lambda x: -x[1])))
for k in outer[::4]:
    d = gas_od[f"{el[k]:.2f}"]
    top = sorted(((g, d[g]) for g in GASES), key=lambda x: -x[1])[:3]
    log(f"    {el[k]:.2f} um: y {d['total']:.3f}, disc sd {d['disc_sd']:.2e}; " + ", ".join(f"{g} {v:.3f}" for g, v in top))

# ---------------------------------------------------------------- [4] tolerance
res["tolerance"] = {"fraction_of_gas_od_independent": {}, "fraction_of_gas_od_correlated": {}, "outer_discrepancy_multiplier": {}}
for f in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    e = np.zeros(E.n_mir); e[outer] = f * y_el[outer]
    res["tolerance"]["fraction_of_gas_od_independent"][f"{f:g}"] = thr(ref, ALL, S_mir=S_BASE + np.diag(e ** 2))
    res["tolerance"]["fraction_of_gas_od_correlated"][f"{f:g}"] = thr(ref, ALL, S_mir=S_BASE + np.outer(e, e))
for mlt in (1.5, 2.0, 3.0, 5.0, 10.0):
    D = np.ones(E.n_mir); D[outer] = mlt
    res["tolerance"]["outer_discrepancy_multiplier"][f"{mlt:g}"] = thr(ref, ALL, S_mir=S_BASE * np.outer(D, D))
for key, v in res["tolerance"].items():
    log(f"[4] {key}: " + ", ".join(f"{k}: {x:.4f}" for k, x in v.items()))

# ---------------------------------------------------------------- [5] proxy explicit gas model
res["proxy_gas_columns"] = {}
for lab, sd in (("flat", None), ("prior_10pct", [0.1] * len(GASES)), ("prior_30pct", [0.3] * len(GASES))):
    res["proxy_gas_columns"][lab] = dict(band=thr(ref, ALL, extra_cols=jac, extra_prior_sd=sd),
                                         band_alone=thr(ref, ALL, extra_cols=jac, extra_prior_sd=sd, triplet=False))
    log(f"[5] 8 gas scalings on the outer elements, {lab}: band {res['proxy_gas_columns'][lab]['band']:.4f} "
        f"(alone {res['proxy_gas_columns'][lab]['band_alone']:.4f})")
Sh = solve(ref, ALL, extra_cols=jac)
res["proxy_gas_columns"]["flat_posterior_sd_of_scalings"] = {g: float(np.sqrt(Sh[E.N_STATE + j, E.N_STATE + j])) for j, g in enumerate(GASES)}
log("[5] posterior SD of the gas scalings (flat): " + ", ".join(f"{g} {v:.3g}" for g, v in res["proxy_gas_columns"]["flat_posterior_sd_of_scalings"].items()))

# ---------------------------------------------------------------- [7] other materials
prof = np.load(ROOT / "outputs/restored_results_adopted_profiles.npz", allow_pickle=True)
res["materials"] = {}
for mat in ("silica", "calcite", "dolomite", "alumina"):
    p = prof[f"{mat}:base"].item()
    tm = E.TangentModel(20e3, template=p["c"], template_outer=p["o"], template_trip=p["t"])
    S_tm = tm.cov_mir()
    r = dict(band=thr(tm, ALL, S_mir=S_tm), gasmodeled15=thr(tm, win, S_mir=S_tm),
             band_coarse_known=thr(tm, ALL, S_mir=S_tm, fix=COARSE), gasmodeled15_coarse_known=thr(tm, win, S_mir=S_tm, fix=COARSE),
             band_outer_disc_x3=thr(tm, ALL, S_mir=S_tm * np.outer(np.where(np.isin(ALL, outer), 3.0, 1.0), np.where(np.isin(ALL, outer), 3.0, 1.0))))
    res["materials"][mat] = r
    log(f"[7] {mat:8s}: band {r['band']:.3f}, 15 only {r['gasmodeled15']:.3f}; coarse known: band {r['band_coarse_known']:.3f}, "
        f"15 {r['gasmodeled15_coarse_known']:.3f}; outer discrepancy x3: {r['band_outer_disc_x3']:.3f}")

res["runtime_s"] = time.time() - t0
# ---------------------------------------------------------------- [8] one visible/NIR channel in place of the triplet
res["single_visible_channel"] = {}
for j, wl in enumerate(C.WL_TRIPLET_NM):
    res["single_visible_channel"][f"{wl:.0f}"] = dict(band=thr(ref, ALL, tri_rows=[j]), gasmodeled15=thr(ref, win, tri_rows=[j]))
    r = res["single_visible_channel"][f"{wl:.0f}"]
    log(f"[8] {wl:.0f} nm alone with the mid-infrared: band {r['band']:.4f}, 15 {r['gasmodeled15']:.4f}")
for (i, j) in ((0, 1), (0, 2), (1, 2)):
    key = f"{C.WL_TRIPLET_NM[i]:.0f}+{C.WL_TRIPLET_NM[j]:.0f}"
    res["single_visible_channel"][key] = dict(band=thr(ref, ALL, tri_rows=[i, j]), gasmodeled15=thr(ref, win, tri_rows=[i, j]))
    r = res["single_visible_channel"][key]
    log(f"[8] {key} nm with the mid-infrared: band {r['band']:.4f}, 15 {r['gasmodeled15']:.4f}")

OUT.write_text(json.dumps(res, indent=1))
log(f"archived -> {OUT.relative_to(ROOT)} ({res['runtime_s']:.0f} s)")
