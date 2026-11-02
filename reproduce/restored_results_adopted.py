"""restored_results_adopted.py -- round 81 (paper 1, Doron 31 Oct 2026): the results that existed
only in the retired diagonal-floor scenario, recomputed under the ADOPTED measurement model (the joint
element-observable retrieval of reproduce/adopted_model_engine.py: 47 design elements + heritage
triplet, full covariance of Table 1, 46-parameter state, flat aerosol prior), at 20 km.

  A. sulfate shells of 1 and 3 times the silica mass (threshold per Tg of silica; the 0.1/0.3 rows of
     adopted_robustness are recomputed as the reproduction check);
  B. the calcium-carbonate-core / amorphous-silica-shell composite (CompositeLayer of
     sensitivity_composite_particle, calcite core in the orientation-averaged optics, convention b,
     per Tg of total particle mass; f_sil = 0 ... 1, the silica endpoint reproduces 0.119 Tg);
  C. the optical-constant perturbations of the four materials (imaginary index x0.8 / x1.2 across the band,
     tabulation shifted by +-0.05 um; materials_uniaxial PerturbedRI / ConventionRI(b)), with the
     per-shell template convention of farir_adopted (base values reproduce Table 4);
  D. the readability of the agglomeration state: a mixing parameter a_agg from the monomer spectrum (a=0)
     to the 8 Tg/yr equilibrium spectrum of Lederer (2026) (a=1) added as a column scaled by the silica
     amplitude; sigma(a_agg) for a per-shell silica mass M;
  E. channel choices under the adopted covariance: a single 0.1-um element at 8.80 um (with its gas state and
     priors) beside the triplet, the baseline (+1021, 1250) and the extended (+869) visible/NIR rosters,
     with the six sulfate parameters free, with the coarse mode fixed (single-mode background) and with the
     two mode amplitudes tied; a 3.8-um continuum element (aerosol columns and the measured ACE-FTS
     full-element scatter at 3.8 um, as the outer elements) beside the triplet and the extended roster,
     against the extended roster plus the window; 16 idealized log-spaced visible/NIR channels (4 %
     fractional errors without the SNR floor, the definition of Sect. 2.3) with and without one channel moved to 4.0 um.
  Materials and composite use the prescribed profile times rho (the convention of Table 4).

Run from the repo root (about 1 h of Mie integrals in 6 processes):
  python reproduce/restored_results_adopted.py
Writes outputs/restored_results_adopted.json (+ _profiles.npz cache).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

OUT = ROOT / "outputs/restored_results_adopted.json"
CACHE = ROOT / "outputs/restored_results_adopted_profiles.npz"
ROB_CACHE = ROOT / "outputs/adopted_robustness_profiles.npz"
ATLAS = ROOT / "data/ace_floor/w0p1/atlas.json"
MU_COAT = (0.1, 0.3, 1.0, 3.0)
F_SIL = (0.0, 0.25, 0.5, 0.75, 1.0)
MATS = ("silica", "calcite", "dolomite", "alumina")
PERTS = [("base", {}), ("k_x0.8", dict(kscale=0.8)), ("k_x1.2", dict(kscale=1.2)),
         ("shift_-0.05um", dict(shift_um=-0.05)), ("shift_+0.05um", dict(shift_um=+0.05))]
WL_VIS_EXTRA_NM = np.array([869.0, 1021.0, 1250.0])
WL_LOG16_NM = np.geomspace(385.0, 1550.0, 16)
WL_CONT_NM = np.array([3800.0, 4000.0])
PHI_ROSTER = {448.0: 0.040, 756.0: 0.032, 869.0: 0.040, 1021.0: 0.045, 1250.0: 0.063, 1544.0: 0.088}   # calibrated_background_thresholds.PHI
WT, TK = 65.0, 223.0


def log(*a):
    print(*a, flush=True)


def _profiles(layer, lam_c, lam_o, wl_t):
    return (layer.extinction_profile_m1(lam_c * 1e-6), layer.extinction_profile_m1(lam_o * 1e-6), layer.extinction_profile_m1(wl_t * 1e-9))


def build(job):
    t0 = time.time()
    import element_observable_closure as C
    import calibrated_background_thresholds as cbt
    from saimon.sai import create_silica_sai_layer, SILICA_DENSITY_KG_M3
    from saimon.materials import SilicaRefractiveIndex
    lam_c, lam_o, wl_t = C.lam_coarse, C.lam_outer, C.WL_TRIPLET_NM
    ri_kp = SilicaRefractiveIndex(str(ROOT / "data/optics/SiO2_KitamuraPopova.yml"))

    def sil(ri=None):
        return create_silica_sai_layer(cbt.ALT, 1.0, refractive_index=ri or ri_kp, rmed_nm=cbt.RMED_SIL_NM, sigma=cbt.SIGMA_SIL)
    out = {}
    if job["kind"] == "coating":
        from sensitivity_sulfate_coating import CoatedSilicaLayer
        from saimon.sulfate_background import sulfate_solution_density_kg_m3
        ri65, _, _ = cbt.member_ri("LM65T223")
        v = job["mu"] * SILICA_DENSITY_KG_M3 / sulfate_solution_density_kg_m3(WT, TK)
        lay = CoatedSilicaLayer(sil(), ri_kp, ri65, v, cbt.RMED_SIL_NM, cbt.SIGMA_SIL)
        p = _profiles(lay, lam_c, lam_o, wl_t)
        lamp = np.arange(8.3, 9.31, 0.01)
        e = lay.extinction_profile_m1(lamp * 1e-6)[cbt.iz]
        out = dict(c=p[0], o=p[1], t=p[2], peak_um=float(lamp[np.argmax(e)]))
    elif job["kind"] == "composite":
        from sensitivity_composite_particle import CompositeLayer
        from materials_uniaxial import RayTables, ConventionRI
        from saimon.materials import CalciteRefractiveIndex
        lay = CompositeLayer(sil(), ConventionRI(RayTables(CalciteRefractiveIndex), "b"), ri_kp, job["f"])
        p = _profiles(lay, lam_c, lam_o, wl_t)
        out = dict(c=p[0], o=p[1], t=p[2])
    elif job["kind"] == "material":
        from materials_uniaxial import RayTables, ConventionRI, PerturbedRI, MAT_CLS, MAT_FACTORY
        mat, kw = job["mat"], job["kw"]
        if mat == "silica":
            lay = sil(ri=PerturbedRI(ri_kp, **kw)) if kw else sil()
        else:
            lay = MAT_FACTORY[mat](cbt.ALT, 1.0, refractive_index=ConventionRI(RayTables(MAT_CLS[mat]), "b", **kw))
        p = _profiles(lay, lam_c, lam_o, wl_t)
        out = dict(c=p[0], o=p[1], t=p[2])
    elif job["kind"] == "extra_wl":
        # silica + the six sulfate columns (A_f, A_c, r_f, s_f, r_c, s_c; 5 % central differences as round 70)
        wl = np.r_[WL_VIS_EXTRA_NM, WL_LOG16_NM, WL_CONT_NM] * 1e-9
        ri, wt, Tm = cbt.member_ri("LM65T223")
        comps = cbt.CAL_QUIET
        bg = cbt.TwoComponentBackground(cbt.glossac_2025N_quiet_profile(), comps, ri, wt, Tm)
        cols = [sil().extinction_profile_m1(wl)]
        amps, ders = [], []
        for i in (0, 1):
            amps.append(bg.column(i).extinction_profile_m1(wl))
            r0, s0 = comps[i][0], comps[i][1]
            dr, ds = 0.05 * r0, 0.05 * s0
            ders.append(((bg.column(i, dr=+dr).extinction_profile_m1(wl) - bg.column(i, dr=-dr).extinction_profile_m1(wl)) / (2 * dr),
                         (bg.column(i, ds=+ds).extinction_profile_m1(wl) - bg.column(i, ds=-ds).extinction_profile_m1(wl)) / (2 * ds)))
        cols += [amps[0], amps[1], ders[0][0], ders[0][1], ders[1][0], ders[1][1]]
        out = dict(x=np.array(cols), wl_nm=wl * 1e9)
    out["name"] = job["name"]; out["seconds"] = time.time() - t0
    return out


JOBS = ([dict(name=f"coat{m:g}", kind="coating", mu=m) for m in MU_COAT]
        + [dict(name=f"comp{f:g}", kind="composite", f=f) for f in F_SIL]
        + [dict(name=f"{mat}:{lab}", kind="material", mat=mat, kw=kw) for mat in MATS for lab, kw in PERTS]
        + [dict(name="extra_wl", kind="extra_wl")])


def build_all():
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        return {k: d[k].item() for k in d.files}
    t0 = time.time()
    with mp.get_context("spawn").Pool(6) as pool:
        res = pool.map(build, JOBS)
    prof = {r["name"]: {k: v for k, v in r.items() if k != "name"} for r in res}
    np.savez_compressed(CACHE, **{k: np.array(v, dtype=object) for k, v in prof.items()})
    log(f"profiles built in {time.time()-t0:.0f} s")
    return prof


def main():
    prof = build_all()
    import adopted_model_engine as E
    C, cbt = E.C, E.cbt
    ref = E.REF
    res = dict(script="reproduce/restored_results_adopted.py", round=81,
               baseline=dict(band=3 * E.joint_sigma(ref) * ref.rho, window=3 * E.joint_sigma(ref, rows="window") * ref.rho))
    log(f"baseline band {res['baseline']['band']:.4f}, window {res['baseline']['window']:.4f}")

    # ---------- A. sulfate shells (prescribed profile, x rho, as adopted_robustness)
    res["coating"] = {}
    for m in MU_COAT:
        p = prof[f"coat{m:g}"]
        tm = E.TangentModel(20e3, template=p["c"], template_outer=p["o"], template_trip=p["t"])
        r = dict(band=3 * E.joint_sigma(tm) * tm.rho, window=3 * E.joint_sigma(tm, rows="window") * tm.rho, peak_um=p["peak_um"])
        res["coating"][f"{m:g}"] = r
        log(f"A coating mu={m:g}: band {r['band']:.4f} window {r['window']:.4f} peak {r['peak_um']:.2f} um")

    # ---------- shell-template thresholds (farir_adopted convention, per-shell directly)
    def shell_thr(p, rows="band"):
        """prescribed profile x rho, the convention of Table 4 (design_band_adopted_prescribed_x_rho of farir_adopted)."""
        tm = E.TangentModel(20e3, template=p["c"], template_outer=p["o"], template_trip=p["t"])
        return 3 * E.joint_sigma(tm, rows=rows) * tm.rho

    # ---------- B. composite particle
    res["composite"] = {}
    for f in F_SIL:
        p = prof[f"comp{f:g}"]
        r = dict(band=shell_thr(p), window=shell_thr(p, "window"))
        res["composite"][f"{f:g}"] = r
        log(f"B composite f_sil={f:g}: band {r['band']:.4f} window {r['window']:.4f} (per Tg of particle mass)")

    # ---------- C. optical perturbations
    res["materials"] = {}
    for mat in MATS:
        r = {lab: shell_thr(prof[f"{mat}:{lab}"]) for lab, _ in PERTS}
        r["envelope"] = [min(r.values()), max(r.values())]
        r["ratio_to_base"] = {lab: r[lab] / r["base"] for lab, _ in PERTS}
        res["materials"][mat] = r
        log(f"C {mat}: " + ", ".join(f"{lab} {r[lab]:.4f}" for lab, _ in PERTS) + f"; envelope {r['envelope'][0]:.3f}-{r['envelope'][1]:.3f}")

    # ---------- D. agglomeration-state readability (robustness cache: agg8 mixture)
    rb = np.load(ROB_CACHE, allow_pickle=True)
    agg = rb["agg8"].item()
    d_c = agg["c"][0] - C.prof_c[0]; d_o = agg["o"][0] - C.prof_o[0]; d_t = agg["t"][0] - C.prof_t[0]
    ch = E.tangent_to_slant_paths(np.array([20e3]), cbt.ALT)[0]
    cm = np.zeros((E.n_mir, 1))
    cm[E.win, 0] = C.element_mean(ref.tau0, np.interp(C.lam_um, C.lam_coarse, ch @ d_c))
    sl_o = ch @ d_o
    cm[E.outer, 0] = [sl_o[m].mean() for m in E._out_masks]
    ct = d_t[ref.iz][:, None]
    sig_a = {}
    for rows in ("band", "window"):
        s_a = E.joint_sigma(ref, rows=rows, extra_cols=(cm, ct), target=E.N_STATE)     # per unit a, for a slant amplitude of 1 Tg
        sig_a[rows] = dict(sigma_a_times_M_shell_tg=float(s_a * ref.rho),
                           readability_sigma_per_tg_shell=float(1.0 / (s_a * ref.rho)),
                           silica_sigma_with_agg_free_tg=3 * E.joint_sigma(ref, rows=rows, extra_cols=(cm, ct)) * ref.rho)
    res["agglomeration_state"] = dict(note="sigma(a_agg) = value / M, M the per-shell silica mass in Tg; a from the monomer (0) to the 8 Tg/yr equilibrium spectrum (1)", **sig_a)
    log(f"D agglomeration state: sigma(a) ~ {sig_a['band']['sigma_a_times_M_shell_tg']:.3f}/M (band), {sig_a['window']['sigma_a_times_M_shell_tg']:.3f}/M (window)")

    # ---------- E. channel choices
    xw = prof["extra_wl"]; X = xw["x"]; wl_x = xw["wl_nm"]          # (7, nz, n_wl)
    iz = ref.iz
    def vis_rows(wls_nm, phi=None, floor=True):
        """per-shell rows at the given visible/NIR wavelengths (fractional errors, SNR-2000 floor)."""
        K, s = [], []
        for w in wls_nm:
            if np.isclose(w, C.WL_TRIPLET_NM).any():
                j = int(np.argmin(np.abs(C.WL_TRIPLET_NM - w))); col = ref.shell_t[:, j]
            else:
                j = int(np.argmin(np.abs(wl_x - w))); assert abs(wl_x[j] - w) < 0.5; col = X[:, iz, j]
            k = np.zeros(E.N_STATE); k[E.I_AER] = col
            K.append(k)
            f = phi if phi is not None else PHI_ROSTER[float(w)]
            s.append(max(f * (col[1] + col[2]), cbt.ALPHA_FLOOR if floor else 0.0))
        return np.array(K), np.diag(np.array(s) ** 2)

    atlas = json.load(open(ATLAS))["19_22"]
    def ace_sd(center):
        """measured full-element scatter of the atlas element(s) nearest to the centre (the larger of two equidistant ones)."""
        e = [a for a in atlas if a["status"] == "estimated" and abs(a["center_um"] - center) <= 0.051]
        return float(max(a["sd"] for a in e)) if e else float("nan")
    def cont_row(w_nm, y_gas=0.15):
        """per-shell extinction row of a continuum element (the convention of the visible/NIR rows): its slant
        error (radiometric e^{y/2}/S_ref and the measured ACE-FTS full-element scatter) converted to extinction
        with the white onion-peel gain, sigma_alpha = sigma_OD x M1_PER_OD."""
        j = int(np.argmin(np.abs(wl_x - w_nm))); k = np.zeros(E.N_STATE)
        k[E.I_AER] = X[:, iz, j]
        y = y_gas + float(np.array([ch @ X[c, :, j] for c in (1, 2)]).sum())
        s_disc = ace_sd(w_nm / 1000.0)
        var = ((np.exp(y / 2) / E.S_CAP) ** 2 + s_disc ** 2) * cbt.M1_PER_OD ** 2
        return k, var, s_disc

    def solve(mir_idx, vis, extra_rows=None, fix=(), tie=False, label=""):
        # the amplitude is per shell directly when every row is a per-shell extinction row; with slant MIR rows
        # it is the prescribed-profile mass and the per-shell value is x rho (the convention of the joint retrieval)
        """3 sigma per shell (x rho) of the silica amplitude with the given rows; fix: aerosol indices (0-5 = A_f, A_c, r_f, s_f, r_c, s_c)
        held by a tight prior; tie: A_c column folded into A_f."""
        blocks_K, blocks_S = [], []
        if len(mir_idx):
            S_mir = ref.cov_mir()
            blocks_K.append(ref.K_mir[mir_idx]); blocks_S.append(S_mir[np.ix_(mir_idx, mir_idx)])
        if vis is not None:
            blocks_K.append(vis[0]); blocks_S.append(vis[1])
        if extra_rows is not None:
            blocks_K.append(extra_rows[0]); blocks_S.append(extra_rows[1])
        K = np.vstack(blocks_K)
        S = blocks_S[0]
        for b in blocks_S[1:]:
            S = C._blockdiag(S, b)
        Sa_inv = E.S_A_INV.copy()
        bgi = [E.I_AER.start + 1 + q for q in range(6)]
        if tie:
            K = K.copy(); K[:, bgi[0]] += K[:, bgi[1]]; fix = tuple(set(fix) | {1})
        for q in fix:
            Sa_inv[bgi[q], :] = 0.0; Sa_inv[:, bgi[q]] = 0.0; Sa_inv[bgi[q], bgi[q]] = 1e24
        Sh = np.linalg.inv(K.T @ np.linalg.inv(S) @ K + Sa_inv)
        m = 3 * float(np.sqrt(Sh[E.I_SIL, E.I_SIL])) * (ref.rho if len(mir_idx) else 1.0)
        log(f"E {label:62s} {m:.4g} Tg" + ("  (unidentifiable)" if m > 100 else ""))
        return dict(mmin_tg=m, unidentifiable=bool(m > 100))

    i880 = int(E.win[C.i880])
    trip = [448.0, 756.0, 1544.0]; base_r = [448.0, 756.0, 1021.0, 1250.0, 1544.0]; ext_r = [448.0, 756.0, 869.0, 1021.0, 1250.0, 1544.0]
    rost = {"triplet": trip, "baseline (+1021, 1250)": base_r, "extended (+869)": ext_r}
    E_res = {"single_element": {}, "continuum": {}, "log16": {}}
    check = solve(np.arange(E.n_mir), vis_rows(trip), label="check: triplet + band (= baseline)")
    E_res["check_triplet_band"] = check
    for name, wls in rost.items():
        r = {}
        r["six_free"] = solve([i880], vis_rows(wls), label=f"{name} + 8.80-um element, six free")
        r["coarse_fixed"] = solve([i880], vis_rows(wls), fix=(1, 4, 5), label=f"{name} + 8.80-um element, coarse mode fixed")
        r["amplitudes_tied"] = solve([i880], vis_rows(wls), tie=True, label=f"{name} + 8.80-um element, amplitudes tied")
        E_res["single_element"][name] = r
    k38, v38, s38 = cont_row(3800.0)
    k40, v40, s40 = cont_row(4000.0)
    E_res["continuum"]["ace_sd_3p8_um"] = s38; E_res["continuum"]["ace_sd_4p0_um"] = s40
    E_res["continuum"]["triplet + 3.8"] = solve([], vis_rows(trip), extra_rows=(k38[None], np.array([[v38]])), label="triplet + 3.8-um continuum element")
    E_res["continuum"]["extended + 3.8"] = solve([], vis_rows(ext_r), extra_rows=(k38[None], np.array([[v38]])), label="extended roster + 3.8-um continuum element")
    E_res["continuum"]["extended + window"] = solve(E.win, vis_rows(ext_r), label="extended roster + window")
    E_res["continuum"]["extended + band"] = solve(np.arange(E.n_mir), vis_rows(ext_r), label="extended roster + band")
    E_res["log16"]["16 vis/NIR"] = solve([], vis_rows(WL_LOG16_NM, phi=0.04, floor=False), label="16 log-spaced visible/NIR channels (4 %)")
    E_res["log16"]["15 vis/NIR + 4.0"] = solve([], vis_rows(WL_LOG16_NM[:-1], phi=0.04, floor=False), extra_rows=(k40[None], np.array([[v40]])), label="15 log-spaced + one channel at 4.0 um")
    res["channels"] = E_res
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    log("archived ->", OUT)


if __name__ == "__main__":
    main()
