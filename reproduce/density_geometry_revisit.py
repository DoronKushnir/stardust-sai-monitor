"""density_geometry_revisit.py -- paper round 101: the particle densities at the sensitivity, the
equatorial-injection comparison and the revisit statistics of the two orbits.

1. Local densities at the adopted sensitivity (abstract, Sects. 1-2): particle number density and mass density of the reference silica layer at 20 km per Tg,
   from the same normalization as Appendix B (saimon.sai.create_silica_sai_layer).
2. Injection-geometry comparison (Sect. 6, Appendix M): the Lederer (2026) transport file also holds
   equatorial injections.  As in reproduce/inj103_adopted.py, the adopted map is
   M(phi, z) = 3 sigma(phi, z) / f(phi, z) with sigma independent of the injection field, so the map for
   another injection is the archived +-41 deg / 51 hPa map times f_pm41 / f_new.  Evaluated for equal
   injections at +-1 deg at 89 hPa (near the tropical tropopause) and
   at 51 hPa.  A two-panel comparison figure is written to figures/ (not in the paper).
3. Revisit statistics of the two orbits of Sect. 6 : occultations per year in
   latitude bands and the interval between successive passes of the occultation latitude through a band.

Run from the repo root:  python reproduce/density_geometry_revisit.py
Writes outputs/density_geometry_revisit.json and figures/injection_geometry.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

from saimon.sai import create_silica_sai_layer                                    # noqa: E402
from saimon.sai_2d import load_silica_zonal_2d, simulate_occultation_latitudes     # noqa: E402

D2D = ROOT / "outputs/detectability_2d_calibrated"
OUT = ROOT / "outputs/density_geometry_revisit.json"
FIG = ROOT / "figures/injection_geometry.png"
NC = str(ROOT / "data/models/Silica_05_no_coagulation_with2D.nc")
Z_LO, Z_HI, Z_TABLE = 12.0, 28.0, 20.47
sys.path.insert(0, str(Path(__file__).resolve().parent))
from archived_baselines import adopted                                            # noqa: E402
M_SENS_TG = adopted("band")       # adopted band + triplet sensitivity (Eq. 2), from outputs/adopted_robustness.json (round 115: was the literal 0.119)
ORBITS = {"ISS-like": dict(inclination_deg=51.6, altitude_km=420.0),
          "dedicated 70": dict(inclination_deg=70.0, altitude_km=650.0)}          # as reproduce/detectability_2d_calibrated.py


def densities(res):
    """Number and mass density of the reference layer at 20 km (2-m grid, as reproduce/silica_layer_normalization.py)."""
    alt = np.arange(0.0, 60_000.0 + 1.0, 2.0)
    col = create_silica_sai_layer(alt, 1.0, rmed_nm=268.0, sigma=1.31)
    k = int(np.argmin(np.abs(alt - 20_000.0)))
    n_p = float(col.number_density_m3()[k])                                       # m^-3 per Tg
    vol = 4.0 / 3.0 * np.pi * (268e-9) ** 3 * np.exp(4.5 * np.log(1.31) ** 2)      # mean particle volume, Eq. (B3)
    rho_m = n_p * 2200.0 * vol                                                    # kg m^-3 per Tg
    res["densities"] = dict(n_p_20km_m3_per_tg=n_p, mean_volume_m3=float(vol), mass_density_20km_ng_m3_per_tg=rho_m * 1e12,
                            at_sensitivity=dict(mass_tg=M_SENS_TG, n_p_cm3=M_SENS_TG * n_p * 1e-6, mass_density_ng_m3=M_SENS_TG * rho_m * 1e12),
                            at_0p1_tg=dict(n_p_cm3=0.1 * n_p * 1e-6, mass_density_ng_m3=0.1 * rho_m * 1e12))
    print(f"20 km: n_p {n_p:.4g} m^-3 per Tg, <V> {vol:.4g} m^3, mass density {rho_m*1e12:.4g} ng m^-3 per Tg; "
          f"at {M_SENS_TG:.4f} Tg: {M_SENS_TG*n_p*1e-6:.3f} cm^-3, {M_SENS_TG*rho_m*1e12:.2f} ng m^-3; at 0.1 Tg: {0.1*n_p*1e-6:.3f} cm^-3, {0.1*rho_m*1e12:.2f} ng m^-3")


def coverage(lat, v, thr=0.1):
    ok = np.isfinite(v) & (v < thr)
    runs, start = [], None
    for i, o in enumerate(ok):
        if o and start is None:
            start = i
        if (not o or i == len(ok) - 1) and start is not None:
            end = i if o else i - 1
            runs.append([float(lat[start]), float(lat[end])]); start = None
    w = np.cos(np.deg2rad(lat))
    return dict(intervals_deg=runs, bin_fraction=float(ok.mean()), area_fraction=float((w * ok).sum() / w.sum()))


def geometry(res):
    a = np.load(D2D / "map_pm41_adopted.npz")
    lat, z, f41 = a["lat_deg"], a["z_lev_km"], a["f2d"]
    chk = load_silica_zonal_2d(nc_path=NC, inj_lat_deg=[-41.0, 41.0], inj_pres_hpa=51.0)
    assert np.allclose(chk.enhancement_2d, f41, rtol=1e-6, equal_nan=True), "archived f2d is not reproduced"
    in_rng = (z >= Z_LO) & (z <= Z_HI)
    k20 = int(np.argmin(np.abs(z - Z_TABLE)))
    fields = {"pm41_51hPa": chk}
    res["geometry"] = {}
    for tag, (ils, pres) in {"pm41_51hPa": ([-41.0, 41.0], 51.0), "eq_89hPa": ([-1.0, 1.0], 89.0), "eq_51hPa": ([-1.0, 1.0], 51.0)}.items():
        sz = fields.get(tag) or load_silica_zonal_2d(nc_path=NC, inj_lat_deg=ils, inj_pres_hpa=pres)
        fields[tag] = sz
        f = sz.enhancement_2d
        r = dict(inj_lat_deg=ils, inj_pres_hpa=float(sz.inj_pres_hpa), lifetime_yr=float(sz.lifetime_yr))
        fm = np.where(in_rng[None, :], np.nan_to_num(f, nan=0.0), 0.0)
        i, k = np.unravel_index(np.argmax(fm), fm.shape)
        r.update(f_max=float(fm[i, k]), f_max_lat_deg=float(lat[i]), f_max_z_km=float(z[k]),
                 f_level_20p5_equator=float(np.nanmean(f[np.abs(lat) <= 5, k20])), f_level_20p5_max=float(np.nanmax(f[:, k20])),
                 f_level_20p5_pm41=float(np.nanmean(f[np.abs(np.abs(lat) - 41) <= 1, k20])))
        for key in ("band_adopted_const", "band_adopted_atlas"):
            with np.errstate(divide="ignore", invalid="ignore"):
                m = a[f"mmin_{key}"] * f41 / f
            m = np.where(np.isfinite(m) & (f > 0), m, np.inf)
            mm = np.where(in_rng[None, :], m, np.inf)
            best = mm.min(axis=1); zb = z[np.argmin(mm, axis=1)]
            lvl = m[:, k20]
            ic = int(np.argmin(best))
            r[key] = dict(level_min_tg=float(lvl.min()), level_max_tg=float(lvl[np.isfinite(lvl)].max()), level_coverage=coverage(lat, lvl),
                          best_min_tg=float(best[ic]), best_min_lat_deg=float(lat[ic]), best_min_z_km=float(zb[ic]),
                          best_max_tg=float(best[np.isfinite(best)].max()), best_coverage=coverage(lat, best),
                          best_tropics_20S20N_tg=[float(best[np.abs(lat) <= 20].min()), float(best[np.abs(lat) <= 20].max())],
                          best_equator_tg=float(best[np.argmin(np.abs(lat))]))
        res["geometry"][tag] = r
        b = r["band_adopted_const"]
        print(f"{tag:12s}: lifetime {r['lifetime_yr']:.2f} yr; f max {r['f_max']:.2f} at {r['f_max_lat_deg']:+.0f} deg, {r['f_max_z_km']:.1f} km; "
              f"20.5-km level {b['level_min_tg']:.3f}-{b['level_max_tg']:.2f} Tg, <0.1 Tg in {100*b['level_coverage']['bin_fraction']:.0f} % of bins "
              f"{b['level_coverage']['intervals_deg']}; best bin {b['best_min_tg']:.4f} Tg at {b['best_min_lat_deg']:+.0f} deg / {b['best_min_z_km']:.1f} km, "
              f"<0.1 Tg in {100*b['best_coverage']['bin_fraction']:.0f} % {b['best_coverage']['intervals_deg']}; tropics best {b['best_tropics_20S20N_tg']}")
    # figure: concentration per Tg of resident burden, the paper's scenario beside the equatorial one
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, tag, ttl in zip(axs, ("pm41_51hPa", "eq_89hPa"), (r"Injection at $\pm41^\circ$, 51 hPa (Fig. 4 of the paper)", r"Injection at the equator ($\pm1^\circ$), 89 hPa")):
        sz = fields[tag]
        c = sz.conc_kg_m3 / sz.total_mass_kg * 1e9 * 1e9                          # ng m^-3 per Tg of resident burden
        pc = ax.pcolormesh(lat, z, np.ma.masked_invalid(c).T, shading="nearest", cmap="turbo", vmin=0)
        fig.colorbar(pc, ax=ax, label=r"silica mass density (ng m$^{-3}$ per Tg resident)")
        ax.set_ylim(10, 35); ax.set_xlim(-80, 80); ax.set_xlabel("Latitude"); ax.set_title(ttl, fontsize=10)
    axs[0].set_ylabel("Altitude (km)")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG, dpi=160); plt.close(fig)
    print("figure ->", FIG)


def revisit(res):
    res["revisit"] = {}
    bands = {"20S-20N": (-20, 20), "30-50 (both hemispheres)": (30, 50), "60-70 (both hemispheres)": (60, 70), "70-87 (both hemispheres)": (70, 87)}
    for o, kw in ORBITS.items():
        ev = simulate_occultation_latitudes(mission_days=365.0, **kw)
        lat, day = np.asarray(ev.lat_deg), np.asarray(ev.day)
        r = dict(events_per_year=int(len(day)), lat_min=float(lat.min()), lat_max=float(lat.max()), bands={})
        for name, (lo, hi) in bands.items():
            sel = (np.abs(lat) >= lo) & (np.abs(lat) <= hi) if lo > 0 else (lat >= lo) & (lat <= hi)
            d = np.sort(day[sel])
            if len(d) < 2:
                r["bands"][name] = dict(events_per_year=int(len(d))); continue
            gaps = np.diff(d)
            passes = gaps[gaps > 1.0]                                             # gaps between passes of the occultation latitude through the band
            r["bands"][name] = dict(events_per_year=int(len(d)), fraction=float(len(d) / len(day)), n_passes=int(len(passes) + 1),
                                    median_gap_between_passes_d=float(np.median(passes)) if len(passes) else 0.0,
                                    max_gap_d=float(gaps.max()), days_with_events=int(len(np.unique(np.floor(d)))))
        res["revisit"][o] = r
        print(o, json.dumps(r, indent=None))


def main():
    res = dict(script="reproduce/density_geometry_revisit.py", round=101)
    densities(res)
    geometry(res)
    revisit(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
