"""referee17_materials_peaks.py -- referee report 17 (paper 1), comment 5: the peak columns of the
material tables (Table 4, Table L1) and the interpretation of the alumina threshold.

Reads the shipped archives only (no optics are recomputed):
  outputs/materials_primary.json     per-element per-shell extinction per Tg at 20 km under the adopted
                                     optics (boxcar mean over each 0.1-um element) and the joint thresholds
  outputs/materials_uniaxial.json    the same vector from the element-set engine, with the fixed PEAK_UM
                                     elements of materials_uniaxial.py (11.4 / 11.3 / 12.9 um)
  outputs/materials_scattering.json  Rayleigh scattering factors and scattering fractions per element
  outputs/materials_farir_uniaxial.json  far-infrared and design-band maxima from one engine (convention b)
  outputs/uncertainty_model.json     measured and adopted discrepancy scale per element

One convention for the peak columns: lambda_peak is the band element with the largest modelled
extinction per Tg (the sampled maximum), alpha_peak its value there.  The fixed elements of PEAK_UM
are the maxima of the ray-mean optics and are not the maxima of the adopted optics for dolomite and
alumina.

Run from the repo root (under a second):  python reproduce/referee17_materials_peaks.py
Writes outputs/referee17_materials_peaks.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/referee17_materials_peaks.json"
PEAK_UM = {"silica": 8.80, "calcite": 11.4, "dolomite": 11.3, "alumina": 12.9}      # as in materials_uniaxial.py


def main():
    prim = json.load(open(ROOT / "outputs/materials_primary.json"))["materials"]
    uni = json.load(open(ROOT / "outputs/materials_uniaxial.json"))
    sca = json.load(open(ROOT / "outputs/materials_scattering.json"))
    um = json.load(open(ROOT / "outputs/uncertainty_model.json"))
    far = json.load(open(ROOT / "outputs/materials_farir_uniaxial.json"))["materials"]
    thr = json.load(open(ROOT / "outputs/calibrated_background_thresholds.json"))
    el = np.round(np.array(thr["band01_elements_um"], float), 2)
    el_u = np.round(np.array(uni["band_elements_um"], float), 2)
    el_s = np.round(np.array(sca["band_elements_um"], float), 2)
    assert np.array_equal(el, el_u) and np.array_equal(el, el_s)
    s_meas = np.array(um["s_measured_od"]); s_adopt = np.array(um["s_adopted_od"])
    j880 = int(np.argmin(np.abs(el - 8.80)))
    sil = np.array(prim["silica"]["shell_ext_m1_per_tg_elements"])
    res = dict(script="reproduce/referee17_materials_peaks.py", referee_report=17, comment=5,
               convention=("lambda_peak = band element with the largest modelled per-shell extinction per Tg at 20 km "
                           "(boxcar mean over the 0.1-um element, adopted optics); alpha_peak = that value"),
               silica_8p80=dict(alpha_m1_per_Tg=float(sil[j880]), s_measured_od=float(s_meas[j880]), s_adopted_od=float(s_adopt[j880])),
               materials={})
    for mat, v in prim.items():
        a = np.array(v["shell_ext_m1_per_tg_elements"])
        j = int(np.argmax(a)); jf = int(np.argmin(np.abs(el - PEAK_UM[mat])))
        half = el[a >= 0.5 * a[j]]
        r = dict(threshold_band_triplet_tg=v["primary"]["band_triplet"],
                 primary=dict(max_element_um=float(el[j]), max_alpha_m1_per_Tg=float(a[j]), ratio_to_silica_8p80=float(a[j] / sil[j880]),
                              silica_over_material=float(sil[j880] / a[j]),
                              fixed_element_um=float(el[jf]), fixed_alpha_m1_per_Tg=float(a[jf]), fixed_ratio_to_silica_8p80=float(a[jf] / sil[j880]),
                              elements_above_half_max_um=[float(half.min()), float(half.max())], n_elements_above_half_max=int(half.size)),
                 discrepancy_at_max=dict(s_measured_od=float(s_meas[j]), s_adopted_od=float(s_adopt[j]),
                                         ratio_to_8p80=float(s_meas[j] / s_meas[j880])),
                 discrepancy_at_fixed=dict(s_measured_od=float(s_meas[jf]), ratio_to_8p80=float(s_meas[jf] / s_meas[j880])))
        if mat in uni["materials"]:
            for conv in ("a", "b", "c"):
                u = uni["materials"][mat][conv]
                t = np.array(u["t_band_m1_per_Tg"]); ju = int(np.argmax(t))
                r[f"uniaxial_{conv}"] = dict(max_element_um=float(el[ju]), max_alpha_m1_per_Tg=float(t[ju]),
                                             fixed_element_um=u["peak_element_um"], fixed_alpha_m1_per_Tg=u["peak_ext_m1_per_Tg"])
        if mat in sca["materials"]:
            A = sca["materials"][mat]["rayleigh"]; B = sca["materials"][mat]["reference_psd"]
            def at(k):
                return dict(element_um=float(el[k]), rayleigh_sca_shortfall=float(1 - A["sca_ratio_eff_over_true"][k]),
                            sca_fraction_b=float(B["b"]["sca_fraction"][k]), sca_fraction_c=float(B["c"]["sca_fraction"][k]),
                            ext_c_over_b_minus_1=float(B["ext_ratio_c_over_b"][k] - 1))
            r["scattering_at_max"] = at(j); r["scattering_at_fixed"] = at(jf)
        fb = far[mat]["conventions"]["b"]
        r["farir_b"] = dict(far_peak_um=fb["far_peak_wl_um"], far_peak_alpha_m1_per_Tg=fb["far_peak_ext_m1"],
                            band_max_um=fb["band_peak_wl_um"], band_max_alpha_m1_per_Tg=fb["band_peak_ext_m1"],
                            far_over_band_max=fb["far_peak_ext_m1"] / fb["band_peak_ext_m1"])
        if "uniaxial_b" in r:
            r["farir_b"]["far_over_band_fixed"] = fb["far_peak_ext_m1"] / r["uniaxial_b"]["fixed_alpha_m1_per_Tg"]
        print(f"          far-infrared peak {fb['far_peak_wl_um']:.2f} um over the band maximum at {fb['band_peak_wl_um']:.2f} um: {r['farir_b']['far_over_band_max']:.3f}"
              + (f" (over the fixed element {r['farir_b']['far_over_band_fixed']:.3f})" if "far_over_band_fixed" in r["farir_b"] else ""))
        res["materials"][mat] = r
        print(f"{mat:9s} threshold {r['threshold_band_triplet_tg']:.4f} Tg; max {el[j]:.2f} um {a[j]*1e7:.3f}e-7 (x{a[j]/sil[j880]:.3f} silica, 1/{sil[j880]/a[j]:.2f}); "
              f"fixed {el[jf]:.2f} um {a[jf]*1e7:.3f}e-7; s_meas at max {s_meas[j]*1e3:.2f}e-3 (x{s_meas[j]/s_meas[j880]:.2f} of 8.80); "
              f"half-max {half.min():.1f}-{half.max():.1f} um ({half.size})")
        if "scattering_at_max" in r:
            s = r["scattering_at_max"]
            print(f"          at max: Rayleigh scattering shortfall {s['rayleigh_sca_shortfall']:.1%}; scattering fraction b {s['sca_fraction_b']:.2%} c {s['sca_fraction_c']:.2%}; ext c/b-1 {s['ext_c_over_b_minus_1']:+.1%}")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
