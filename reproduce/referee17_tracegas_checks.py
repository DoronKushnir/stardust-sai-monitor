"""referee17_tracegas_checks.py -- referee report 17 (paper 1), comment 7: the ozone-core mask and the
N2O / CFC-12 figures of Appendix E.

Part A (ozone core).  The public ACE-FTS atlas extract (data/ace_atlas, tropics, 16-20 and 20-24 km)
rebinned to the design's 0.1-um elements with uniform weight in wavelength: mean transmission and the
fraction of samples below 1 % for the elements 9.2-10.1 um.  The design-grid residual atlas
(data/ace_floor/w0p1_c880/atlas.json, 19-22 km) for the same elements: whether a measured discrepancy
scale exists.  The mask as coded (calibrated_background_thresholds.py) drops the elements centred at
9.3-10.0 um.

Part B (gas shares at 8.80 um).  The design forward model of element_observable_closure.py at the
reference state, 20-km tangent: per-gas mean optical depth of the 8.80-um element (uniform weight in
wavelength, the convention of mean_tau_gas_880 = 1.186), shares of the total, the climatology residuals
of N2O at 2 % and 8 %, and the same on a 0.25-um element centred at 8.80 um (the element width at which
the older figures of the text were computed).

Run from the repo root (about 1 min; imports the line-resolved model):
    python reproduce/referee17_tracegas_checks.py
Writes outputs/referee17_tracegas_checks.json
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))
OUT = ROOT / "outputs/referee17_tracegas_checks.json"
MASK_LO_UM, MASK_HI_UM = 9.3, 10.0            # element centres dropped by calibrated_background_thresholds.py


def part_a():
    els = np.round(np.arange(9.2, 10.1001, 0.1), 2)
    res = dict(mask_as_coded=f"elements centred at {MASK_LO_UM}-{MASK_HI_UM} um dropped (fixed interval, no transmission threshold)",
               elements_um=els.tolist(), atlas={})
    for tag in ("016-020", "020-024"):
        a = np.loadtxt(gzip.open(ROOT / f"data/ace_atlas/Tropics_{tag}km.txt.gz"), skiprows=8)
        nu, T = a[:, 0], a[:, 1]
        lam = 1e4 / nu; w = 1.0 / nu ** 2                       # d(lambda) per sample on a uniform wavenumber grid
        mt, f1 = [], []
        for c in els:
            m = (lam >= c - 0.05) & (lam < c + 0.05)
            mt.append(float(np.sum(T[m] * w[m]) / np.sum(w[m]))); f1.append(float(np.sum(w[m] * (T[m] < 0.01)) / np.sum(w[m])))
        res["atlas"][tag] = dict(mean_transmission=mt, fraction_below_1pct=f1)
        print(f"atlas {tag} km: " + ", ".join(f"{c:.1f}: {t:.4f}" for c, t in zip(els, mt)))
    at = json.load(open(ROOT / "data/ace_floor/w0p1_c880/atlas.json"))["19_22"]
    sd = {round(r["center_um"], 2): r.get("sd") for r in at}
    res["measured_discrepancy_sd_od_19_22km"] = {f"{c:.1f}": sd.get(float(c)) for c in els}
    print("measured SD (19-22 km): " + ", ".join(f"{c:.1f}: {('%.2e' % sd[float(c)]) if sd.get(float(c)) else 'none'}" for c in els))
    return res


def part_b():
    import element_observable_closure as C
    um = json.load(open(ROOT / "outputs/uncertainty_model.json"))
    taus = {g: C.tau_ref[g] for g in C.GASES}; taus["cfc12"] = C.tau_cfc
    total = sum(taus.values())
    assert np.allclose(total, C.tau_gas0, rtol=1e-10, atol=1e-12), "per-gas sum differs from the reference gas state"
    s_disc = float(np.array(um["s_measured_od"])[int(np.argmin(np.abs(np.array(um.get("elements_um", C.EL_CENTRES_UM))[:len(C.EL_CENTRES_UM)] - 8.80)))]) \
        if "elements_um" in um else float(np.array(um["s_measured_od"])[C.i880])
    res = dict(mean_tau_gas_880_archive=float(C.y_gas_mean[C.i880]), y_gas_880=float(C.y_gas0[C.i880]), s_measured_od_880=s_disc)
    for lab, half in (("element_0p1um", 0.05), ("element_0p25um", 0.125)):
        m = (C.lam_um >= 8.80 - half) & (C.lam_um < 8.80 + half)
        w = C.dlam_dnu[m]
        mean = {g: float(np.average(t[m], weights=w)) for g, t in taus.items()}
        tot = float(sum(mean.values()))
        r = dict(mean_od=mean, total=tot, share={g: v / tot for g, v in mean.items()},
                 n2o_residual_2pct=0.02 * mean["n2o"], n2o_residual_8pct=0.08 * mean["n2o"])
        res[lab] = r
        print(f"{lab}: total {tot:.4f}; " + ", ".join(f"{g} {v:.5f} ({v/tot:.2%})" for g, v in mean.items())
              + f"; N2O x 2 % = {r['n2o_residual_2pct']:.5f}, x 8 % = {r['n2o_residual_8pct']:.5f}; discrepancy term {s_disc:.5f}")
    return res


def main():
    t0 = time.time()
    res = dict(script="reproduce/referee17_tracegas_checks.py", referee_report=17, comment=7, ozone_core=part_a(), gas_shares_880=part_b())
    res["runtime_s"] = time.time() - t0
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
