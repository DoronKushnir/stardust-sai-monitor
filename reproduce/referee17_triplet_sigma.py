"""referee17_triplet_sigma.py -- referee report 17 (paper 1), technical corrections T1 and T2: the
per-channel extinction errors of the visible/NIR triplet (448, 756, 1544 nm) as the joint model uses
them, i.e. the square roots of the diagonal of the triplet covariance of
element_observable_closure.triplet_rows(), with the sulfate-mode, gray and total background
extinctions at 20 km to which the Level-2 fractional uncertainties are applied.

Run from the repo root (about 1 min; imports the line-resolved model):
    python reproduce/referee17_triplet_sigma.py
Writes outputs/referee17_triplet_sigma.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))
OUT = ROOT / "outputs/referee17_triplet_sigma.json"


def main():
    import element_observable_closure as C
    import calibrated_background_thresholds as cbt
    K, S = C.triplet_rows()
    sig = np.sqrt(np.diag(S))
    assert np.allclose(S, np.diag(np.diag(S)))
    s_f, g = C.shell_trip[1], C.shell_trip[2]
    res = dict(script="reproduce/referee17_triplet_sigma.py", referee_report=17, items=["T1", "T2"],
               wavelengths_nm=C.WL_TRIPLET_NM.tolist(), fractional_uncertainty=C.PHI_TRIPLET.tolist(),
               aerosol_names=list(C.AER_NAMES),
               sulfate_mode_m1=s_f.tolist(), gray_m1=g.tolist(), total_background_m1=(s_f + g).tolist(),
               silica_m1_per_tg=C.shell_trip[0].tolist(),
               sigma_m1=sig.tolist(), sigma_if_sulfate_only_m1=(C.PHI_TRIPLET * s_f).tolist(),
               alpha_floor_m1=float(cbt.ALPHA_FLOOR),
               manuscript_eq_sigma_k_before_m1=[2.47e-8, 7.19e-9, 9.26e-9],
               note="sigma = max(fractional uncertainty x (sulfate mode + gray), SNR-2000 floor); the errors apply to the total background")
    res["ratio_manuscript_over_code"] = (np.array(res["manuscript_eq_sigma_k_before_m1"]) / sig).tolist()
    for k in ("aerosol_names", "sulfate_mode_m1", "gray_m1", "total_background_m1", "sigma_m1", "sigma_if_sulfate_only_m1", "ratio_manuscript_over_code"):
        print(k, res[k])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
