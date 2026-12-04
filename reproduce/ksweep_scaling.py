"""ksweep_scaling.py -- Appendix D: the scaling of the visible/NIR-only threshold with the channel count.

Reads the channel-count scan of reproduce/calibrated_background_problem.py (outputs/calibrated_background_problem.json,
"ksweep": N_ch channels log-spaced over 385-1550 nm, fractional error 4 %, the calibrated two-component background
with all six of its parameters free) and archives the two numbers the appendix quotes:

  * the coefficient c of M_min(3 sigma) ~ c / sqrt(N_ch) beyond N_ch ~ 12: the mean of M_min sqrt(N_ch) over the
    scanned counts N_ch >= 12 (12, 16, 24, 32, 48, 64, 96);
  * the threshold this gives for 100 independent channels, c / 10;
and the squared multiple correlation at N_ch = 16.

Round 115: these numbers had no archived source before.  Run from the repo root:
    python reproduce/ksweep_scaling.py        (a second; writes outputs/ksweep_scaling.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "calibrated_background_problem.json"
OUT = ROOT / "outputs" / "ksweep_scaling.json"
LABEL = "full 7-param"
K_MIN = 12


def main():
    ks = json.load(open(SRC))["ksweep"]
    rows = {int(k): v[LABEL] for k, v in ks.items() if v[LABEL]["mmin_tg"] is not None}
    prod = {k: r["mmin_tg"] * np.sqrt(k) for k, r in rows.items() if k >= K_MIN}
    c = float(np.mean(list(prod.values())))
    res = dict(script="reproduce/ksweep_scaling.py", source="outputs/calibrated_background_problem.json:ksweep", parameter_set=LABEL,
               mmin_tg={str(k): r["mmin_tg"] for k, r in sorted(rows.items())},
               mmin_sqrt_n_tg={str(k): float(v) for k, v in sorted(prod.items())},
               coefficient_tg=c, coefficient_range_tg=[float(min(prod.values())), float(max(prod.values()))],
               mmin_100_channels_tg=c / 10.0, one_minus_R2_at_16=rows[16]["one_minus_R2"],
               note=f"coefficient = mean of M_min sqrt(N_ch) over the scanned N_ch >= {K_MIN}")
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"M_min sqrt(N_ch), N_ch >= {K_MIN}: " + ", ".join(f"{k}: {v:.3f}" for k, v in sorted(prod.items())))
    print(f"coefficient {c:.3f} Tg (range {res['coefficient_range_tg'][0]:.2f}-{res['coefficient_range_tg'][1]:.2f}); "
          f"100 channels {c/10:.3f} Tg; 1 - R^2 at 16 channels {rows[16]['one_minus_R2']:.2e}")
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
