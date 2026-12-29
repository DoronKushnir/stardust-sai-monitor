"""referee17_t4_checks.py -- referee report 17 (paper 1), technical correction T4.

(a) The visible/NIR channel-count scan (outputs/ksweep_scaling.json): which idealized log-spaced
    sets fall below 1 Tg, and the 100-channel value.
(b) The altitude dependence of the adopted-model threshold (outputs/adopted_latitude.json,
    'altitude' block): ratio to the 20-km value at every tangent, with the discrepancy term held at
    its 19-22-km level ('band_const') and at its measured bins ('band_atlas').

Reads shipped archives only.  Run from the repo root:  python reproduce/referee17_t4_checks.py
Writes outputs/referee17_t4_checks.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/referee17_t4_checks.json"


def main():
    ks = json.load(open(ROOT / "outputs/ksweep_scaling.json"))
    mm = {int(k): v for k, v in ks["mmin_tg"].items()}
    a = dict(mmin_tg=mm, largest_n_at_or_above_1tg=max(k for k, v in mm.items() if v >= 1.0),
             smallest_n_below_1tg=min(k for k, v in mm.items() if v < 1.0),
             mmin_96_tg=mm[96], mmin_100_channels_tg=ks["mmin_100_channels_tg"], coefficient_tg=ks["coefficient_tg"])
    print(f"(a) channel scan: >= 1 Tg up to N = {a['largest_n_at_or_above_1tg']} ({mm[a['largest_n_at_or_above_1tg']]:.3f} Tg), "
          f"below 1 Tg from N = {a['smallest_n_below_1tg']} ({mm[a['smallest_n_below_1tg']]:.3f} Tg); 96 channels {mm[96]:.3f} Tg, 100 channels {a['mmin_100_channels_tg']:.3f} Tg")
    alt = json.load(open(ROOT / "outputs/adopted_latitude.json"))["altitude"]
    z = np.array(alt["z_km"]); i20 = int(np.argmin(np.abs(z - 20.0)))
    b = dict(z_km=z.tolist())
    for key in ("band_const", "band_atlas"):
        s = np.array(alt["sigma_slant_tg"][key]); r = s / s[i20]
        b[key + "_ratio_to_20km"] = r.tolist()
        lo = (z >= 12) & (z <= 16)
        b[key] = dict(range_12_16=[float(r[lo].min()), float(r[lo].max())], z_of_max_12_16=float(z[lo][np.argmax(r[lo])]),
                      at_12=float(r[z == 12][0]), at_14=float(r[z == 14][0]), at_16=float(r[z == 16][0]),
                      at_24=float(r[z == 24][0]), at_28=float(r[z == 28][0]),
                      range_below_19=[float(r[z < 19].min()), float(r[z < 19].max())],
                      range_22_and_above=[float(r[z >= 22].min()), float(r[z >= 22].max())])
        print(f"(b) {key}: 12-16 km {r[lo].min():.3f}-{r[lo].max():.3f} (max at {b[key]['z_of_max_12_16']:.1f} km; 12 km {b[key]['at_12']:.3f}, 16 km {b[key]['at_16']:.3f}); "
              f"24 km {b[key]['at_24']:.3f}, 28 km {b[key]['at_28']:.3f}; below 19 km {r[z < 19].min():.2f}-{r[z < 19].max():.2f}; 22 km and above {r[z >= 22].min():.2f}-{r[z >= 22].max():.2f}")
    with open(OUT, "w") as f:
        json.dump(dict(script="reproduce/referee17_t4_checks.py", referee_report=17, item="T4", channel_scan=a, altitude=b), f, indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
