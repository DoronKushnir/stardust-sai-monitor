"""inj103_adopted.py -- round 81 (paper 1): the 103-hPa (~16 km) injection example of Appendix M
under the ADOPTED measurement model.

The adopted map of reproduce/adopted_latitude.py is M(phi, z) = 3 sigma(phi, z) / f(phi, z), where sigma
depends only on the background, the ozone load and the tangent height, not on the injection field.  The map
for the same +-41 deg injection at 103 hPa is therefore the archived adopted map times f_51hPa / f_103hPa on the
common latitude/level grid (both fields from the Lederer (2026) model, outputs/detectability_2d_calibrated).

Run from the repo root:  python reproduce/inj103_adopted.py
Writes outputs/inj103_adopted.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D2D = ROOT / "outputs/detectability_2d_calibrated"
OUT = ROOT / "outputs/inj103_adopted.json"
Z_LO, Z_HI, Z_TABLE = 12.0, 28.0, 20.47


def main():
    a = np.load(D2D / "map_pm41_adopted.npz")
    b = np.load(D2D / "map_pm41_103hPa.npz")
    assert np.allclose(a["lat_deg"], b["lat_deg"]) and np.allclose(a["z_lev_km"], b["z_lev_km"])
    lat, z = a["lat_deg"], a["z_lev_km"]
    f51, f103 = a["f2d"], b["f2d"]
    in_rng = (z >= Z_LO) & (z <= Z_HI)
    k20 = int(np.argmin(np.abs(z - Z_TABLE)))
    res = dict(script="reproduce/inj103_adopted.py", round=81, level_km=float(z[k20]), models={})
    for key in ("band_adopted_const", "band_adopted_atlas", "window_adopted_const"):
        m51 = a[f"mmin_{key}"]
        with np.errstate(divide="ignore", invalid="ignore"):
            m103 = m51 * f51 / f103
        m103 = np.where(np.isfinite(m103) & (f103 > 0), m103, np.inf)
        mm = np.where(in_rng[None, :], m103, np.inf)
        best = mm.min(axis=1); zbest = z[np.argmin(mm, axis=1)]
        core = int(np.argmin(best))
        lvl = m103[:, k20]
        res["models"][key] = dict(fixed_level_best_tg=float(np.min(lvl)), best_bin_core_tg=float(best[core]), core_lat_deg=float(lat[core]),
                                  core_best_altitude_km=float(zbest[core]))
        print(f"{key:22s}: 20.5-km level best {np.min(lvl):.3f} Tg; best bin {best[core]:.4f} Tg at {lat[core]:+.0f} deg, {zbest[core]:.1f} km")
    # check: the 51-hPa reconstruction from the same archive
    res["check_51hPa_core_tg"] = float(np.min(np.where(in_rng[None, :], a["mmin_band_adopted_const"], np.inf)))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("archived ->", OUT)


if __name__ == "__main__":
    main()
