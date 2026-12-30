"""
referee18_group_leakage.py -- response of the retrieved silica amplitude to a coherent intensity error of one
spectroscopic source group (referee report 18, technical correction T3).

Each of the 15 source groups enters the state of the adopted model as a scaling with a prior at the HITRAN code
midpoint.  A coherent error of a group is therefore co-retrieved, but not fully: the prior holds part of it back,
and the unabsorbed part projects on the other state variables.  With G the gain of the joint fit (band and
triplet, 20-km tangent) and K the Jacobian, the silica response to a one-prior-standard-deviation error of group
k is (G K)[silica, k] * sigma_k, quoted in shell-equivalent Tg.  The quadrature sum over the groups is their share
of the prior contribution to the silica error.

Output: outputs/referee18_group_leakage.json
Run from the repo root (needs the local HITRAN line lists, fetch/fetch_hitran_lines.py; ~1 min):
  python reproduce/referee18_group_leakage.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "reproduce"))

import adopted_model_engine as E                                  # noqa: E402

C, REF, RHO = E.C, E.REF, E.REF.rho
s, S_hat, G, K, S = E.joint_sigma(REF, return_all=True)
A = G @ K
S_a = np.linalg.inv(E.S_A_INV)
idx = list(range(E.I_GRP.start, E.I_GRP.stop))
rows = []
for n, k in enumerate(idx):
    gas, ref, _, s_code = C.GROUPS[n]
    sd = float(np.sqrt(S_a[k, k]))
    rows.append(dict(group=n, gas=str(gas), source_reference=int(ref), prior_sd=sd, code_sd=float(s_code),
                     averaging_kernel_diagonal=float(A[k, k]),
                     silica_response_tg=float(A[E.I_SIL, k] * sd * RHO)))
a = (np.eye(K.shape[1]) - A)[E.I_SIL]
prior_all = float(np.sqrt(a @ S_a @ a) * RHO)
grp_quad = float(np.sqrt(sum((a[k] ** 2) * S_a[k, k] for k in idx)) * RHO)
big = max(rows, key=lambda r: abs(r["silica_response_tg"]))
out = dict(script="reproduce/referee18_group_leakage.py", tangent_km=20.0, rho=float(RHO),
           silica_sigma_shell_tg=float(s * RHO), silica_averaging_kernel=float(A[E.I_SIL, E.I_SIL]),
           groups=rows, largest=big, prior_contribution_all_states_tg=prior_all,
           prior_contribution_groups_tg=grp_quad,
           note="silica_response_tg = (G K)[silica, group] * prior_sd * rho; (I - G K)[silica, group] = -(G K)[silica, group] for a group column")
(ROOT / "outputs/referee18_group_leakage.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"group {r['group']:2d} {r['gas']:4s} ref {r['source_reference']:3d}  prior sd {100*r['prior_sd']:5.2f} %  "
          f"retrieved share {r['averaging_kernel_diagonal']:.3f}  silica {r['silica_response_tg']:+.5f} Tg")
print(f"largest: group {big['group']} ({big['gas']}) {big['silica_response_tg']:+.5f} Tg; groups in quadrature {grp_quad:.5f} Tg; "
      f"all priors {prior_all:.5f} Tg; silica sigma {s*RHO:.5f} Tg")
