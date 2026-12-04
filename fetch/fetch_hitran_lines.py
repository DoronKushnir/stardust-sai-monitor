"""Download the HITRAN line lists that the adopted-model engine and the closure steps read.

The repository does not ship HITRAN line lists.  This script downloads, with HAPI (pip install
hitran-api), the lines of O3, N2O, CH4 and H2O (principal isotopologues) between 1042 and 1319 cm^-1
(the 1067-1294 cm^-1 closure window plus the 25-cm^-1 Voigt wing) into
data/trace_gases/hitran_cache/cont_{gas}_1042_1319.{data,header}, and compares the SHA-256 of each
.data file with the list the paper was computed with (fetch/hitran_lines.sha256; identical to a
download of 1 December 2026).  It also downloads the O3 lines between 541 and 1644 cm^-1
(cont_o3_541_1644), which the line-scatter check of Appendix E reads (make_all step "lines").  For that
table the reference hash is the download of 4 December 2026; the paper used a download of June 2026
that held 16 more lines, and the check prints the same numbers with either.  A difference means that HITRAN has since updated those lines; the
steps still run, and their results may then differ from the archived ones.

    python fetch/fetch_hitran_lines.py        # about one minute

Cite Gordon et al. (2022) for HITRAN2020 and Kochanov et al. (2016) for HAPI.
"""
import hashlib, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "trace_gases" / "hitran_cache"
GASES = {"o3": (3, 1), "n2o": (4, 1), "ch4": (6, 1), "h2o": (1, 1)}       # HITRAN molecule and isotopologue ids
NU_LO, NU_HI = 1042, 1319


def main():
    import hapi
    CACHE.mkdir(parents=True, exist_ok=True)
    hapi.db_begin(str(CACHE))
    want = dict(line.split()[::-1] for line in (ROOT / "fetch" / "hitran_lines.sha256").read_text().splitlines())
    ok = True
    tables = [(f"cont_{gas}_{NU_LO}_{NU_HI}", mol, iso, NU_LO, NU_HI) for gas, (mol, iso) in GASES.items()]
    tables.append(("cont_o3_541_1644", 3, 1, 541, 1644))                     # line-scatter check (step "lines")
    for table, mol, iso, lo, hi in tables:
        f = CACHE / f"{table}.data"
        if not (f.exists() and f.stat().st_size > 0):
            hapi.fetch(table, mol, iso, lo, hi)
        same = hashlib.sha256(f.read_bytes()).hexdigest() == want[f.name]
        ok &= same
        print(f"{f.name}: {sum(1 for _ in open(f))} lines, {'identical to' if same else 'DIFFERS from'} the list used in the paper")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
