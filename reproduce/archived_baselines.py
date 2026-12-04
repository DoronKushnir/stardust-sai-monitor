"""archived_baselines.py -- the single-sounding baselines that other steps quote, read from the archives that produce
them (round 115: they were literals of earlier rounds and went stale when the reference-layer normalization changed).

scenario(cfg)  diagonal-floor scenario, heritage triplet + band / window, seven parameters
               (outputs/calibrated_background_thresholds.json; step cbt)
adopted(cfg)   adopted measurement model, Eq. (2) for the band (outputs/adopted_robustness.json; step robust)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCEN = {"band": ("band 8-13 @0.1: measured floors", "triplet + band01"), "window": ("window 7.8-9.3 @0.1: measured floors", "triplet + window")}


def scenario(cfg):
    thr = json.load(open(ROOT / "outputs" / "calibrated_background_thresholds.json"))
    st, roster = _SCEN[cfg]
    return float(thr["results"]["CALIBRATED quiet (LM65T223, 2-comp)"][st]["full 7-param"][roster]["mmin_tg"])


def adopted(cfg):
    return float(json.load(open(ROOT / "outputs" / "adopted_robustness.json"))["rows"]["baseline"][cfg])
