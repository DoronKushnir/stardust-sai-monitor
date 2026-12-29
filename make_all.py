#!/usr/bin/env python3
"""Regenerate the paper's figures, tables and archived numbers.

    python make_all.py --fast     # figures + tables from the shipped archives (minutes)
    python make_all.py --full     # also rerun the heavy analyses (hours; see the table)
    python make_all.py --list     # show the steps
    python make_all.py --only fig4 fig5 ...

Every step is a script in reproduce/; run one directly to see its options.
--fast reads the archived intermediate results in outputs/ (the state they
had when the paper was compiled) and redraws every figure and table from
them.  --full recomputes those archives first, in dependency order, from the
data in data/.  Steps marked ACE read the ACE-FTS v5.2 release extracts
(data/ace/v52_subset/, data/ace/o3_l2_v52/), which are not shipped: obtain the
release from the ACE team and run the two fetch/reduce_ace_*.py scripts
(fetch/README.md).  Without them these steps are skipped and their archived
results in outputs/ and figures/ are used.  Steps marked LINE read the HITRAN
line lists of the 1042-1319 cm^-1 window, also not shipped: run
python fetch/fetch_hitran_lines.py (a minute) to enable them.  Steps marked HITRAN need the HITRAN-derived cross-section
cache (data/trace_gases/xsec_cache/), which is shipped for the bands used.
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
R = ROOT / "reproduce"

# (key, script and args, produces, runtime note, heavy?)
STEPS = [
    ("peak",   ["silica_peak_wavelength.py"],            "outputs/silica_peak_wavelength.txt (Sect. 3.1: 8.80 um)", "s", False),
    ("psd",    ["silica_element_psd_variation.py"],      "outputs/silica_element_psd_variation.txt (Sect. 3.1)", "s", False),
    ("mass",   ["reservoir_mass_saod.py"],               "outputs/reservoir_mass_saod.json (Appendix A)", "1 min", False),
    ("figA1",  ["fit_segev_psd.py"],                     "figures/segev_psd_fit.png (Fig. A1)", "s", False),
    ("figA2",  ["reproduce_glossac_tropical_saod.py", "--paper"], "figures/glossac_tropical_saod.png (Fig. A2)", "s", False),
    ("calbg",  ["calibrate_background_fine_gray.py"],    "outputs/ace_v52/background_fine_gray.json, figures/ace_gray_term.png (Sect. 2.2, App. I: the calibrated background, one fine sulfate mode and a gray term; round 127)", "1 min", False),
    ("settle", ["coarse_droplet_settling.py"],           "outputs/coarse_droplet_settling.json (App. I, App. J: fall speed of micron-sized and 150-250 nm sulfate droplets at 20 and 12 km)", "s", False),
    ("cbt",    ["calibrated_background_thresholds.py"],  "outputs/calibrated_background_thresholds.json (Sect. 3, Table 1)", "30-60 min", True),
    ("cbp",    ["calibrated_background_problem.py"],     "outputs/calibrated_background_problem.json (Sect. 2, Table C1)", "~1 h", True),
    ("fig1",   ["plot_slant_od_landscape_paper.py"],     "figures/slant_od_landscape.png (Fig. 1)", "1 min", False),
    ("ksweep", ["ksweep_scaling.py"],                    "outputs/ksweep_scaling.json (App. D: the 1/sqrt(N) scaling of the visible/NIR-only threshold and its value at 100 channels, from the channel-count scan of step cbp; round 115)", "s", False),
    ("fig2",   ["plot_refractive_index_paper.py"],       "figures/refractive_index_problem.png (Fig. 2)", "1 min", False),
    ("fig3",   ["plot_spectral_shapes_paper.py"],        "figures/spectral_shapes_problem.png (Fig. 3)", "1 min", False),
    ("fig5",   ["ace_mir_aerosol.py"],                   "figures/ace_mir_aerosol.png (Fig. 5), outputs/ace_v52/*", "3 min", False),
    ("null",   ["ace_fullspectrum_retrieval.py"],        "outputs/ace_v52/fullspectrum*.json (Sect. 4.3 null test)", "5 min", False),
    ("roster", ["window_vis_roster_sweep.py"],           "outputs/window_vis_roster_sweep.json (Sect. 3.2 roster variants)", "10 min", True),
    ("nulllat",["ace_nulltest_latitude.py"],             "outputs/ace_v52/nulltest_latitude.{json,_fits.csv} (App. M: the full-spectrum null test at 20-25 N, 35-55 N and inside the Antarctic vortex; round 115; run after null)", "1 min", False),
    ("nullc",  ["ace_nulltest_convention.py"],           "outputs/ace_v52/nulltest_convention.json (per-shell convention)", "2 min", False),
    ("spike",  ["ace_spike_test.py"],                    "outputs/ace_v52/spike_test.json (Sect. 4.3 injection-recovery test)", "1 min", False),
    ("ruang",  ["ace_ruang_bandshape.py"],               "Sect. 4.3 Ruang numbers", "2 min", False),
    ("elem",   ["ace_element_sampling.py"],              "outputs/ace_v52/element_sampling.json (Sect. 4.1)", "s", False),
    ("epoch",  ["ace_floor_epoch_check.py"],             "Sect. 4.2 epoch floors", "s", False),
    ("floor1", ["ace_floor/residual_floor_pipeline.py", "--sample", "data/ace_floor/sample.csv", "--output", "data/ace_floor/w0p1", "--config", "data/ace_floor/w0p1/config.json"], "data/ace_floor/w0p1 (Appendix E, 0.1-um element)", "30 min", True),
    ("floor25",["ace_floor/residual_floor_pipeline.py", "--sample", "data/ace_floor/sample.csv", "--output", "data/ace_floor/w0p25", "--config", "data/ace_floor/w0p25/config.json"], "data/ace_floor/w0p25 (Appendix E, 0.25-um check)", "30 min", True),
    ("floorc", ["ace_floor/residual_floor_pipeline.py", "--sample", "data/ace_floor/sample.csv", "--output", "data/ace_floor/w0p1_c880", "--config", "data/ace_floor/w0p1_c880/config.json"], "data/ace_floor/w0p1_c880 (the design grid centred on 8.80 um; floors of Sects. 3-6)", "25 min", True),
    ("tabE1",  ["ace_floor/residual_floor_paper1.py"],   "tables/ace_residual_floors.tex, figures/ace_floor_atlas.png (Table E1, Fig. E1)", "s", False),
    ("design", ["design_sensitivity_calibrated.py"],     "outputs/design_sensitivity_calibrated.json, figures/design_sensitivity_calibrated.png (Table 2, Fig. F2)", "20 min", True),
    ("resol",  ["resolution_sensitivity_calibrated.py"], "outputs/resolution_sensitivity_calibrated.json, figures/resolution_sensitivity_calibrated.png (Table F1, Fig. F1)", "20 min", True),
    ("nullr",  ["ace_nulltest_resolution.py"],           "outputs/ace_v52/nulltest_resolution.json (Table F1, ACE column)", "10 min", True),
    ("mat",    ["materials_calibrated_thresholds.py"],   "outputs/materials_calibrated/results.json (Table 3)", "20 min", True),
    ("fig6",   ["detectability_2d_calibrated.py"],       "outputs/detectability_2d_calibrated/results.json, figures/detectability_2d_mass_contours.png (Sect. 6, Fig. 6)", "35 min", True),
    ("oe",     ["run_o3_removal_error.py"],              "outputs/o3_removal/* (Appendix D budget scenario)  [HITRAN]", "20 min", True),
    ("floorw", ["gas_removal_floor_880_widths.py"],      "outputs/round43_tracegas/gas_removal_floor_widths.csv (Appendix D budget)  [HITRAN]", "1 min", True),
    ("snr",    ["snr_integration_time_trade.py"],        "outputs/snr_trade/* (Appendix D SNR behaviour)  [HITRAN]", "1 min", True),
    ("det",    ["mir_detector_etc.py"],                  "Appendix D detector numbers", "s", False),
    ("onion",  ["onion_peel_geometry_exact.py"],         "outputs/onion_peel_geometry_exact.txt (Appendix B: exact onion-peel gain, edge vs centre grid)", "s", False),
    ("m2",     ["m2_vertical_correlation_floor.py"],     "outputs/m2_vertical_correlation_floor.json (Appendix D.6: coherent vs independent conversion of the floor)", "s", False),
    ("far",    ["false_alarm_trials.py"],                "outputs/false_alarm_trials.txt (Sect. 5: trials factor and false-alarm rate)", "s", False),
    ("o3lat",  ["o3_slant_latitude_proxy.py"],           "outputs/o3_slant_latitude_proxy.txt (AFGL cross-check of the slant ozone load vs latitude; superseded in the text by o3meas)", "s", False),
    ("o3meas", ["o3_slant_latitude_measured.py"],        "outputs/o3_slant_latitude_measured.{json,txt} (Sect. 6: slant ozone load vs latitude from the ACE v5.2 O3 retrievals; RC2 S1)", "s", False),
    ("fig6o3", ["detectability_2d_calibrated.py", "--o3-latitude", "outputs/o3_slant_latitude_measured.json"], "outputs/detectability_2d_calibrated/results_o3lat.json, figures/detectability_2d_mass_contours_o3lat.png (Sect. 6: the map with the latitude-dependent floor; RC2 S1)", "21 min", True),
    ("tab53",  ["paper1_tables_round53.py"],             "tables/element_width_scan.tex, tables/nulltest_conventions.tex (Table F1, the null-test convention table)", "s", False),
    ("limb",   ["check_limb_emission_baseline.py"],      "Appendix D limb-emission ratio  [HITRAN]", "1 min", True),
    ("cont",   ["mir_continuum_gas_od.py"],              "Sect. 3.4 continuum optical depths  [HITRAN: needs the full cache, fetch/]", "1 min", True),
    ("cfc",    ["verify_cfc_contribution.py"],           "Appendix D CFC-12 residual  [HITRAN: needs the full cache, fetch/]", "1 min", True),
    ("highres",["highres_gas_removal_budget.py", "silica"], "Sect. 4 line-resolved budget  [HITRAN]", "1 min", True),
    ("stT",    ["analyze_st_temperature_sensitivity.py"], "Appendix D S(T) table  [HITRAN line lists]", "8 min", True),
    ("lines",  ["analyze_hitran_o3_line_uncertainty.py"], "Appendix D line-scatter check  [HITRAN line lists]", "5 min", True),
    # paper 1 rounds 62-63 (co-author review, October 2026)
    ("gepoch", ["glossac_epoch_check.py"],                "outputs/glossac_epoch_check.txt (Sect. 2.2: the 20-25N anchor on the SAGE III/ISS-only epoch)", "s", False),
    ("obs",    ["signal_vs_background.py"],               "outputs/signal_vs_background.json (Sect. 1, 8: 0.1 Tg in particles per cm3, column density, optical-depth fractions)", "1 min", False),
    ("coat",   ["sensitivity_sulfate_coating.py"],        "outputs/sulfate_coating.json (Appendix F: sulfate shell on the silica cores)", "8 min", True),
    ("comp",   ["sensitivity_composite_particle.py"],     "outputs/composite_particle.json (Appendix F, Sects. 5, 7: calcite core in a silica shell)", "8 min", True),
    ("tabB1",  ["tableB1_predicted.py"],                 "tables/sage3_level2_errors.tex predicted column (Table B1, exact onion-peel gain; referee round 4, T2)", "s", False),
    ("tablat", ["latitude_scenarios.py"],                "outputs/latitude_scenarios.json, tables/latitude_scenarios.tex (Sect. 6 error scenarios from the archived maps; referee round 4, item 8)", "s", False),
    ("ash",    ["ace_ash_positive_control.py"],           "outputs/ace_v52/ash_positive_control.{csv,json}, figures/ace_ash_positive_control.png (Sect. 4.3: positive control on the Lecours et al. 2026 ash spectra)", "5 min", False),
    # paper 1 round 70 (referee round 5, October 2026)
    ("closure",["element_observable_closure.py"],         "outputs/element_observable_closure.{json,npz}, figures/scisat_ace_atlas_874.png (App. D element-observable budget, joint 38-parameter retrieval, SNR scan, response sensitivity, Monte Carlo closure; Tables 2, D2-D3, Fig. 3; items 1-3)  [HITRAN: shipped 0.0025-cm^-1 grids + carved line lists; hitran-api for the partition sums]", "45 min", True),
    ("fig4",   ["plot_ace_atlas_figure.py"],             "figures/scisat_ace_atlas_874.png, outputs/atlas_figure.json (Fig. 3: the ACE-FTS atlas at native sampling with the individual gases and the element observable, from the closure archive; round-72 layout, ported in RC10; runs after closure, which draws the earlier version to the same file, since round 127; plot_ace_atlas_element.py draws the earlier element-only version)", "10 s", False),
    ("rank",   ["marginal_rank.py"],                      "outputs/marginal_rank.{json,txt} (App. C: every archived configuration re-evaluated with the SVD marginalization; item 6)", "3 min", False),
    ("ranktest",["marginal_rank_tests.py"],               "stdout: the sparse/rank checks of marginal() (the four tests of tests/test_package.py)", "s", False),
    ("lat70",  ["latitude_declared_level.py"],            "outputs/latitude_declared_level.json (Sect. 6 on the declared 20.47-km model level: plume factors, coverage, vertical response, campaign covariance; item 7)", "1 min", False),
    ("radio",  ["radiometric_budget.py"],                 "outputs/radiometric_budget.{json,txt}, tables/radiometric_budget.tex (Table D5: the sourced radiometric budget; item 8)", "s", False),
    ("uniax",  ["materials_uniaxial.py"],                 "outputs/materials_uniaxial.json, tables/optical_constants_provenance.tex (Table 8 under the Clausius-Mossotti orientation average, Table A1, optical-constant perturbations; item 9)", "30 min", True),
    ("tail",   ["psd_tail_coagulation.py"],               "outputs/psd_tail_coagulation.json (App. A: measured PSD tail, settling, coagulation bookkeeping; item 9)", "5 min", False),
    ("nulld",  ["ace_nulltest_diagnostics.py"],           "outputs/ace_v52/nulltest_diagnostics.{json,_perocc.csv} (Sect. 4.3, Tables 3-4: weighting and mask, chi2 and coverage, conditioning, nonlinear backgrounds, null drift, ash paired residuals; items 4-5)", "15 min", True),
    # paper 1 rounds 71 and 74 (referee rounds 5 follow-up and 6, October 2026)
    ("farir71", ["materials_farir_uniaxial.py"],           "outputs/materials_farir_uniaxial*.json (Table 8 far-infrared and red-extension columns under the orientation-averaged optics; round 71)", "~1 h per material", True),
    ("comp71",  ["sensitivity_composite_particle_uniaxial.py"], "outputs/composite_particle_uniaxial.json (Table F2 calcite-core rows under the orientation-averaged optics; round 71)", "8 min", True),
    ("nlrefit", ["ace_nulltest_nonlinear_refit.py"],       "outputs/ace_nulltest_nonlinear_refit*.{json,csv} (Sect. 4.3: converged nonlinear Mie-in-the-loop refit of the 101 null occultations; round 71)", "hours", True),
    ("fpc",     ["closure_flat_prior_check.py"],           "outputs/closure_flat_prior_check.json (App. D: the round-70 joint model under a flat aerosol prior; round 74)", "10 s", False),
    ("umodel",  ["uncertainty_model.py"],                  "outputs/uncertainty_model.{json,_audit.npz} (Table 2, App. D4, D9: the adopted measurement model and its scenarios, the audit of the joint retrieval, prior scan, response derivatives, multi-tangent geometry; round 74 items 2-5, 7)", "10 s", False),
    ("cvar",    ["closure_variants.py"],                   "outputs/closure_variants.json (Table D3: fixed databases, out-of-prior truths, alternative sulfate member, line widths, intervals; round 74 item 3)", "15 min", True),
    ("gconv",   ["grid_convergence.py"],                   "outputs/grid_convergence.{json,npz} (App. D4: 0.005/0.0025/0.00125-cm^-1 grids; needs the 0.00125 grids from fetch/build_finegrid_window.py 0.00125; round 74 item 3)  [HITRAN]", "5 min + 25 min of grids", True),
    ("mscat",   ["materials_scattering.py"],               "outputs/materials_scattering.json (Sect. 7, App. F4: Rayleigh factors, absorption/scattering on the reference PSD, perturbation envelopes under the adopted optics; round 74 item 6)", "30 min", True),
    ("mprim",   ["materials_primary.py"],                  "outputs/materials_primary.json (Table 8 'adopted model' column; round 74 item 2)", "1 min", False),
    ("radobs",  ["radiometric_budget_observable.py"],      "outputs/radiometric_budget_observable.json, tables/radiometric_budget.tex (Table D5 at the element observable with separated noise terms; round 74 item 7)", "s", False),
    ("nullb",   ["ace_null_baseline.py"],                  "outputs/ace_null_baseline.json (Sects. 4.3, 5.3: coverage about zero, year-level drift error, prospective split, secular injection through the baseline procedure; round 74 item 8)", "10 s", False),
    # paper 1 round 75 (completion of referee round 6, October 2026): the adopted model carried through the scans, maps, far-infrared, shells and optics
    ("engine",  ["adopted_model_engine.py"],              "self-test of the adopted-model engine at any tangent height (round 75)", "15 s", False),
    ("robust",  ["adopted_robustness.py"],                "outputs/adopted_robustness.json, tables/robust_summary.tex, tables/altitude_scan.tex (Table 6 and Table F3 under the adopted model; round 75)", "4 min (Mie builds cached)", True),
    ("lat75",   ["adopted_latitude.py"],                  "outputs/adopted_latitude.json, outputs/detectability_2d_calibrated/map_pm41_adopted.npz, tables/latitude_scenarios.tex, figures/detectability_2d_mass_contours_adopted.png (Sect. 6, Table 7, Fig. 5 under the adopted model; round 75)", "10 min", True),
    ("mtan",    ["multitangent_retrieval.py"],            "outputs/multitangent_retrieval.json (App. D9: the multi-tangent forward and inverse model with field of view, sampling, common-reference and cross-height covariance; round 75)", "5 min", True),
    ("farad",   ["farir_adopted.py"],                     "outputs/farir_adopted.json (Table 8 'band + far-IR, adopted model' column; round 75)", "10 min (far-IR backgrounds cached)", True),
    ("dda",     ["dda_uniaxial.py"],                      "outputs/dda_uniaxial.json (App. F4: discrete-dipole solution for the uniaxial spheres against the two scalar prescriptions; round 75)", "30 min, 4 processes", True),    # paper 1 round 76 (referee round 7, October 2026)
    ("close76", ["closure_final.py"],                     "outputs/closure_final.json (Tables D4-D5: closure test of the final estimator, 47 rows + triplet, adopted covariance, flat aerosol prior; misspecification rows; round 76 item 1)", "40 min", True),
    ("gasb76",  ["gas_budget_conditioning.py"],           "outputs/gas_budget_conditioning.json (Table D2: the 8.80-um gas budget by its conditioning; the silica posterior decomposition; round 76 items 2-3)", "10 s", False),
    ("trend76", ["ace_null_trend.py"],                    "outputs/ace_null_trend.json (Sects. 4.3, 5.3: the frozen pre-deployment trend rule and its tests; round 76 item 7)", "10 s", False),
    ("lattab",  ["adopted_latitude.py", "--table"],       "tables/latitude_scenarios.tex (Table 8 with contiguous latitude intervals, from the archived maps; round 76 item 5)", "s", False),
    ("stable78", ["closure_stability.py"], "outputs/closure_stability.json (all-draw convergence audit and refinement)", "40 min", True),
    ("tabD2",  ["element_closure_table.py"],              "tables/element_closure.tex (Tables D2-D3) from the closure archive", "s", False),
    # paper 1 rounds 81-97 (manuscript restructured into Sects. 1-9 and Appendices A-M, window option removed; RC10)
    ("figlat",  ["adopted_latitude.py", "--figure"],      "figures/detectability_2d_mass_contours_adopted.png (Fig. 4, band curves only) redrawn from the archived adopted map", "s", False),
    ("inj103",  ["inj103_adopted.py"],                    "outputs/inj103_adopted.json (App. M: the 103-hPa injection under the adopted model)", "s", False),
    ("restored",["restored_results_adopted.py"],          "outputs/restored_results_adopted.json (Sects. 5, 7; Apps. D, K, L: coating, composite, optical-constant perturbations, agglomeration readability and channel choices under the adopted model; reads the shipped profile cache, ~1 h of Mie integrals without it)", "1 min", False),
    ("outer",   ["outer_elements_gas.py"],                "outputs/outer_elements_gas.json (Sect. 3, App. K: what the 32 outer elements carry, their gas-removal tolerance and a proxy explicit gas model)", "10 s", False),
    ("norm",    ["silica_layer_normalization.py"],        "outputs/silica_layer_normalization.json (App. B: mass-closure constant kappa and n_p(20 km) per Tg, converged in the altitude grid)", "s", False),
    ("dgr",     ["density_geometry_revisit.py"],          "outputs/density_geometry_revisit.json, figures/injection_geometry.png (abstract, Sects. 1-2 and 6, App. M: particle densities at the sensitivity, equatorial injection, orbit revisit statistics; round 101)", "20 s", False),
    ("mdc",     ["mass_density_conversion.py"],           "outputs/mass_density_conversion.json, tables/mass_density_conversion.tex (Table 1, Sect. 2; abstract and Sect. 1: aerosol mass against local particle number density for four assumed distributions; round 123)", "10 s", False),
]

# Steps that read the ACE-FTS release extracts, which are not shipped (fetch/README.md).
NEEDS_ACE = {"fig5", "null", "spike", "ruang", "ash", "floor1", "floor25", "floorc", "nullr", "nulld", "nlrefit"}
NEEDS_ACE_O3 = {"o3meas"}
NEEDS_ACE_LAT = {"nulllat"}     # also reads the mid-latitude and Antarctic residual sets
# Steps that read the HITRAN line lists of the 1042-1319 cm^-1 window (the adopted-model engine and the
# closure family), which are not shipped: python fetch/fetch_hitran_lines.py downloads them in a minute.
NEEDS_LINES = {"fpc", "umodel", "mprim", "engine", "gasb76", "lattab", "figlat", "restored", "outer",
               "closure", "cvar", "gconv", "robust", "lat75", "mtan", "farad", "dda", "close76", "stable78"}
LINES = [ROOT / "data" / "trace_gases" / "hitran_cache" / f"cont_{g}_1042_1319.data" for g in ("o3", "n2o", "ch4", "h2o")]
ACE_RESIDUAL = ROOT / "data" / "ace" / "v52_subset" / "residual"
ACE_O3 = ROOT / "data" / "ace" / "o3_l2_v52" / "o3_profiles_v52.csv.gz"
ACE_LAT = [ROOT / "data" / "ace" / "v52_subset" / d for d in ("residual", "residual_nhmid", "residual_ant")]


def missing_ace(key):
    return ((key in NEEDS_ACE and not ACE_RESIDUAL.is_dir()) or (key in NEEDS_ACE_O3 and not ACE_O3.exists())
            or (key in NEEDS_ACE_LAT and not all(d.is_dir() for d in ACE_LAT)))


LINES_O3_WIDE = ROOT / "data" / "trace_gases" / "hitran_cache" / "cont_o3_541_1644.data"   # step "lines" only


def missing_lines(key):
    if key == "lines":
        return not (LINES_O3_WIDE.exists() and LINES_O3_WIDE.stat().st_size > 0)
    return key in NEEDS_LINES and not all(f.exists() and f.stat().st_size > 0 for f in LINES)


FAST = [k for k, *_ in STEPS if not [s for s in STEPS if s[0] == k][0][4]]


def product_stamps():
    from reproduce.compare_reference import PAIRS
    return {name: (ROOT/name).stat().st_mtime_ns if (ROOT/name).exists() else None
            for name, _ in PAIRS}


def run(step, receipt):
    key, args, produces, note, heavy = step
    print(f"\n=== {key}: {args[0]} -> {produces}  ({note})", flush=True)
    before = product_stamps()
    t = time.time()
    r = subprocess.run([PY, str(R / args[0]), *args[1:]], cwd=ROOT)
    print(f"=== {key}: exit {r.returncode} in {time.time()-t:.0f} s", flush=True)
    from datetime import datetime, timezone
    import hashlib
    import json
    finished = datetime.now(timezone.utc).isoformat()
    touched = [name for name, stamp in product_stamps().items() if stamp != before[name]]
    for name in touched:
        receipt["products"].pop(name, None)
        if r.returncode == 0 and (ROOT/name).exists():
            receipt["products"][name] = dict(step=key, finished_utc=finished,
                sha256=hashlib.sha256((ROOT/name).read_bytes()).hexdigest())
    receipt["steps"].append(dict(step=key, command=[PY, str(R/args[0]), *args[1:]],
        exit_code=r.returncode, seconds=time.time()-t, finished_utc=finished,
        script_sha256=hashlib.sha256((R/args[0]).read_bytes()).hexdigest(), touched_products=touched))
    (ROOT/"outputs/reproduction_run.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true", help="figures/tables from the shipped archives (default)")
    g.add_argument("--full", action="store_true", help="recompute every archive first")
    g.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", metavar="KEY")
    a = ap.parse_args()
    if a.list:
        for k, args, prod, note, heavy in STEPS:
            ace = "ACE " if k in NEEDS_ACE | NEEDS_ACE_O3 | NEEDS_ACE_LAT else "LINE" if k in NEEDS_LINES else "    "
            print(f"{k:8s} {'FULL ' if heavy else 'fast '} {ace}{note:10s} {args[0]:42s} {prod}")
        return
    keys = a.only or ([s[0] for s in STEPS] if a.full else FAST)
    unknown = set(keys)-{s[0] for s in STEPS}
    if unknown:
        ap.error(f"unknown step(s): {sorted(unknown)}")
    receipt = dict(requested_steps=keys, steps=[], products={},
                   note="Products rewritten by successful steps in this invocation; hashes tie this receipt to current files. Archives not touched are not regenerated.")
    skipped = [k for k in keys if missing_ace(k)]
    for k in skipped:
        print(f"=== {k}: skipped, the ACE-FTS release extracts are not present (fetch/README.md); the archived result is kept", flush=True)
    receipt["skipped_no_ace_data"] = skipped
    nolines = [k for k in keys if missing_lines(k) and k not in skipped]
    for k in nolines:
        print(f"=== {k}: skipped, the HITRAN line lists are not present (python fetch/fetch_hitran_lines.py); the archived result is kept", flush=True)
    receipt["skipped_no_hitran_lines"] = nolines
    failed = [s[0] for s in STEPS if s[0] in keys and s[0] not in skipped + nolines and run(s, receipt) != 0]
    print("\nDONE" + (f" (skipped, no ACE-FTS data: {skipped})" if skipped else "")
          + (f" (skipped, no HITRAN line lists: {nolines})" if nolines else "") + (f" (failed: {failed})" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
