"""The evaluation page (evaluation.html): the leading candidates against E3SM with the analyses of the ACE
papers (Duncan et al. 2024; Wu et al. 2025, 2026; Clark et al. 2025; McGibbon et al. 2026). Reads the outputs of
scripts/climate_analysis.py.

    python scripts/build_eval.py
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_report import OUT, _img, _page, _table  # noqa: E402

SRC = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp/climate/analysis")


def f(x, fmt="{:.2f}"):
    return "–" if x is None else fmt.format(x)


def main():
    s = json.loads((SRC / "summary.json").read_text())
    d = OUT / "eval"
    d.mkdir(exist_ok=True)
    for p in SRC.glob("*.png"):
        shutil.copy(p, d / p.name)
    img = lambda n, alt: _img(f"eval/{n}", alt) if (d / n).exists() else ""  # noqa: E731
    M = s["models"]
    parts = [f"""<h1>Evaluation against E3SM: the leading candidates</h1>
<p class="lede">The analyses of the Ai2 Climate Emulator papers (Duncan et al. 2024; Wu et al. 2025, 2026; Clark et al. 2025;
McGibbon et al. 2026) applied to v8, v9-fix, v9-fix with top-level damping, and <b>v10</b>: the v9-fix network run with a weak
state dissipation that removes the grid-scale instability behind the old 10–13-year runaway.</p>
<p class="muted">Free runs: {s['period']} with true forcings and prescribed ocean temperature,
{', '.join(f'{m}: {n} seeds' for m, n in s['seeds'].items())}; all with the correctors, patch jitter and the seam filter (v10 applies
the filter and its dissipation before the correctors). E3SM and every model go through the same code
(<code>scripts/climate_run.py</code>, <code>scripts/climate_analysis.py</code>). Where a paper's analysis needs something this AMIP
setup lacks (a slab or dynamic ocean, CO₂ forcing), the closest equivalent is used and said so.</p>
<nav class="toc"><div><b>Summary</b><a href="#scorecard">Scorecard</a><a href="#stability">Long-term stability</a></div>
<div><b>Mean climate</b><a href="#mean">Time means</a><a href="#precip">Precipitation</a><a href="#evolution">Evolution and energy</a></div>
<div><b>Variability</b><a href="#variability">ENSO, MJO, vortex</a><a href="#tc">Tropical cyclones</a></div>
<div><b>Responses</b><a href="#weather">Weather and calibration</a><a href="#gfmip">SST Green's functions</a></div></nav>"""]
    # time mean
    tm = s["time_mean_rmse"]
    keys = ["PS", "TS", "T_0", "T_3", "T_7", "U_0", "U_3", "U_7", "specific_total_water_7", "surface_precipitation_rate",
            "FLUT", "top_of_atmos_upward_shortwave_flux", "net_TOA_down"]
    rows = []
    for k in keys:
        if k not in tm:
            continue
        rows.append([k] + [f"{f(tm[k][m]['rmse'], '{:.3g}')} ({f(tm[k][m].get('noise_floor'), '{:.2g}')})" for m in M]
                    + [f"{f(tm[k][m]['bias'], '{:+.3g}')}" for m in M])
    parts.append("<h2 id='mean'>Time-mean climate</h2>"
                 "<p><b>Bias maps</b> (McGibbon et al. Fig. 1; Wu et al. 2026 Fig. 2): near-surface (level 7) temperature, "
                 "precipitation, low-level wind and net top-of-atmosphere radiation, seed 0, with area-weighted RMSE.</p>"
                 + img("bias_maps.png", "time-mean bias maps")
                 + "<p><b>RMSE of the time mean, every variable</b> (Clark et al. Fig. 2; McGibbon et al. Fig. 2), divided by a "
                   "noise floor: the RMSE between two seeds of the same model, i.e. what internal variability alone gives "
                   "over this period (a ratio near 1 is as good as the period allows).</p>"
                 + img("rmse_noise.png", "RMSE vs noise floor")
                 + _table(["variable"] + [f"{m}: RMSE (noise floor)" for m in M] + [f"{m}: global bias" for m in M], rows)
                 + "<p><b>Taylor diagram</b> (Wu et al. 2026 Fig. 3) of every level's time-mean T, U, V and water, and the "
                   "<b>zonal-mean temperature profile bias</b> (Clark et al. Fig. 4; mass-weighted RMSE in each title).</p>"
                 + img("taylor.png", "Taylor diagram") + img("zonal_T.png", "zonal-mean temperature bias"))
    # precipitation
    pp = s["precip_percentiles"]
    rows = []
    for reg, dd in pp.items():
        for lab, q in dd.items():
            rows.append([reg.replace("_", " "), lab] + [f"{q[k]:.1f}" for k in sorted(q)])
    mo = s.get("moisture", {})
    parts.append("<h2 id='precip'>Precipitation</h2>"
                 "<p><b>Daily precipitation distributions</b> (Wu et al. 2026 Fig. 4; Clark et al. Fig. 6; McGibbon et al. Fig. 3a; "
                 "Duncan et al.): global, tropical ocean (10°S–10°N) and CONUS, all days of all seeds, with E3SM's 99th "
                 "(dotted) and 99.99th (dashed) percentiles.</p>" + img("precip_pdf.png", "daily precipitation PDFs")
                 + _table(["region", "source", "99th pct (mm/day)", "99.9th", "99.99th"], rows)
                 + "<p><b>Spatial structure</b> (McGibbon et al. Fig. 3b): spherical power spectrum of daily precipitation. "
                 + ", ".join(f"{m} keeps {v:.0%} of E3SM's power at total wavenumbers ≥ 100" for m, v in s["precip_spectrum_ratio_l100"].items())
                 + ".</p>" + img("precip_spectrum.png", "precipitation spectrum")
                 + "<p><b>Tropical precipitation in time</b> (McGibbon et al. Fig. 4): daily precipitation averaged over "
                   "10°S–10°N through 2008 (the last full year before any candidate drifts).</p>" + img("hovmoller.png", "precipitation Hovmoller")
                 + "<p><b>Moisture budget</b> (Duncan et al.): global time-mean precipitation and evaporation (LHFLX/L<sub>v</sub>), "
                   "and the RMSE of the P − E map against E3SM.</p>"
                 + _table(["source", "P (mm/day)", "E (mm/day)", "P − E map RMSE vs E3SM (mm/day)"],
                          [[k, f(v["P_mm_day"], "{:.3f}"), f(v["E_mm_day"], "{:.3f}"), f(v["P_minus_E_map_rmse_vs_E3SM"], "{:.3f}")] for k, v in mo.items()]))
    # evolution
    an = s["annual"]
    rows = []
    for v, dd in an.items():
        for m, q in dd.items():
            rows.append([v, m, f(q["bias"], "{:+.3g}"), f(q["corr"]), f(q["crps"], "{:.3g}"), str(q["rank_hist"])])
    en = s.get("energy", {})
    parts.append("<h2 id='evolution'>Climate evolution</h2>"
                 "<p><b>Annual global means</b> (McGibbon et al. Figs. 5–7; Clark et al. Fig. 7): near-surface and "
                 "stratospheric temperature and water, every seed against E3SM, with the fair CRPS of the seed ensemble and "
                 "the rank of E3SM among the seeds (a calibrated ensemble ranks it uniformly).</p>"
                 + img("annual_series.png", "annual global means")
                 + _table(["variable", "model", "bias", "correlation with E3SM", "fair CRPS", "rank histogram"], rows)
                 + "<p><b>Energy conservation</b> (Clark et al. Fig. 9): the 6-hourly change of the global total energy path "
                   "against the net energy flux into the atmosphere computed from the predicted fluxes.</p>"
                 + img("energy.png", "energy budget")
                 + _table(["source", "mean d(energy)/dt (W/m²)", "mean net flux in (W/m²)", "mean residual", "rms residual", "mean net TOA (W/m²)"],
                          [[k, f(v["mean_dEdt"]), f(v["mean_net_flux"]), f(v["residual_mean"]), f(v["residual_rms"]), f(v["toa_net_mean"])] for k, v in en.items()]))
    # variability
    rows = [[m, f(v["precip"]["corr"]), f(v["precip"]["rmse"], "{:.3f}"), f(v["U_7"]["corr"]), f(v["U_7"]["rmse"], "{:.3f}")] for m, v in s["enso"].items()]
    mj = s.get("mjo", {})
    rows2 = [[k, f(v.get("pattern_corr")), f(v.get("speed_m_s"), "{:.1f}")] for k, v in mj.items()]
    vx = s.get("vortex", {})
    rows3 = [[k] + [f"{v[h]['mean']:.1f} / {v[h]['max_cycle']:.1f}" for h in ("60N", "60S")] for k, v in vx.items()]
    ms = s.get("monthly_std_ratio", {})
    rows4 = [[m] + [f(v.get(k)) for k in ("surface_precipitation_rate", "T_7", "U_3", "PS", "T_0")] for m, v in ms.items()]
    parts.append("<h2 id='variability'>Variability</h2>"
                 "<p><b>ENSO</b> (McGibbon et al. Figs. 8–9; Wu et al. 2026 Fig. 5c): regression of monthly precipitation "
                 "and low-level zonal wind on the Niño-3.4 index (from the prescribed SST, identical in all runs).</p>"
                 + img("enso.png", "ENSO regressions")
                 + _table(["model", "precip pattern corr", "precip RMSE (mm/day per σ)", "U_7 pattern corr", "U_7 RMSE (m/s per σ)"], rows)
                 + "<p><b>MJO</b> (McGibbon et al. Fig. 20): lag correlation of 20–100-day filtered 10°S–10°N precipitation "
                   "against its 80–100°E mean; eastward speed from the lag-correlation maximum between 60°E and 180°E.</p>"
                 + img("mjo.png", "MJO lag correlation") + _table(["source", "pattern corr with E3SM", "eastward speed (m/s)"], rows2)
                 + "<p><b>Polar vortex</b> (McGibbon et al. Fig. 21): zonal-mean wind at the top level at 60°N and 60°S through the year.</p>"
                 + img("vortex.png", "polar vortex annual cycle")
                 + _table(["source", "60°N: mean / seasonal max (m/s)", "60°S: mean / seasonal max"], rows3)
                 + "<p><b>Monthly variability</b> (Wu et al. 2026): global mean of the standard deviation of deseasonalized "
                   "monthly anomalies, ratio to E3SM (1 = right).</p>"
                 + _table(["model", "precipitation", "T_7", "U_3", "PS", "T_0"], rows4))
    tc = s.get("tc", {})
    parts.append("<h2 id='tc'>Tropical cyclones</h2>"
                 "<p>(McGibbon et al. Figs. 10, 19.) A simplified TempestExtremes-like tracker applied identically to E3SM "
                 "and the models: a 6-hourly surface-pressure minimum over ocean within ~4.5°, closed by a 200 Pa rise "
                 "within ~6°, with a warm core (level-3 temperature 0.5 K above its surroundings), equatorward of 40° at "
                 "genesis; stitched within 8°, lasting ≥ 54 h with level-7 wind ≥ 10 m/s for ≥ 8 steps. The level-7 wind "
                 "(~950 hPa) stands in for 10 m wind, surface pressure for sea-level pressure (equivalent over ocean).</p>"
                 + img("tc_tracks.png", "tropical cyclone tracks")
                 + _table(["source", "tracks per year", "median lifetime-min PS (Pa)", "median lifetime-max level-7 wind (m/s)"],
                          [[k, f(v["per_year"], "{:.1f}"), f(v["min_ps_median"], "{:.0f}"), f(v["max_wind_median"], "{:.1f}")] for k, v in tc.items()]))
    wx = s.get("weather")
    if wx:
        rows = [[m, v] + [f"{q[v]['rmse_d5']:.3g}", f"{q[v]['crps_d5']:.3g}", f"{q[v]['spread_skill_d1']:.2f}", f"{q[v]['spread_skill_d5']:.2f}"]
                for m, q in wx.items() for v in ("PS", "T_7", "U_3", "surface_precipitation_rate")]
        parts.append("<h2 id='weather'>Weather skill and ensemble calibration</h2>"
                     "<p>(McGibbon et al. Figs. 13–14.) 52 weekly starts in 2012 (a blind year), 8 members, 10 days: RMSE "
                     "of the ensemble mean (dashed: one member), spread / skill (skill corrected for the finite ensemble), "
                     "and the rank of E3SM in the ensemble pooled over grid points, starts and leads 1–10 days. v10's skill and "
                     "calibration are those of v9-fix to the third digit: the dissipation is negligible over 10 days.</p>"
                     + img("weather.png", "weather skill and calibration")
                     + _table(["model", "variable", "RMSE day 5", "CRPS day 5", "spread/skill day 1", "spread/skill day 5"], rows))
    gf = s.get("gfmip")
    ls = s.get("local_sst_sensitivity", {})
    if gf:
        rc = gf["reconstruction"]
        rows_ls = [[k, f(v["net_TOA_down_abs"]), f(v["FLUT_abs"], "{:.1f}"), f(v["top_of_atmos_upward_shortwave_flux_abs"], "{:.1f}"),
                    f(v["surface_precipitation_rate_abs"])] for k, v in ls.items()]
        v10g = gf.get("official_patches")
        if v10g:
            off_note = ""
            gd10 = SRC.parent.parent / "gfmip"
            cb = gd10 / "v10" / "control-b8.npz"
            singles = [np.load(f)["annual"][1:10, 0].mean() for f in [gd10 / "v10" / "control.npz"]
                       + [gd10 / f"v10-ctl-s{k}" / "control.npz" for k in (1, 2)] if f.exists()]
            if cb.exists() and singles:
                c8 = np.load(cb)["annual"][1:]
                m8, sd8 = float(c8.mean()), float(c8.mean(0).std(ddof=1))
                ms = float(np.mean(singles))
                z = (ms - m8) / (sd8 * np.sqrt(1 / len(singles) + 1 / c8.shape[1]))
                off_note = (f" Is the offset real or an artifact of running 8 members per batch? {len(singles)} one-member "
                            f"controls average {ms:.2f} W/m² (years 2–10) and one 8-member control {m8:.2f} (its members "
                            f"{c8.mean(0).min():.2f}–{c8.mean(0).max():.2f}): a {ms - m8:.2f} W/m² difference at "
                            f"{z:.1f} standard errors, suggestive of a batch-size effect but not conclusive.")
            parts.append("<h2 id='gfmip'>SST Green's functions (GFMIP protocol)</h2>"
                         f"<p>(Wu et al. 2025; Bloch-Johnson et al. 2024.) The official GFMIP patches from gfmip.org: "
                         f"{gf['n_patches_run']} patches of ±2 K at the centre, cos² to zero at ±10° latitude and ±40° longitude "
                         "(wider spacing toward the poles, alternate rows offset), as monthly anomaly fields, on top of a "
                         "repeating 2001–2010 SST and sea-ice climatology (GFMIP's control uses 1971–2020; our data start in "
                         f"1980). v10 ran a {gf['control_years'] + 1}-year control and 10-year warm and cool runs of every patch "
                         f"(first year dropped as spin-up: {gf['control_years']} and {gf['patch_years']} years). {gf['n_patches']} "
                         f"patches lie over enough ice-free ocean to use; their median ocean-mean ΔSST is {gf['median_mean_dsst_per_K']:.4f} A "
                         f"(the full-ocean tropical patches 0.016 A). Interannual standard deviation of global net TOA radiation "
                         f"{gf['sigma_N']:.2f} W/m² (Wu et al.: ~0.2), giving a noise level of {gf['sigma_avg_W_m2_K']:.1f} W m⁻² K⁻¹ for "
                         "the averaged sensitivity (theirs ~3). This is the properly sized experiment the stability fix made possible.</p>"
                         + img("gfmip_sensitivity.png", "GFMIP sensitivity maps") + img("gfmip_examples.png", "example patch responses")
                         + f"<p><b>Results.</b> {gf['frac_significant_avg']:.0%} of patches have an averaged sensitivity beyond twice the "
                           "noise. The historical check, rebuilding E3SM's 2000–2015 annual net TOA anomalies from E3SM's own SST anomalies "
                           f"with v10's Green's functions, correlates {rc['corr_with_E3SM']:+.2f} with the target, with standard deviation "
                           f"{rc['std_recon']:.2f} against {rc['std_target']:.2f} W/m² (ACE2-EAMv3 in Wu et al.: 0.32 against 0.50). "
                           "<b>One caveat:</b> the warm-only and cool-only maps are anti-correlated "
                           f"({gf['warm_cool_corr']:+.2f}) because every patch run, warm or cool, averages ~0.16 W/m² below the control, "
                           "a common offset that one-sided estimates divide by ±ΔSST; the averaged map (warm minus cool), which Wu et al. "
                           "also prefer, cancels it." + off_note + "</p>"
                         + "<p><b>The E3SM reference</b> for the local response to SST anomalies (regression of monthly anomalies on local "
                           "SST over the warm tropical ocean, mean |slope| per K, E3SM's AMIP run against each emulator's 2000–2009 free run):</p>"
                         + _table(["source", "net TOA (W m⁻² K⁻¹)", "FLUT", "reflected SW", "precipitation (mm/day/K)"], rows_ls)
                         + img("gfmip_reconstruction.png", "historical reconstruction"))
        else:
            parts.append("<h2 id='gfmip'>SST Green's functions (GFMIP protocol): inconclusive at this size</h2>"
                         f"<p>(Wu et al. 2025.) ±2 K SST patches (cos² over 10° × 40°) on a 10° × 40° grid of centres, run for "
                         f"v9-fix against a control with a repeating 2001–2010 SST and sea-ice climatology. Of {gf['n_patches_run']} "
                         f"patches run, {gf['n_patches']} lie over enough ice-free ocean to use. Each patch ran {gf['patch_years']} years "
                         "warm and cool (GFMIP asks for 10), because under a repeating climatology v9-fix departs after 8 years "
                         f"(the control's net TOA radiation jumps from about +1.6 to +4 and +9 W/m² in years 9–10). Interannual "
                         f"standard deviation of global net TOA radiation: {gf['sigma_N']:.2f} W/m², giving a noise level of "
                         f"{gf['sigma_avg_W_m2_K']:.0f} W m⁻² K⁻¹ for the averaged sensitivity (Wu et al. eq. 5; theirs is ~3).</p>"
                         + img("gfmip_sensitivity.png", "GFMIP sensitivity maps") + img("gfmip_examples.png", "example patch responses")
                         + f"<p><b>The experiment is underpowered.</b> Only {gf['frac_significant_avg']:.0%} of patches exceed twice the "
                           f"noise, warm and cool estimates correlate only {gf['warm_cool_corr']:.2f}, and the reconstruction of E3SM's "
                           f"2000–2014 annual net TOA anomalies from E3SM's own SST anomalies fails (correlation {rc['corr_with_E3SM']:+.2f}, "
                           f"standard deviation {rc['std_recon']:.2f} vs {rc['std_target']:.2f} W/m²). The patches do act on the model "
                           "(inside a tropical patch the local net TOA response is ~1.5 W/m² per 2 K, 3–4 times the same-size "
                           "response far away), but weakly. Two reasons to expect a weak signal here that need not reflect the "
                           "emulator's physics: the patches' mean ocean SST change is 0.0034 A, against ~0.008 A in Wu et al., so "
                           "the patch footprint may be half what GFMIP intends; and 5-year runs carry twice the noise of GFMIP's 10.</p>"
                         + "<p><b>The E3SM reference that does exist</b> says the emulators' sensitivity to SST is right where SST "
                           "anomalies are large-scale: the regression of local monthly anomalies on local SST anomalies over the warm "
                           "tropical ocean (mean |slope| per K), E3SM's AMIP run against each emulator's free run over 2000–2009:</p>"
                         + _table(["source", "net TOA (W m⁻² K⁻¹)", "FLUT", "reflected SW", "precipitation (mm/day/K)"], rows_ls)
                         + "<p>A conclusive Green's-function test needs a model that stays stable for 20+ years under a repeating "
                           "climatology (v10 now does), the GFMIP patch shape verified against Bloch-Johnson et al. (2024), and "
                           "10-year patches: ~60 GPU-hours. That rerun with v10 is the next step.</p>" + img("gfmip_reconstruction.png", "historical reconstruction"))
    st = s.get("stability")
    gate = json.loads((SRC / "gate.json").read_text()) if (SRC / "gate.json").exists() else {}
    scr = json.loads((SRC / "mode_screen.json").read_text()) if (SRC / "mode_screen.json").exists() else {}
    if st:
        rep = st.get("repeat", {})
        rows = [[m, str(v["years_run"]), f(v["T_7_first5"], "{:.1f}"), str(v["departs_2K_year"]), f(v["T_7_last"], "{:.1f}")]
                for m, v in rep.items() if not m.startswith("v10")]
        fr = st.get("free16", {})
        rows2 = [[m] + [f"{x:+.1f}" for x in v["T_3_err_by_year"]] for m, v in fr.items()]
        yrs = next(iter(fr.values()))["years"] if fr else []
        scr_lab = {"v9fix-s0": "v9-fix (control)", "scr-ff": "seam filter before the correctors", "scr-jrand": "random patch jitter",
                   "scr-jlon": "longitude-only patch jitter", "scr-sh2": "two 1-2-1 latitude passes on the increment",
                   "scr-sd002": "state dissipation, eps 0.002 (T, U, V, q)", "scr-sd005": "state dissipation, eps 0.005 (T, U, V, q)",
                   "scr-sd02": "<b>state dissipation, eps 0.02 (T, U, V, q): v10</b>", "scr-sdV005": "state dissipation, eps 0.005 (V only)",
                   "scr-sdTUV01": "state dissipation, eps 0.01 (T, U, V)"}
        rows_s = [[scr_lab.get(k, k), f"{v['V_3']['band'][0]:.3g}", f"{v['V_3']['band'][-1]:.3g}", f"{v['V_3']['slope']:+.2f}",
                   f"{v['T3_rmse']:.3f}"] for k, v in scr.items()]
        gl = {"gate-sd02": "v10 (eps 0.02, T, U, V, q)", "gate-sdTUV01": "eps 0.01, T, U, V only",
              "gate-sd02h": "v10 with unaccounted heating 0.9"}
        rows_g = []
        for k, v in gate.items():
            tr, md = v["trend_per_decade"], v["max_dev"]
            base = k.rsplit("-s", 1)[0]
            rows_g.append([f"{gl.get(base, k)}, seed {k.rsplit('-s', 1)[1]}", str(v["years"]),
                           f"{tr['T_0']:+.3f}", f"{tr['T_3']:+.3f}", f"{tr['T_7']:+.3f}", f"{md['T_0']:.2f}", f"{md['T_7']:.2f}",
                           f"{tr['netTOA']:+.3f}", f"{np.mean(v['series']['Fnet_atm']):+.2f}"])
        parts.append("<h2 id='stability'>Long-term stability: v10 holds a steady climate for 50 years</h2>"
                     "<p><b>What went wrong before.</b> Every earlier candidate was realistic for its first decade, then ran away "
                     "into a hot state about 40 K too warm near the surface (v9-fix + top damping produced NaNs in year 30; table "
                     "below). The trigger is not a slow drift in a global quantity but a near-grid-scale, stationary ripple: a "
                     "meridional wave of period 2.8 grid rows (zonal wavenumber 10–30), strongest in V at every level, that grows "
                     "exponentially from the first year (about ×3 per year in power, the same for every seed and for v8 and v9) "
                     "until it is hundreds of times E3SM's power at that scale. Only then do the global means move: reflected "
                     "shortwave falls first (cloud loss in the corrupted columns), the top levels warm, and from year ~12 the "
                     "energy corrector faithfully integrates a persistent 1–2 W/m² imbalance in the predicted fluxes. The seam "
                     "filter acts on each step's increment only, which can slow a growing mode but never stop it (this is why "
                     "the top-level damping delayed the runaway by just 1–2 years). Diagnosis by a read-only review panel "
                     "(Fable 5.2, GPT-6.2, Gemini 4) and verified here.</p>"
                     "<p><b>Why the network amplifies exactly this wave</b> (<code>scripts/ripple_probe.py</code>). Plant a "
                     "wave of meridional period P (zonal wavenumber 20, all levels) in a real 2010 state, step the raw network "
                     "from x ± the wave (noise zero, averaged over the 16 patch offsets, 8 states) and project the next state on "
                     "the wave: the one-step gain. The network damps every unbalanced wave it can see, hard (V keeps 15% of an "
                     "8-row wave and 46% of a 5-row wave after 6 hours), but the damping fades below ~3 rows, where the patch "
                     "embedding's 1-4-6-4-1 blur passes only a few percent of the input, and for V the gain rises just above 1 "
                     "at 2.7–2.8 rows (+0.11% per step at 2.8): the only amplified wavelength, the mode's own. T is damped "
                     "there (−1.6%), consistent with V leading. With the blur switched off (an out-of-distribution diagnostic) "
                     "the V gain at 2.7–2.8 rows is +4–5% per step: the network has a learned positive response at this scale "
                     "(plausibly to the wave's alias, ~9 rows at the 4-row patch sampling) that the blur mostly, but not "
                     "entirely, hides. Per step, +0.11% through a seam filter that passes ~19% of an increment at this scale is "
                     "~2×10⁻⁴, within a factor of two of the observed growth (~4×10⁻⁴ in amplitude). Mean-ablating components "
                     "one at a time locates it: the excess gain comes mostly from the first two MLPs (ablating L0's removes "
                     "0.00089 of the 0.00107, L1's 0.00067), while head L6H1 opposes it (ablating it raises the gain by "
                     "0.00077).</p>"
                     + img("ripple_probe.png", "ripple probe") + "<p></p>"
                     "<p><b>The fix.</b> A weak 8th-order meridional Shapiro dissipation of the <i>state</i> every step, "
                     "x ← x − ε·δ⁸x/256 (response 1 − ε sin⁸(k/2): 1 − 0.42ε at 2.8 rows, 1 − 0.004ε at 6 rows), on every level of "
                     "T, U, V and water, area-weighted global means kept, applied before the correctors so their budgets close on "
                     "the dissipated state (<code>vit_interp.filters.StateDissipation</code>; <code>climate_run.py --filter-first "
                     "--state-diss 0.02</code>). It is the emulator's counterpart of a dynamical core's hyperviscosity and pulls the "
                     "climate toward no target. The network is unchanged.</p>"
                     "<p><b>Screen</b> (8 years, 2000–2007, seed 0): power of the zonal-anomaly V_3 field at meridional periods "
                     "2.6–3.05 rows over 60°S–60°N, relative to E3SM's (<code>scripts/mode_screen.py</code>).</p>"
                     + img("mode_band.png", "mode band growth")
                     + _table(["arm", "year 1 (× E3SM)", "year 8", "growth (log power / yr)", "8-year mean T_3 RMSE (K)"], rows_s)
                     + "<p><b>Gate</b>: 50-year runs repeating 2010's forcing, three seeds (<code>scripts/gate_report.py</code>; "
                       "trends fitted over years 5–50, max |dev| = largest annual-mean departure from the first five years). "
                       "Criterion: no level drifting by more than 0.1 K per decade, no growing band.</p>"
                     + _table(["run", "years", "T_0 trend (K/decade)", "T_3", "T_7", "max |dev| T_0 (K)", "max |dev| T_7",
                               "net TOA trend (W/m²/decade)", "mean F<sub>net</sub> into atmosphere (W/m²)"], rows_g)
                     + "<p>v10 passes in every seed: every level's trend is within ±0.02 K per decade, the ripple band stays at "
                       "~1–2× E3SM for the whole 50 years, and the atmospheric energy budget is steady. Dissipating T, U, V but not "
                       "water (eps 0.01) also removes the runaway but lets the top level cool by ~1.4 K per decade as its water "
                       "dries, so water is dissipated too. With real forcing, v10's 2000–2015 free run keeps its global T_3 error "
                       "within ±0.22 K in every year, including the blind years 2011–2014, where the other candidates end "
                       "15–44 K too warm (table at the end of this section).</p>"
                     + img("stability.png", "stability")
                     + "<p>The earlier candidates under the same repeating forcing (annual T_0 and T_7 from the run logs, which "
                       "print each year's last state; v10's curves are annual means from its 6-hourly global means):</p>"
                     + _table(["model", "years run", "T_7, first 5 years (K)", "year T_7 first departs by > 2 K", "T_7 at the end (K)"], rows)
                     + ("<p>Global T_3 error (K) by year of the 2000–2015 free runs (seed 0):</p>"
                        + _table(["model"] + [str(y) for y in yrs], rows2) if rows2 else ""))
    # multi-decadal runs with real forcing (scripts/multidecade.py)
    mdp = SRC / "multidecade.json"
    if mdp.exists() and st:
        md = json.loads(mdp.read_text())
        rows_m = []
        for c, v in md["vars"].items():
            rows_m.append([v["label"], f"{np.mean(v['bias']):+.3g}", f"{min(v['corr']):.2f}–{max(v['corr']):.2f}",
                           f"{v['trend_e3sm']:+.3f}", f"{min(v['trend_emu']):+.3f} to {max(v['trend_emu']):+.3f}",
                           f"{max(v['max_abs_err']):.3g}"])
        si = max(i for i, x in enumerate(parts) if "<h2 id='stability'" in x)
        y0, y1 = md["years"]
        parts[si] += (f"<h3 id='multidecade'>Multi-decadal runs with real forcing ({y0}–{y1})</h3>"
                      f"<p>Three v10 free runs from January {y0} through 2015 with the true SST, sea ice and solar forcing "
                      f"({md['n_seeds']} seeds; E3SM accumulated alongside; {y1 - y0 + 1} complete years; 1980–2009 are training "
                      "years, 2010 onwards blind). No drift in any seed: near-surface temperature stays within a few tenths of a "
                      "kelvin of E3SM's every year and follows its interannual variability (El Niño years, 1998, 2010). What the "
                      "emulator misses is forcing it is never given: the model top in E3SM warms after the El Chichón (1982) and "
                      "Pinatubo (1991) eruptions and cools steadily under rising CO₂, and its surface cools after Pinatubo; "
                      "stratospheric aerosols and CO₂ are not inputs of this emulator (ACE2 adds CO₂), so v10 reproduces only "
                      "the SST-driven part of the warming trend (about 60% near the surface) and none of the stratospheric signal.</p>"
                      + img("multidecade.png", "multi-decadal runs")
                      + _table(["annual global mean", "bias (mean of seeds)", "correlation with E3SM", "trend per decade, E3SM",
                                "trend per decade, v10", "largest annual error"], rows_m))

    # unaccounted-heating sensitivity (analysis-heat/: WITH_HEATING_ARM=1 climate_analysis.py --out .../analysis-heat)
    hs_p = SRC.parent / "analysis-heat" / "summary.json"
    if hs_p.exists() and st:
        hs = json.loads(hs_p.read_text())
        a0, a1 = "v10 (v9-fix + state dissipation)", "v10, heating 0.9"
        if a0 in hs["models"] and a1 in hs["models"]:
            tmh, en = hs["time_mean_rmse"], hs["energy"]
            rows_h = [[lab] + [f"{tmh[k][m]['rmse']:.3g}" for k in ("T_0", "T_3", "T_7", "U_3", "PS", "FLUT")]
                      + [f"{hs['annual']['T_7'][m]['corr']:.2f}", f"{en[m]['mean_net_flux']:+.2f}"]
                      for lab, m in (("0.6 W/m² (trained, released)", a0), ("0.9 W/m²", a1))]
            rows_h.append(["E3SM"] + ["–"] * 7 + [f"{en['E3SM']['mean_net_flux']:+.2f}"])
            gh = gate.get("gate-sd02h-s0") or {}
            ghs = (f" Its 50-year repeating-2010 run is also stable (worst level drift "
                   f"{max(abs(gh['trend_per_decade'][f'T_{k}']) for k in range(8)):.3f} K/decade)." if gh else "")
            si = max(i for i, x in enumerate(parts) if "<h2 id='stability'" in x)
            parts[si] += ("<h3 id='heating'>The energy corrector's unaccounted heating: 0.6 or 0.9 W/m²?</h3>"
                         "<p>The energy corrector adds a constant unaccounted heating so that the predicted fluxes close E3SM's "
                         "energy budget. Every version was trained with 0.6 W/m², estimated from daily samples of the data, which "
                         "alias the diurnal cycle; sampling every 6-hourly step gives E3SM's actual residual, +0.89 W/m² "
                         "(<code>scripts/budget_residuals.py --stride 1</code>). Running v10 with 0.9 makes its energy budget match "
                         "E3SM's, but the network learned to compensate for the 0.6 it was trained with, so skill moves both ways "
                         "(2000–2009, 3 seeds; time-mean RMSE):" + ghs + " The release keeps the trained value; the proper fix is "
                         "to retrain with 0.9.</p>"
                         + _table(["unaccounted heating", "T_0 (K)", "T_3 (K)", "T_7 (K)", "U_3 (m/s)", "PS (Pa)", "FLUT (W/m²)",
                                   "annual T_7 corr", "net flux into the atmosphere (W/m²)"], rows_h))

    # scorecard
    tm = s["time_mean_rmse"]
    def best(vals, low=True):
        ks = [k for k in vals if vals[k] is not None]
        return min(ks, key=lambda k: vals[k]) if low else max(ks, key=lambda k: vals[k])
    card = []
    for lab, vals, low in (
            ("time-mean RMSE, T_3 (K)", {m: tm["T_3"][m]["rmse"] for m in M}, True),
            ("time-mean RMSE, precipitation (mm/day)", {m: tm["surface_precipitation_rate"][m]["rmse"] * 86400 for m in M}, True),
            ("time-mean RMSE, net TOA radiation (W/m²)", {m: tm["net_TOA_down"][m]["rmse"] for m in M}, True),
            ("zonal-mean T profile, mass-weighted RMSE (K)", s["zonal_T"], True),
            ("ENSO precipitation regression, pattern corr", {m: s["enso"][m]["precip"]["corr"] for m in M}, False),
            ("MJO lag correlation, pattern corr", {m: s["mjo"][m]["pattern_corr"] for m in M}, False),
            ("monthly variability of T_0: |ratio to E3SM − 1| (0 = right)", {m: abs(s["monthly_std_ratio"][m]["T_0"] - 1) for m in M}, True),
            ("annual near-surface T: correlation with E3SM", {m: s["annual"]["T_7"][m]["corr"] for m in M}, False),
            ("tropical cyclone count, |log ratio| to E3SM", {m: abs(__import__('math').log(s["tc"][m]["per_year"] / s["tc"]["E3SM"]["per_year"])) for m in M}, True)):
        b = best(vals, low)
        card.append([lab] + [("<b>" if m == b else "") + f"{vals[m]:.3g}" + ("</b>" if m == b else "") for m in M])
    parts.append("<h2 id='scorecard'>Summary scorecard (2000–2009)</h2>" + _table(["metric"] + M, card)
                 + "<p><b>Summary.</b> v10 is the best or tied on every scorecard metric and is the only candidate that "
                   "is stable: 50 years under repeating forcing with no measurable drift. Removing the grid-scale ripple also "
                   "improves the decade itself, because the ripple was already growing inside it and quietly degrading the "
                   "other candidates: v10's time-mean T_3 error is 0.19 K (v9-fix + top damping 0.24, v8 0.68), its zonal-mean "
                   "temperature profile error 0.11 K, its annual near-surface temperature follows E3SM's with correlation 0.98, "
                   "and its tropical cyclone count matches E3SM's (225 against 226 tracks per year with this tracker). Shared "
                   "limitations remain: about 53–60% of E3SM's small-scale precipitation power (v10 slightly the lowest, the "
                   "dissipation's one visible cost), the rarest tropical extremes slightly weak, and under-dispersed ensembles "
                   "at short leads.</p>")
    # order: overview, the summary scorecard, stability, then the analyses paper by paper
    head, rest = parts[0], parts[1:]
    first = [x for x in rest if "<h2 id='scorecard'" in x] + [x for x in rest if "<h2 id='stability'" in x]
    rest = [x for x in rest if x not in first]
    body = head + "".join(first) + "<div class='part'>The analyses, one by one</div>" + "".join(rest)
    (OUT / "evaluation.html").write_text(_page("Evaluation against E3SM", body, here="evaluation.html"))
    print("wrote", OUT / "evaluation.html")


if __name__ == "__main__":
    main()
