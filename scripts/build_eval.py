"""The evaluation page (evaluation.html): the leading candidates against E3SM with the analyses of the ACE
papers (Duncan et al. 2024; Wu et al. 2025, 2026; Clark et al. 2025; McGibbon et al. 2026). Reads the outputs of
scripts/climate_analysis.py.

    python scripts/build_eval.py
"""

from __future__ import annotations

import json
import shutil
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
<p class="lede">The analyses of the Ai2 Climate Emulator papers, applied to v8, v9-fix and v9-fix with the top-level small-scale
damping. Free runs cover {s['period']}, the decade in which every candidate holds a realistic climate (see <a href='#stability'>stability</a>; the blind years 2011–2015 are used for forecasts),
{', '.join(f'{m}: {n} noise seeds' for m, n in s['seeds'].items())}, all with true forcings, prescribed ocean temperature,
the correctors, patch jitter and the seam filter. E3SM and every model are processed by the same code
(<code>scripts/climate_run.py</code>, <code>scripts/climate_analysis.py</code>). Sources: Duncan et al. (2024, ACE on E3SMv2,
precipitation), Wu et al. (2025, ACE2 SST Green's functions for E3SMv3; 2026, the stochastic coupled E3SMv3 emulator),
Clark et al. (2025, ACE2-SOM), McGibbon et al. (2026, ACE2.5-ERA5). Where a paper's analysis needs something this AMIP
setup does not have (a slab or dynamic ocean, CO₂ forcing), the closest equivalent is used and said so.</p>
<nav class="muted"><a href="#mean">Time-mean climate</a><a href="#precip">Precipitation</a><a href="#evolution">Climate evolution</a>
<a href="#variability">Variability</a><a href="#tc">Tropical cyclones</a><a href="#weather">Weather</a><a href="#gfmip">SST Green's functions</a>
<a href="#stability">Stability</a><a href="#scorecard">Scorecard</a></nav>"""]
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
                     "and the rank of E3SM in the ensemble pooled over grid points, starts and leads 1–10 days.</p>"
                     + img("weather.png", "weather skill and calibration")
                     + _table(["model", "variable", "RMSE day 5", "CRPS day 5", "spread/skill day 1", "spread/skill day 5"], rows))
    gf = s.get("gfmip")
    ls = s.get("local_sst_sensitivity", {})
    if gf:
        rc = gf["reconstruction"]
        rows_ls = [[k, f(v["net_TOA_down_abs"]), f(v["FLUT_abs"], "{:.1f}"), f(v["top_of_atmos_upward_shortwave_flux_abs"], "{:.1f}"),
                    f(v["surface_precipitation_rate_abs"])] for k, v in ls.items()]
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
                       "climatology (a v10 goal), the GFMIP patch shape verified against Bloch-Johnson et al. (2024), and "
                       "10-year patches: ~60 GPU-hours.</p>" + img("gfmip_reconstruction.png", "historical reconstruction"))
    st = s.get("stability")
    if st:
        rep = st.get("repeat", {})
        rows = [[m, str(v["years_run"]), f(v["T_7_first5"], "{:.1f}"), str(v["departs_2K_year"]), f(v["T_7_last"], "{:.1f}")] for m, v in rep.items()]
        fr = st.get("free16", {})
        rows2 = [[m] + [f"{x:+.1f}" for x in v["T_3_err_by_year"]] for m, v in fr.items()]
        yrs = next(iter(fr.values()))["years"] if fr else []
        parts.append("<h2 id='stability'>Long-term stability: none of the candidates holds past 10–13 years</h2>"
                     "<p>(McGibbon et al. Fig. 11.) Runs repeating 2010's forcing (stopped once the outcome was clear; annual "
                     "means from the run logs), and the 2000–2015 free runs year by year. Every candidate is realistic for "
                     "its first decade, then runs away into a hot state, about 40 K too warm near the surface, where it stays "
                     "for decades (v9-fix + top damping produced NaNs in year 30). The improvements of v9 and of the damping "
                     "delay the departure by two to three years; they do not remove it. Under a repeating climatological SST "
                     "(the GFMIP control below) v9-fix departs after 8 years. This is the main open problem for v10.</p>"
                     + img("stability.png", "stability")
                     + _table(["model", "years run", "T_7, first 5 years (K)", "year T_7 first departs by > 2 K", "T_7 at the end (K)"], rows)
                     + ("<p>Global T_3 error (K) by year of the 2000–2015 free runs (seed 0):</p>"
                        + _table(["model"] + [str(y) for y in yrs], rows2) if rows2 else ""))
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
            ("monthly variability ratio, T_0 (1 = right)", {m: abs(s["monthly_std_ratio"][m]["T_0"] - 1) for m in M}, True),
            ("annual near-surface T: correlation with E3SM", {m: s["annual"]["T_7"][m]["corr"] for m in M}, False),
            ("tropical cyclone count, |log ratio| to E3SM", {m: abs(__import__('math').log(s["tc"][m]["per_year"] / s["tc"]["E3SM"]["per_year"])) for m in M}, True)):
        b = best(vals, low)
        card.append([lab] + [("<b>" if m == b else "") + f"{vals[m]:.3g}" + ("</b>" if m == b else "") for m in M])
    parts.append("<h2 id='scorecard'>Scorecard (2000–2009)</h2>" + _table(["metric"] + M, card)
                 + "<p><b>Summary.</b> Within the decade where all candidates are realistic, v9-fix with the top-level "
                   "small-scale damping is the best or tied on almost every analysis: its time means sit closest to the "
                   "internal-variability noise floor, its stratosphere and monthly variability are closest to E3SM's, its "
                   "ENSO and MJO responses match best, and its cyclone count is the least inflated. All three reproduce "
                   "E3SM's daily precipitation distribution to about 100 mm/day and its tropical waves, but keep only 55–60% "
                   "of E3SM's small-scale precipitation power, miss the rarest tropical extremes, and have under-dispersed "
                   "ensembles at short leads (spread/skill 0.7 at day 1, 0.95 at day 10). None is stable beyond 10–13 years.</p>")
    body = "".join(parts)
    (OUT / "evaluation.html").write_text(_page("Evaluation against E3SM", body, up="index.html"))
    print("wrote", OUT / "evaluation.html")


if __name__ == "__main__":
    main()
