"""Figures and tables for the paper-style evaluation (Duncan et al. 2024; Wu et al. 2025, 2026; Clark et al. 2025;
McGibbon et al. 2026) of the leading emulator candidates against E3SM, from scripts/climate_run.py outputs
(E3SM and every model processed by the same code), scripts/forecast_calib.py and scripts/gfmip.py.

    python scripts/climate_analysis.py --out DIR
"""

from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp")
CLIM = ROOT / "climate"
MODELS = {"v8": "v8", "v9-fix": "v9fix", "v9-fix + top damping": "v9fixdamp", "v10 (v9-fix + state dissipation)": "v9fixsd"}
if os.environ.get("WITH_HEATING_ARM"):  # the unaccounted-heating sensitivity test (analysis-heat/)
    MODELS["v10, heating 0.9"] = "v9fixsdh"
COL = {"E3SM": "#111111", "v8": "#2a78d6", "v9-fix": "#eb6834", "v9-fix + top damping": "#1baf7a",
       "v10 (v9-fix + state dissipation)": "#8e44ad", "v10, heating 0.9": "#c0392b"}
GATE = "gate-sd02"  # 50-year repeating-2010 runs of v10 (climate_run.py --repeat 2010 --n-years 50 --state-diss 0.02)
INK2, SURF = "#52514e", "#fcfcfb"
LV = 2.501e6
G = 9.80665
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def load(tag):
    p = CLIM / tag / "emu.npz"
    return np.load(p) if p.exists() else None


def area_w(lat):
    w = np.cos(np.deg2rad(lat))
    return w / w.sum()


def gmean(x, lat):
    return (x.mean(-1) * area_w(lat)).sum(-1)


def rmse(a, b, lat):
    return float(np.sqrt(gmean((a - b) ** 2, lat)))


def coarse4(x):
    H, W = x.shape[-2:]
    return x.reshape(*x.shape[:-2], H // 4, 4, W // 4, 4).mean((-3, -1))


def _detrend(x):
    """Remove a least-squares linear trend along axis 0."""
    t = np.arange(len(x), dtype=np.float64)
    t = t - t.mean()
    b = np.tensordot(t, x, axes=(0, 0)) / (t @ t)
    return x - t[:, None, None] * b[None]


def years_slice(z, y0, y1):
    yrs = list(z["years"])
    i0, i1 = yrs.index(y0), yrs.index(y1) + 1
    return slice(12 * i0, 12 * i1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--period", default="2000-2009")
    p.add_argument("--prefix", default="dec-", help="climate_run tag prefix of the runs to evaluate")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y0, y1 = (int(x) for x in a.period.split("-"))
    e3 = np.load(CLIM / f"{a.prefix}v9fix-s0" / "e3sm.npz")
    lat, lon = e3["lat"], e3["lon"]
    names = list(e3["names"])
    sl = years_slice(e3, y0, y1)
    ref_m = e3["monthly"][sl].astype(np.float32)
    ref_mean = ref_m.mean(0)
    runs = {m: [z for s in range(3) if (z := load(f"{a.prefix}{t}-s{s}")) is not None] for m, t in MODELS.items()}
    runs = {m: v for m, v in runs.items() if v}
    means = {m: [z["monthly"][sl].astype(np.float32).mean(0) for z in v] for m, v in runs.items()}
    summ: dict = {"period": a.period, "models": list(runs), "seeds": {m: len(v) for m, v in runs.items()}}

    # 1. time-mean bias maps (McGibbon Fig 1; Wu 2026 Fig 2)
    show = [("T_7", "K", 3), ("surface_precipitation_rate", "mm/day", 3), ("U_7", "m/s", 3), ("net_TOA_down", "W/m2", 20)]
    fig, axs = plt.subplots(1 + len(runs), len(show), figsize=(4.2 * len(show), 2.4 * (1 + len(runs))))
    for j, (v, unit, vmax) in enumerate(show):
        i = names.index(v)
        sc = 86400.0 if v == "surface_precipitation_rate" else 1.0
        ax = axs[0, j]
        im = ax.pcolormesh(lon, lat, ref_mean[i] * sc, shading="auto", cmap="viridis")
        ax.set_title(f"E3SM {v} ({unit})", fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
        for r, m in enumerate(runs):
            b = (means[m][0][i] - ref_mean[i]) * sc
            ax = axs[r + 1, j]
            im = ax.pcolormesh(lon, lat, b, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(f"{m} bias, RMSE {rmse(means[m][0][i] * sc, ref_mean[i] * sc, lat):.2f}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out / "bias_maps.png"); plt.close(fig)

    # 2. RMSE of time means, all variables, 1 deg and 4 deg, vs seed-to-seed noise floor (Clark Fig 2; McGibbon Fig 2)
    tab = {}
    for i, v in enumerate(names):
        row = {}
        for m in runs:
            r1 = [rmse(mm[i], ref_mean[i], lat) for mm in means[m]]
            r4 = [rmse(coarse4(mm[i]), coarse4(ref_mean[i]), lat.reshape(-1, 4).mean(1)) for mm in means[m]]
            row[m] = {"rmse": float(np.mean(r1)), "rmse_sd": float(np.std(r1)), "rmse4": float(np.mean(r4)),
                      "bias": float(np.mean([gmean(mm[i] - ref_mean[i], lat) for mm in means[m]]))}
            if len(means[m]) >= 2:
                pairs = [(x, y) for k, x in enumerate(means[m]) for y in means[m][k + 1:]]
                row[m]["noise_floor"] = float(np.mean([rmse(x[i], y[i], lat) for x, y in pairs]))
        tab[v] = row
    summ["time_mean_rmse"] = tab
    key = ["PS", "TS", "T_0", "T_1", "T_3", "T_5", "T_7", "U_0", "U_3", "U_7", "V_3", "specific_total_water_7",
           "specific_total_water_3", "surface_precipitation_rate", "FLUT", "top_of_atmos_upward_shortwave_flux",
           "LHFLX", "net_TOA_down"]
    key = [k for k in key if k in names]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    x = np.arange(len(key)); wdt = 0.8 / max(len(runs), 1)
    for r, m in enumerate(runs):
        sc_ = [tab[k][m]["rmse"] / max(tab[k][m].get("noise_floor", np.nan), 1e-12) for k in key]
        ax.bar(x + r * wdt, sc_, wdt, color=COL[m], label=m)
    ax.axhline(1, color="#888", lw=0.8)
    ax.set_xticks(x + 0.4 - wdt / 2); ax.set_xticklabels(key, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("RMSE of time mean ÷ noise floor"); ax.set_yscale("log"); ax.legend(frameon=False)
    ax.set_title(f"time-mean RMSE against E3SM ({a.period}), relative to the seed-to-seed noise floor", fontsize=10)
    fig.savefig(out / "rmse_noise.png"); plt.close(fig)

    # 3. Taylor diagram per level (Wu 2026 Fig 3)
    fig = plt.figure(figsize=(6.2, 5.2)); ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0); ax.set_thetamax(90)
    groups = {"T": "#d62728", "U": "#1f77b4", "V": "#2ca02c", "specific_total_water": "#9467bd"}
    taylor = {}
    m0 = "v9-fix" if "v9-fix" in runs else list(runs)[0]
    for gname, c in groups.items():
        for k in range(8):
            v = f"{gname}_{k}"
            i = names.index(v)
            w = area_w(lat)[:, None] * np.ones((1, 360)) / 360
            a_, b_ = means[m0][0][i], ref_mean[i]
            am, bm = (a_ * w).sum(), (b_ * w).sum()
            sa, sb = np.sqrt(((a_ - am) ** 2 * w).sum()), np.sqrt(((b_ - bm) ** 2 * w).sum())
            r_ = ((a_ - am) * (b_ - bm) * w).sum() / (sa * sb)
            taylor[v] = {"corr": float(r_), "std_ratio": float(sa / sb)}
            ax.plot(np.arccos(np.clip(r_, -1, 1)), sa / sb, "o", color=c, alpha=0.35 + 0.08 * k, ms=5)
    for gname, c in groups.items():
        ax.plot([], [], "o", color=c, label=gname.replace("specific_total_water", "total water"))
    ax.set_rlim(0.8, 1.2); ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_title(f"Taylor diagram of time means, {m0} vs E3SM\n(darker = lower level; angle = arccos(corr))", fontsize=9.5)
    fig.savefig(out / "taylor.png"); plt.close(fig)
    summ["taylor"] = {"model": m0, **taylor}

    # 4. zonal-mean temperature profile bias (Clark Fig 4)
    ak_bk = json.loads((ROOT / "data-v2" / "meta.json").read_text())
    pi = np.array(ak_bk["ak"]) + np.array(ak_bk["bk"]) * 1.0e5
    dp = np.diff(pi)
    fig, axs = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 3.2), squeeze=False)
    summ["zonal_T"] = {}
    for r, m in enumerate(runs):
        zt = np.array([means[m][0][names.index(f"T_{k}")].mean(-1) - ref_mean[names.index(f"T_{k}")].mean(-1) for k in range(8)])
        wm = dp[:, None] * np.cos(np.deg2rad(lat))[None, :]
        summ["zonal_T"][m] = float(np.sqrt((zt ** 2 * wm).sum() / wm.sum()))
        ax = axs[0, r]
        im = ax.pcolormesh(lat, np.arange(8), zt, cmap="RdBu_r", vmin=-2, vmax=2, shading="auto")
        ax.invert_yaxis(); ax.set_ylabel("level (0 = top)"); ax.set_xlabel("latitude")
        ax.set_title(f"{m}: zonal-mean T bias (K), mass-weighted RMSE {summ['zonal_T'][m]:.2f}", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(out / "zonal_T.png"); plt.close(fig)

    # 5. daily precipitation PDFs and percentiles (Wu 2026 Fig 4; Clark Fig 6; McGibbon Fig 3a; Duncan)
    edges = e3["hist_edges"]
    mids = np.sqrt(np.maximum(edges[1:], 1e-4) * np.maximum(edges[:-1], 1e-4))
    def pct(h, q):
        c = np.cumsum(h) / h.sum()
        return float(edges[1:][np.searchsorted(c, q)])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    summ["precip_percentiles"] = {}
    for ax, reg in zip(axs, ("global", "tropical_ocean", "conus")):
        h0 = e3[f"hist_{reg}"]
        summ["precip_percentiles"].setdefault(reg, {})["E3SM"] = {q: pct(h0, q) for q in (0.99, 0.999, 0.9999)}
        ax.plot(mids, h0 / h0.sum() / np.diff(edges), color=COL["E3SM"], lw=1.8, label="E3SM")
        for m in runs:
            h = sum(z[f"hist_{reg}"] for z in runs[m])
            ax.plot(mids, h / h.sum() / np.diff(edges), color=COL[m], lw=1.3, label=m)
            summ["precip_percentiles"][reg][m] = {q: pct(h, q) for q in (0.99, 0.999, 0.9999)}
        for q, ls in ((0.99, ":"), (0.9999, "--")):
            ax.axvline(pct(h0, q), color="#888", ls=ls, lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 600); ax.set_ylim(1e-9, 1)
        ax.set_xlabel("daily precipitation (mm/day)"); ax.set_title(reg.replace("_", " "), fontsize=10)
    axs[0].set_ylabel("probability density"); axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "precip_pdf.png"); plt.close(fig)

    # 6. precipitation spherical power spectrum (McGibbon Fig 3b)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    s0 = e3["spectrum"]
    axs[0].loglog(np.arange(1, len(s0)), s0[1:], color=COL["E3SM"], lw=1.8, label="E3SM")
    summ["precip_spectrum_ratio_l100"] = {}
    for m in runs:
        s = np.mean([z["spectrum"] for z in runs[m]], 0)
        axs[0].loglog(np.arange(1, len(s)), s[1:], color=COL[m], lw=1.2, label=m)
        axs[1].semilogx(np.arange(1, len(s)), s[1:] / s0[1:], color=COL[m], lw=1.2)
        summ["precip_spectrum_ratio_l100"][m] = float(s[100:].sum() / s0[100:].sum())
    axs[1].axhline(1, color="#888", lw=0.8); axs[1].set_ylim(0, 2)
    axs[0].set_title("spherical power spectrum, daily precipitation"); axs[1].set_title("ratio to E3SM")
    for ax in axs:
        ax.set_xlabel("total wavenumber")
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "precip_spectrum.png"); plt.close(fig)

    # 7. Hovmoller of daily 10S-10N precipitation, 2012 (McGibbon Fig 4)
    yrs = list(e3["years"]); hyear = 2012 if 2012 in yrs else 2008; iy = yrs.index(hyear)
    fig, axs = plt.subplots(1, 1 + len(runs), figsize=(3.3 * (1 + len(runs)), 5), sharey=True)
    for ax, (lab, z) in zip(axs, [("E3SM", e3)] + [(m, runs[m][0]) for m in runs]):
        hv = z["daily_eq_precip"][365 * iy: 365 * (iy + 1)]
        ax.pcolormesh(lon, np.arange(len(hv)), hv, cmap="Blues", vmin=0, vmax=25, shading="auto")
        ax.set_title(lab, fontsize=10); ax.set_xlabel("longitude")
    axs[0].set_ylabel(f"day of {hyear}"); axs[0].invert_yaxis()
    fig.savefig(out / "hovmoller.png"); plt.close(fig)

    # 8. annual global means: near-surface and stratospheric T, total water path, strat water; CRPS & rank
    gnames = list(e3["gm_names"])
    def annual(z, v):
        g = z["gm"][:, gnames.index(v)]
        g = np.concatenate([g[:1], g])  # the run's first 6-h sample is the initial state
        n = len(g) // 1460
        return np.array([g[k * 1460:(k + 1) * 1460].mean() for k in range(n)])
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    summ["annual"] = {}
    for ax, v, lab in zip(axs, ("T_7", "T_0", "specific_total_water_7", "specific_total_water_0"),
                          ("near-surface T (K)", "stratospheric T_0 (K)", "lowest-level water", "stratospheric water")):
        ref = annual(e3, v)
        yy = np.array(e3["years"])[:len(ref)]
        ax.plot(yy, ref, color=COL["E3SM"], lw=2, label="E3SM")
        summ["annual"][v] = {}
        for m in runs:
            ens = np.array([annual(z, v)[:len(ref)] for z in runs[m]])
            for e in ens:
                ax.plot(yy, e, color=COL[m], lw=0.9, alpha=0.8)
            M = len(ens)
            if M >= 2:
                t1 = np.abs(ens - ref).mean(0)
                t2 = np.abs(ens[:, None] - ens[None]).sum((0, 1)) / (2 * M * (M - 1))
                crps = float((t1 - t2).mean())
            else:
                crps = float(np.abs(ens - ref).mean())
            rank = (ens < ref).sum(0)
            summ["annual"][v][m] = {"crps": crps, "bias": float((ens.mean(0) - ref).mean()),
                                    "corr": float(np.corrcoef(ens.mean(0), ref)[0, 1]),
                                    "rank_hist": np.bincount(rank, minlength=M + 1).tolist()}
        ax.set_title(lab, fontsize=9.5)
    fig.savefig(out / "annual_series.png"); plt.close(fig)

    # 9. ENSO: regression of monthly precipitation and U_7 on Nino-3.4 (McGibbon Fig 8/9; Wu 2026 Fig 5c)
    its, ipr, iu7 = names.index("TS"), names.index("surface_precipitation_rate"), names.index("U_7")
    box = ((np.abs(lat) <= 5)[:, None] & ((lon >= 190) & (lon <= 240))[None, :])
    def enso_reg(mon):
        ts = mon[:, its]
        nino = (ts[:, box]).mean(-1)
        clim_ = np.array([nino[k::12].mean() for k in range(12)])
        idx = nino - np.tile(clim_, len(nino) // 12)
        idx = idx - np.polyval(np.polyfit(np.arange(len(idx)), idx, 1), np.arange(len(idx)))
        idx = idx / idx.std()
        outr = {}
        for v, i in (("precip", ipr), ("U_7", iu7)):
            f = mon[:, i].astype(np.float64)
            fc = np.array([f[k::12].mean(0) for k in range(12)])
            an = _detrend(f - np.tile(fc, (len(f) // 12, 1, 1)))
            outr[v] = np.tensordot(idx, an, axes=(0, 0)) / len(idx) * (86400 if v == "precip" else 1)
        return outr
    rE = enso_reg(ref_m)
    fig, axs = plt.subplots(2, 1 + len(runs), figsize=(3.8 * (1 + len(runs)), 4.6))
    summ["enso"] = {}
    for c_, (lab, rr) in enumerate([("E3SM", rE)] + [(m, enso_reg(runs[m][0]["monthly"][sl].astype(np.float32))) for m in runs]):
        for rrow, (v, vm) in enumerate((("precip", 3), ("U_7", 2))):
            ax = axs[rrow, c_]
            ax.pcolormesh(lon, lat, rr[v], cmap="BrBG" if v == "precip" else "RdBu_r", vmin=-vm, vmax=vm, shading="auto")
            t = lab if lab == "E3SM" else f"{lab}, pattern RMSE {rmse(rr[v], rE[v], lat):.2f}"
            ax.set_title(f"{v}: {t}", fontsize=8.5); ax.set_xticks([]); ax.set_yticks([])
            if lab != "E3SM":
                summ["enso"].setdefault(lab, {})[v] = {"rmse": rmse(rr[v], rE[v], lat),
                                                        "corr": float(np.corrcoef(rr[v].ravel(), rE[v].ravel())[0, 1])}
    fig.savefig(out / "enso.png"); plt.close(fig)

    # 10. MJO: lag correlation of 20-100-day filtered 10S-10N precipitation with its 80-100E mean (McGibbon Fig 20)
    def mjo(z):
        P = z["daily_eq_precip"].astype(np.float64)
        Fq = np.fft.rfftfreq(len(P), d=1.0)
        X = np.fft.rfft(P - P.mean(0), axis=0)
        X[(Fq < 1 / 100) | (Fq > 1 / 20)] = 0
        Pf = np.fft.irfft(X, n=len(P), axis=0)
        ref_i = Pf[:, (lon >= 80) & (lon <= 100)].mean(1)
        lags = np.arange(-20, 21)
        Cm = np.array([[np.corrcoef(np.roll(ref_i, L)[30:-30], Pf[30:-30, j])[0, 1] for j in range(len(lon))] for L in lags])
        return lags, Cm
    fig, axs = plt.subplots(1, 1 + len(runs), figsize=(3.3 * (1 + len(runs)), 3.8), sharey=True)
    summ["mjo"] = {}
    lagsE, CE = mjo(e3)
    for ax, (lab, z) in zip(axs, [("E3SM", e3)] + [(m, runs[m][0]) for m in runs]):
        lags, Cm = (lagsE, CE) if lab == "E3SM" else mjo(z)
        ax.contourf(lon, lags, Cm, levels=np.linspace(-0.6, 0.6, 13), cmap="RdBu_r", extend="both")
        ax.set_title(lab, fontsize=10); ax.set_xlabel("longitude")
        if lab != "E3SM":
            summ["mjo"][lab] = {"pattern_corr": float(np.corrcoef(Cm.ravel(), CE.ravel())[0, 1])}
        # eastward speed: longitude of the lag-correlation maximum vs lag, 60-180E
        sel = (lon >= 60) & (lon <= 180)
        pk = [lon[sel][np.argmax(Cm[i, sel])] for i in range(20, 31)]
        sp = np.polyfit(np.arange(0, 11), pk, 1)[0] * 111e3 / 86400
        summ["mjo"].setdefault(lab, {})["speed_m_s"] = float(sp)
    axs[0].set_ylabel("lag (days)")
    fig.savefig(out / "mjo.png"); plt.close(fig)

    # 11. polar vortex: zonal-mean U_0 at 60N/60S, day-of-year mean (McGibbon Fig 21)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    summ["vortex"] = {}
    for j, hemi in enumerate(("60N", "60S")):
        for lab, zs in [("E3SM", [e3])] + [(m, runs[m]) for m in runs]:
            series = np.concatenate([z["vortex"][:, j] for z in zs])
            n = (len(zs[0]["vortex"]) // 1460) * 1460
            cyc = np.mean([z["vortex"][:n, j].reshape(-1, 1460).mean(0) for z in zs], 0)
            cyc = np.convolve(np.concatenate([cyc[-30:], cyc, cyc[:30]]), np.ones(60) / 60, "same")[30:-30]
            axs[j].plot(np.arange(1460) / 4, cyc, color=COL[lab], lw=1.6 if lab == "E3SM" else 1.2, label=lab)
            summ["vortex"].setdefault(lab, {})[hemi] = {"mean": float(series.mean()), "max_cycle": float(cyc.max()),
                                                        "min_cycle": float(cyc.min())}
        axs[j].set_title(f"zonal-mean U at the top level, {hemi} (m/s)"); axs[j].set_xlabel("day of year")
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "vortex.png"); plt.close(fig)

    # 12. tropical cyclones: stitch candidates (ocean, wind >= 10 m/s for >= 8 steps, duration >= 54 h)
    dmeta = json.loads((ROOT / "data-v2" / "meta.json").read_text())
    ocn = np.load(ROOT / "data-v2" / "2010.npy", mmap_mode="r")[0, dmeta["names"].index("OCNFRAC")] > 0.5
    def tracks(z):
        c = z["tc"]
        if len(c) == 0:
            return []
        ii = np.clip(np.searchsorted(lat, c[:, 1]), 0, len(lat) - 1) if lat[0] < lat[-1] else np.abs(lat[None, :] - c[:, 1:2]).argmin(1)
        jj = np.abs(lon[None, :] - c[:, 2:3]).argmin(1)
        c = c[ocn[ii, jj]]
        steps = np.unique(c[:, 0].astype(int))
        by = {s: c[c[:, 0] == s] for s in steps}
        active, done = [], []
        for s in steps:
            pts = by[s]
            used = np.zeros(len(pts), bool)
            nxt = []
            for tr in active:
                last = tr[-1]
                if s - last[0] > 4:
                    done.append(tr); continue
                d = np.hypot(pts[:, 1] - last[1], ((pts[:, 2] - last[2] + 180) % 360 - 180) * np.cos(np.deg2rad(last[1])))
                d[used] = 1e9
                k = int(np.argmin(d)) if len(d) else -1
                if k >= 0 and d[k] <= 8:
                    used[k] = True; tr.append(pts[k]); nxt.append(tr)
                else:
                    done.append(tr)
            for k in np.nonzero(~used)[0]:
                nxt.append([pts[k]])
            active = nxt
        done += active
        good = []
        for tr in done:
            tr = np.array(tr)
            if len(tr) < 10 or (tr[-1, 0] - tr[0, 0]) < 9 or abs(tr[0, 1]) > 40:
                continue
            if (tr[:, 4] >= 10).sum() < 8:
                continue
            good.append(tr)
        return good
    tE = tracks(e3)
    nyears = len(e3["years"])
    summ["tc"] = {"E3SM": {"per_year": len(tE) / nyears, "min_ps_median": float(np.median([t[:, 3].min() for t in tE])) if tE else None,
                           "max_wind_median": float(np.median([t[:, 4].max() for t in tE])) if tE else None}}
    fig, axs = plt.subplots(1, 1 + len(runs), figsize=(4.6 * (1 + len(runs)), 2.6))
    for ax, (lab, z) in zip(axs, [("E3SM", e3)] + [(m, runs[m][0]) for m in runs]):
        tt = tE if lab == "E3SM" else tracks(z)
        if lab != "E3SM":
            summ["tc"][lab] = {"per_year": len(tt) / nyears, "min_ps_median": float(np.median([t[:, 3].min() for t in tt])) if tt else None,
                               "max_wind_median": float(np.median([t[:, 4].max() for t in tt])) if tt else None}
        for t in tt:
            lo_ = np.unwrap(np.deg2rad(t[:, 2])); ax.plot(np.rad2deg(lo_) % 360, t[:, 1], lw=0.5, color=COL[lab], alpha=0.6)
        ax.set_xlim(0, 360); ax.set_ylim(-50, 50); ax.set_title(f"{lab}: {len(tt) / nyears:.0f} tracks/yr", fontsize=10)
    fig.savefig(out / "tc_tracks.png"); plt.close(fig)

    # 13. energy and moisture budgets (Clark Fig 9; Duncan)
    summ["energy"] = {}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for lab, z in [("E3SM", e3)] + [(m, runs[m][0]) for m in runs]:
        en = z["energy"]
        dEdt = np.diff(en[:, 0]) / 21600.0
        fnet = 0.5 * (en[1:, 1] + en[:-1, 1])
        summ["energy"][lab] = {"mean_dEdt": float(dEdt.mean()), "mean_net_flux": float(fnet.mean()),
                               "residual_mean": float((dEdt - fnet).mean()), "residual_rms": float(np.sqrt(((dEdt - fnet) ** 2).mean())),
                               "toa_net_mean": float(en[:, 2].mean())}
        ax.plot(np.arange(240) / 4, (dEdt - fnet)[:240], color=COL[lab], lw=1, label=lab)
    ax.set_title("energy budget residual: d(total energy)/dt − net flux into atmosphere (W/m², first 60 days)", fontsize=9.5)
    ax.set_xlabel("days"); ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "energy.png"); plt.close(fig)
    ilh, iadv = names.index("LHFLX"), names.index("tendency_of_total_water_path_due_to_advection")
    summ["moisture"] = {}
    for lab, mean in [("E3SM", ref_mean)] + [(m, means[m][0]) for m in runs]:
        P, E = mean[ipr], mean[ilh] / LV
        summ["moisture"][lab] = {"P_mm_day": float(gmean(P, lat) * 86400), "E_mm_day": float(gmean(E, lat) * 86400),
                                 "P_minus_E_map_rmse_vs_E3SM": rmse((P - E) * 86400, (ref_mean[ipr] - ref_mean[ilh] / LV) * 86400, lat),
                                 "advection_gm": float(gmean(mean[iadv], lat) * 86400)}

    # 14. monthly variability (Wu 2026): std of deseasonalized monthly anomalies, ratio to E3SM
    def mstd(mon, i):
        f = mon[:, i].astype(np.float64)
        fc = np.array([f[k::12].mean(0) for k in range(12)])
        return _detrend(f - np.tile(fc, (len(f) // 12, 1, 1))).std(0)
    summ["monthly_std_ratio"] = {}
    for v in ("surface_precipitation_rate", "T_7", "U_3", "PS", "T_0"):
        i = names.index(v)
        sE = mstd(ref_m, i)
        for m in runs:
            sM = mstd(runs[m][0]["monthly"][sl].astype(np.float32), i)
            summ["monthly_std_ratio"].setdefault(m, {})[v] = float(gmean(sM, lat) / gmean(sE, lat))

    # 15. weather skill and calibration (McGibbon Fig 13/14)
    fc = {m: json.loads((CLIM / f"forecast-{t}.json").read_text()) for m, t in MODELS.items() if (CLIM / f"forecast-{t}.json").exists()}
    if fc:
        f0 = next(iter(fc.values()))
        vs = f0["vars"]
        fig, axs = plt.subplots(3, 4, figsize=(14, 8))
        for j, v in enumerate(["PS", "T_7", "U_3", "surface_precipitation_rate"]):
            i = vs.index(v)
            for m, d in fc.items():
                L = np.arange(1, len(d["rmse_ens_mean"][i]) + 1)
                axs[0, j].plot(L, d["rmse_ens_mean"][i], color=COL[m], label=f"{m} ens. mean")
                axs[0, j].plot(L, d["rmse_member"][i], color=COL[m], ls="--", lw=0.9)
                axs[1, j].plot(L, d["spread_skill"][i], color=COL[m])
                k_ = list(fc).index(m)
                axs[2, j].bar(np.arange(len(d["rank_hist"][i])) + 0.8 * k_ / len(fc), d["rank_hist"][i], 0.8 / len(fc), color=COL[m])
            axs[0, j].set_title(f"{v}: RMSE (dashed: one member)", fontsize=9); axs[1, j].set_title("spread / skill", fontsize=9)
            axs[1, j].axhline(1, color="#888", lw=0.8); axs[2, j].set_title("rank of E3SM in the ensemble", fontsize=9)
            axs[2, j].axhline(1 / (len(d["rank_hist"][i])), color="#888", lw=0.8)
        axs[0, 0].legend(frameon=False, fontsize=7.5)
        fig.savefig(out / "weather.png"); plt.close(fig)
        summ["weather"] = {m: {v: {"rmse_d5": d["rmse_ens_mean"][d["vars"].index(v)][4], "crps_d5": d["crps"][d["vars"].index(v)][4],
                                   "spread_skill_d1": d["spread_skill"][d["vars"].index(v)][0],
                                   "spread_skill_d5": d["spread_skill"][d["vars"].index(v)][4]} for v in d["vars"]} for m, d in fc.items()}

    # 16. long-term stability (McGibbon Fig 11): 100-year runs repeating 2010 (annual means from their logs), and
    # the year-by-year global-mean error of the 16-year (2000-2015) free runs
    import re
    logs = {}
    for f in sorted(CLIM.glob("repeat-log-*.txt")):
        txt = f.read_text()
        tag = re.search(r"TAG=([a-z0-9-]+)", txt)
        m_ = re.findall(r"year (\d+)/100 \(2010\) done.*T_0 ([\d.]+) T_7 ([\d.]+)", txt)
        if not m_:
            continue
        lab = {"65799": "v9-fix", "65802": "v9-fix + top damping", "65803": "v8"}.get(f.stem.split("-")[-1], f.stem)
        logs[lab] = np.array([[int(y), float(t0), float(t7)] for y, t0, t7 in m_])
    gate_lab = "v10 (v9-fix + state dissipation)"
    for s_ in range(3):  # the 50-year gate runs, annual global means from their 6-hourly series
        gf = CLIM / f"{GATE}-s{s_}" / "emu.npz"
        if gf.exists():
            gz = np.load(gf)
            gn, g6 = list(gz["gm_names"]), gz["gm"]
            ny_ = g6.shape[0] // 1460
            an_ = g6[: ny_ * 1460].reshape(ny_, 1460, -1).mean(1)
            logs[gate_lab if s_ == 0 else f"{gate_lab} s{s_}"] = np.stack(
                [np.arange(1, ny_ + 1), an_[:, gn.index("T_0")], an_[:, gn.index("T_7")]], 1)
    full = {m: load(f"{t}-s0") for m, t in MODELS.items()}
    full = {m: z for m, z in full.items() if z is not None}
    e3f = np.load(CLIM / "v9fix-s0" / "e3sm.npz") if (CLIM / "v9fix-s0" / "e3sm.npz").exists() else None
    if logs or (full and e3f is not None):
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.4))
        summ["stability"] = {"repeat": {}, "free16": {}}
        ref10 = annual(e3, "T_7")[list(e3["years"]).index(2009)] if 2009 in list(e3["years"]) else None
        for m, L in logs.items():
            c_, lb_ = COL.get(m, COL[gate_lab]), (m if m in COL else None)
            axs[0].plot(L[:, 0], L[:, 2], color=c_, lw=1.4, label=lb_, alpha=1 if m in COL else 0.55)
            axs[1].plot(L[:, 0], L[:, 1], color=c_, lw=1.4, label=lb_, alpha=1 if m in COL else 0.55)
            dep = L[np.abs(L[:, 2] - L[:5, 2].mean()) > 2]
            summ["stability"]["repeat"][m] = {"years_run": int(L[-1, 0]), "T_7_first5": float(L[:5, 2].mean()),
                                              "T_7_last": float(L[-1, 2]), "T_0_last": float(L[-1, 1]),
                                              "departs_2K_year": int(dep[0, 0]) if len(dep) else None}
        for ax, t in zip(axs[:2], ("near-surface T_7 (K)", "model-top T_0 (K)")):
            ax.set_title(f"{t}, repeating 2010 forcing", fontsize=9.5); ax.set_xlabel("year of the run")
        axs[0].legend(frameon=False, fontsize=8)
        if e3f is not None:
            for m, z in full.items():
                d = annual(z, "T_3") - annual(e3f, "T_3")[: len(annual(z, "T_3"))]
                yy = np.array(e3f["years"])[: len(d)]
                axs[2].plot(yy, d, "-o", ms=3, color=COL[m], label=m)
                summ["stability"]["free16"][m] = {"T_3_err_by_year": [round(float(x), 2) for x in d],
                                                  "T_7_err_by_year": [round(float(x), 2) for x in annual(z, "T_7") - annual(e3f, "T_7")[: len(d)]],
                                                  "years": [int(x) for x in yy]}
            axs[2].axhline(0, color="#888", lw=0.8)
            axs[2].set_title("16-year free runs (seed 0): global T_3 error (K)", fontsize=9.5); axs[2].set_xlabel("year")
        fig.savefig(out / "stability.png"); plt.close(fig)

    # 17. SST Green's functions, GFMIP protocol (Wu et al. 2025)
    g10 = ROOT / "gfmip" / "v10"  # use v10 only once every patch batch (14 warm + 14 cool) is in
    gtag = "v10" if ((g10 / "control.npz").exists() and len(list(g10.glob("warm-*.npz"))) >= 14
                     and len(list(g10.glob("cool-*.npz"))) >= 14) else "v9fix"
    gd = ROOT / "gfmip" / gtag
    glab = {"v10": "v10 (v9-fix + state dissipation)", "v9fix": "v9-fix"}[gtag]
    sp = 1 if gtag == "v10" else 0  # v10 (official patches, 20-year control, 10-year patches): drop year 1 as spin-up
    if (gd / "control.npz").exists() and list(gd.glob("warm-*.npz")) and list(gd.glob("cool-*.npz")):
        ctl = np.load(gd / "control.npz")
        Nc = float(ctl["annual"][sp:].mean())
        c10 = gd / "control10.npz"  # v9-fix: noise from the 10-year control's years 1-8 (it departs after year 8)
        sig_N = (float(np.load(c10)["annual"][:8, 0].std()) if (c10.exists() and gtag == "v9fix")
                 else float(ctl["annual"][sp:, 0].std()))
        rec = {}
        for sign in ("warm", "cool"):
            for f in sorted(gd.glob(f"{sign}-*.npz")):
                z = np.load(f)
                for k, nm in enumerate(z["names"]):
                    rec.setdefault(str(nm), {"phi0": float(z["phi0"][k]), "theta0": float(z["theta0"][k])})
                    rec[str(nm)][sign] = {"dN": float(z["annual"][sp:, k].mean() - Nc), "mean_dsst": float(z["mean_dsst"][k]),
                                          "tmap": z["tmap"][k]}
        ps_ = [r for r in rec.values() if "warm" in r and "cool" in r]
        n_all = len(ps_)
        # drop patches with (almost) no ice-free ocean under them: their sensitivity divides noise by ~0
        ps_ = [r for r in ps_ if abs(r["warm"]["mean_dsst"]) >= 1e-3 and abs(r["cool"]["mean_dsst"]) >= 1e-3]
        sens = {"warm": [], "cool": [], "avg": []}
        for r in ps_:
            w_, c_ = r["warm"], r["cool"]
            sens["warm"].append(w_["dN"] / w_["mean_dsst"])
            sens["cool"].append(c_["dN"] / c_["mean_dsst"])
            sens["avg"].append((w_["dN"] - c_["dN"]) / (w_["mean_dsst"] - c_["mean_dsst"]))
        yp = np.load(sorted(gd.glob("warm-*.npz"))[0])["annual"].shape[0] - sp
        mdsst = np.median([r["warm"]["mean_dsst"] for r in ps_])
        sig_av = sig_N * np.sqrt(2 / yp) / abs(2 * mdsst)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
        for ax, k in zip(axs, ("warm", "cool", "avg")):
            v = np.array(sens[k])
            sc = ax.scatter([r["theta0"] for r in ps_], [r["phi0"] for r in ps_], c=v, cmap="RdBu_r", vmin=-30, vmax=30, s=110, marker="s")
            sig = np.abs(v) > 2 * (sig_av if k == "avg" else sig_av * np.sqrt(2))
            ax.scatter(np.array([r["theta0"] for r in ps_])[sig], np.array([r["phi0"] for r in ps_])[sig], facecolors="none", edgecolors="k", s=110, marker="s", lw=0.8)
            ax.set_xlim(0, 360); ax.set_ylim(-75, 75)
            ax.set_title({"warm": "+2 K patches", "cool": "−2 K patches", "avg": "average of warm and cool"}[k]
                         + " : dN/dSST (W m⁻² K⁻¹)", fontsize=9.5)
        fig.colorbar(sc, ax=axs.tolist(), shrink=0.85)
        fig.savefig(out / "gfmip_sensitivity.png"); plt.close(fig)
        # three example patches (tropical ascent 0N 140E, subsidence 20S 260E, extratropical 40N 180E)
        ex = []
        for la_, lo_ in ((0, 140), (-20, 260), (40, 180)):
            r = min(ps_, key=lambda q: (q["phi0"] - la_) ** 2 + ((q["theta0"] - lo_ + 180) % 360 - 180) ** 2)
            ex.append(r)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.2))
        for ax, r in zip(axs, ex):
            mp = r["warm"]["tmap"] - ctl["tmap"][0]
            ax.pcolormesh(lon, lat, mp, cmap="RdBu_r", vmin=-15, vmax=15, shading="auto")
            ax.plot(r["theta0"], r["phi0"], "k+", ms=10)
            ax.set_title(f"+2 K at {r['phi0']:.0f}°, {r['theta0']:.0f}°E: ΔN map, global {r['warm']['dN']:+.2f} W/m²", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(out / "gfmip_examples.png"); plt.close(fig)
        # historical reconstruction of E3SM's annual net TOA anomalies from SST anomalies at the patch centres
        e3src = np.load(CLIM / "v9fix-s0" / "e3sm.npz") if (CLIM / "v9fix-s0" / "e3sm.npz").exists() else e3  # 2000-2015 E3SM
        nyr = e3src["monthly"].shape[0] // 12
        e3all = e3src["monthly"][: 12 * nyr].astype(np.float32)
        its_ = names.index("TS"); inet = names.index("net_TOA_down")
        ann_ts = e3all[:, its_].reshape(nyr, 12, 180, 360).mean(1)
        ann_N = gmean(e3all[:, inet].reshape(nyr, 12, 180, 360).mean(1), lat)
        clim_ts = ann_ts.mean(0)
        recon = np.zeros(nyr)
        for r in ps_:
            ii = int(np.abs(lat - r["phi0"]).argmin()); jj = int(np.abs(lon - r["theta0"]).argmin())
            dNav = 0.5 * (r["warm"]["dN"] - r["cool"]["dN"])
            recon += (ann_ts[:, ii, jj] - clim_ts[ii, jj]) * dNav / 2.0
        tgt = ann_N - ann_N.mean()
        emuN = {m: gmean(runs[m][0]["monthly"][: 12 * min(nyr, runs[m][0]["monthly"].shape[0] // 12), inet].astype(np.float32).reshape(-1, 12, 180, 360).mean(1), lat) for m in runs}
        fig, ax = plt.subplots(figsize=(8, 3.2))
        yy = np.array(e3src["years"])[:nyr]
        ax.plot(yy, tgt, color=COL["E3SM"], lw=2, label="E3SM AMIP (target)")
        ax.plot(yy, recon - recon.mean(), color=COL[glab], lw=1.6, ls="--", label=f"{glab} Green's functions × E3SM SST")
        for m, e in emuN.items():
            if m != glab:  # only the model whose Green's functions are shown (the others drift late in the decade)
                continue
            ax.plot(yy[:len(e)], e - e.mean(), color=COL[m], lw=1, alpha=0.7, label=f"{m} AMIP free run (2000-2009)")
        ax.set_ylabel("net TOA anomaly (W/m²)"); ax.legend(frameon=False, fontsize=8)
        fig.savefig(out / "gfmip_reconstruction.png"); plt.close(fig)
        summ["gfmip"] = {"model": glab, "official_patches": gtag == "v10", "control_years": int(ctl["annual"].shape[0] - sp),
                         "median_mean_dsst_per_K": float(mdsst / 2.0), "n_patches": len(ps_), "n_patches_run": n_all, "patch_years": int(yp), "sigma_N": sig_N,
                         "sigma_avg_W_m2_K": float(sig_av), "control_N": Nc,
                         "frac_significant_avg": float(np.mean(np.abs(sens["avg"]) > 2 * sig_av)),
                         "warm_cool_corr": float(np.corrcoef(sens["warm"], sens["cool"])[0, 1]),
                         "examples": [{"phi0": r["phi0"], "theta0": r["theta0"], "dN_warm": r["warm"]["dN"]} for r in ex],
                         "reconstruction": {"corr_with_E3SM": float(np.corrcoef(recon, tgt)[0, 1]),
                                            "rmse": float(np.sqrt(((recon - recon.mean() - tgt) ** 2).mean())),
                                            "std_recon": float(recon.std()), "std_target": float(tgt.std()),
                                            "trend_recon_per_decade": float(np.polyfit(yy, recon, 1)[0] * 10),
                                            "trend_target_per_decade": float(np.polyfit(yy, tgt, 1)[0] * 10)}}

    # 17b. E3SM-referenced local SST sensitivity (interannual regression of monthly anomalies on local SST, warm
    # tropical ocean): the AMIP counterpart of the GFMIP patch response
    its2 = names.index("TS")
    trop = (np.abs(lat) < 15)[:, None] & (ref_mean[its2] > 290)
    def an_(x):
        c = np.array([x[k::12].mean(0) for k in range(12)])
        return _detrend(x - np.tile(c, (len(x) // 12, 1, 1)))
    summ["local_sst_sensitivity"] = {}
    for lab, mon in [("E3SM", ref_m)] + [(m, runs[m][0]["monthly"][sl].astype(np.float32)) for m in runs]:
        a_ = an_(mon[:, its2].astype(np.float64))
        row = {}
        for v in ("net_TOA_down", "FLUT", "top_of_atmos_upward_shortwave_flux", "surface_precipitation_rate"):
            b_ = an_(mon[:, names.index(v)].astype(np.float64))
            r = (a_ * b_).mean(0) / (a_ * a_).mean(0)
            row[v] = float(np.nanmean(r[trop]) * (86400 if v == "surface_precipitation_rate" else 1))
            row[v + "_abs"] = float(np.nanmean(np.abs(r[trop])) * (86400 if v == "surface_precipitation_rate" else 1))
        summ["local_sst_sensitivity"][lab] = row

    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: summ[k] for k in summ if k not in ("time_mean_rmse", "taylor")}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
