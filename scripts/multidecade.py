"""Multi-decadal free runs with real forcing (climate_run.py --years 1980-2015): annual global means against E3SM
(from the seed run made with --truth), biases, correlations, linear trends and the largest annual error.

    python scripts/multidecade.py --runs climate/v10-1980-s0 climate/v10-1980-s1 climate/v10-1980-s2 --out climate/analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

VARS = [("T_7", "near-surface T (K)", 1.0), ("T_3", "mid-troposphere T (K)", 1.0), ("T_0", "model-top T (K)", 1.0),
        ("TS", "surface T (K)", 1.0), ("specific_total_water_7", "near-surface water (g/kg)", 1e3),
        ("surface_precipitation_rate", "precipitation (mm/day)", 86400.0), ("net_TOA_down", "net TOA radiation (W/m²)", 1.0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    truth = next(Path(r) / "e3sm.npz" for r in a.runs if (Path(r) / "e3sm.npz").exists())
    t = np.load(truth)
    names, lat = list(t["names"]), t["lat"]
    y0 = int(np.asarray(t["years"])[0])
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(t["lon"])))
    w /= w.sum()
    tm = t["monthly"]
    ny = tm.shape[0] // 12  # complete years only
    yrs = np.arange(y0, y0 + ny)

    def ann(m, c):
        x = m[: ny * 12, names.index(c)]
        return np.array([(x[i * 12:(i + 1) * 12].mean(0) * w).sum() for i in range(ny)])

    runs = [np.load(Path(r) / "emu.npz")["monthly"] for r in a.runs]
    res = {"years": [int(yrs[0]), int(yrs[-1])], "n_seeds": len(runs), "vars": {}}
    fig, axs = plt.subplots(2, 2, figsize=(13, 6.4))
    for c, lab, sc in VARS:
        e = ann(tm, c) * sc
        em = [ann(r, c) * sc for r in runs]
        res["vars"][c] = {"label": lab, "bias": [float((x - e).mean()) for x in em],
                          "corr": [float(np.corrcoef(x, e)[0, 1]) for x in em],
                          "trend_e3sm": float(np.polyfit(yrs, e, 1)[0] * 10),
                          "trend_emu": [float(np.polyfit(yrs, x, 1)[0] * 10) for x in em],
                          "max_abs_err": [float(np.abs(x - e).max()) for x in em]}
    for ax, (c, lab, sc) in zip(axs.flat, [VARS[0], VARS[1], VARS[2], VARS[6]]):
        e = ann(tm, c) * sc
        ax.plot(yrs, e, color="#111", lw=2, label="E3SM")
        for i, r in enumerate(runs):
            ax.plot(yrs, ann(r, c) * sc, color="#8e44ad", lw=1.1, alpha=0.8, label="v10, 3 seeds" if i == 0 else None)
        ax.axvline(2009.5, color="#888", lw=0.8, ls=":")
        ax.set_title(lab, fontsize=9.5)
    axs[0, 0].legend(frameon=False, fontsize=8)
    axs[0, 0].text(2010, axs[0, 0].get_ylim()[0], " blind years →", fontsize=7.5, color="#666", va="bottom")
    fig.suptitle(f"Annual global means, free runs {yrs[0]}–{yrs[-1]} with real SST, sea ice and solar forcing", fontsize=10.5)
    fig.tight_layout()
    out = Path(a.out)
    fig.savefig(out / "multidecade.png", dpi=130)
    plt.close(fig)
    (out / "multidecade.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: (np.round(vv, 3).tolist() if isinstance(vv, list) else vv) for kk, vv in v.items() if kk != "label"}
                      for k, v in res["vars"].items()}, indent=0)[:1500])


if __name__ == "__main__":
    main()
