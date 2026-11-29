"""The long-run stability gate: N-year repeating-forcing runs from climate_run.py --repeat.

Per run: annual global means (every T level, q_0, q_7, PS, OSR, FLUT, net TOA, net flux into the atmosphere),
the linear trend over years --from..N in units per decade, and the max |annual anomaly| about the run's
own years 1-5 mean; for runs with monthly maps, the mode-band (2.6-3.05 rows) power of V_3 and T_2 against
E3SM's same calendar year (from a --truth run's e3sm.npz).

    python scripts/gate_report.py --ref climate/v9fix-s0/e3sm.npz --ref-year-index 10 climate/gate-*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mode_screen import band_power  # same band definition as the 8-year screen

SER = [f"T_{k}" for k in range(8)] + ["specific_total_water_0", "specific_total_water_7", "PS",
                                      "top_of_atmos_upward_shortwave_flux", "FLUT"]
SHORT = {"specific_total_water_0": "q_0", "specific_total_water_7": "q_7",
         "top_of_atmos_upward_shortwave_flux": "OSR"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-year-index", type=int, default=10, help="the reference's year index of the repeated year")
    p.add_argument("--from", dest="y0", type=int, default=5)
    p.add_argument("--json", default=None)
    p.add_argument("--screen", default=None, help="mode_screen.py --json output, plotted with the gate runs' band")
    p.add_argument("--png", default=None)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    t = np.load(a.ref)
    names = list(t["names"])
    lat = t["lat"]
    rows = np.where(np.abs(lat) <= 60)[0]
    tm = t["monthly"][12 * a.ref_year_index: 12 * (a.ref_year_index + 1)]
    refb = {c: band_power(np.asarray(tm[:, names.index(c)], np.float64), rows, 2.6, 3.05) for c in ("V_3", "T_2")}
    out = {}
    for r in a.runs:
        f = Path(r) / "emu.npz"
        if not f.exists():
            print(r, "missing"); continue
        e = np.load(f)
        gm, gn = e["gm"], list(e["gm_names"])
        ny = gm.shape[0] // 1460
        ann = gm[: ny * 1460].reshape(ny, 1460, -1).mean(1)
        en = e["energy"][: ny * 1460].reshape(ny, 1460, 3).mean(1)
        ser = {SHORT.get(c, c): ann[:, gn.index(c)] for c in SER}
        ser["netTOA"], ser["Fnet_atm"] = en[:, 2], en[:, 1]
        yrs = np.arange(1, ny + 1)
        res = {"years": ny, "blow": str(e["blow"]), "series": {k: v.round(4).tolist() for k, v in ser.items()},
               "trend_per_decade": {}, "max_dev": {}}
        sel = yrs >= a.y0
        for k, v in ser.items():
            res["trend_per_decade"][k] = float(np.polyfit(yrs[sel], v[sel], 1)[0] * 10) if sel.sum() > 2 else float("nan")
            res["max_dev"][k] = float(np.abs(v - v[:5].mean()).max())
        if e["monthly"].shape[0] >= 12:
            m = e["monthly"]
            nym = m.shape[0] // 12
            res["band"] = {}
            for c in ("V_3", "T_2"):
                x = np.asarray(m[: nym * 12, names.index(c)], np.float64)
                rb = band_power(x, rows, 2.6, 3.05) / np.tile(refb[c], nym)
                res["band"][c] = rb.reshape(nym, 12).mean(1).round(2).tolist()
        out[Path(r).name] = res
        tr, md = res["trend_per_decade"], res["max_dev"]
        print(f"== {Path(r).name}: {ny} years, blow-up {res['blow']}")
        print("   trend/decade (yr %d-%d): " % (a.y0, ny) + ", ".join(
            f"{k} {tr[k]:+.3f}" for k in ["T_0", "T_1", "T_2", "T_3", "T_5", "T_7", "OSR", "FLUT", "netTOA", "Fnet_atm"]))
        print("   q_0 trend %+.2e/decade (mean %.2e); max |dev| T_0 %.2f T_1 %.2f T_3 %.2f T_7 %.2f K" % (
            tr["q_0"], ser["q_0"].mean(), md["T_0"], md["T_1"], md["T_3"], md["T_7"]))
        if "band" in res:
            b = res["band"]["V_3"]
            print("   V_3 mode band x E3SM, years 1,5,10,20,30,40,50:", [b[i - 1] for i in (1, 5, 10, 20, 30, 40, 50) if i <= len(b)])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if a.png and a.screen:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sc = json.loads(Path(a.screen).read_text())
        lab = {"v9fix-s0": ("v9-fix (control)", "#eb6834", 2.2), "scr-ff": ("seam filter before correctors", "#999", 1),
               "scr-jrand": ("random jitter", "#bbb", 1), "scr-jlon": ("longitude-only jitter", "#ccc", 1),
               "scr-sh2": ("2 Shapiro passes on the increment", "#555", 1),
               "scr-sd002": ("state dissipation eps 0.002", "#c39bd3", 1), "scr-sd005": ("eps 0.005", "#a569bd", 1),
               "scr-sd02": ("eps 0.02 (v10)", "#8e44ad", 2.2), "scr-sdV005": ("eps 0.005, V only", "#d2b4de", 1),
               "scr-sdTUV01": ("eps 0.01, T/U/V only", "#7d3c98", 1)}
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
        for k, v in sc.items():
            nm, c, lw = lab.get(k, (k, "#888", 1))
            axs[0].semilogy(np.arange(1, len(v["V_3"]["band"]) + 1), v["V_3"]["band"], "-o", ms=3, color=c, lw=lw, label=nm)
        axs[0].axhline(1, color="#111", lw=0.8)
        axs[0].set_title("8-year screen (2000-2007): V_3 power at 2.6-3.05 rows, x E3SM", fontsize=9.5)
        axs[0].set_xlabel("year"); axs[0].legend(frameon=False, fontsize=7, ncol=2)
        for k, r in out.items():
            if "band" in r:
                col = "#8e44ad" if "sd02" in k else "#e0a800"
                axs[1].semilogy(np.arange(1, len(r["band"]["V_3"]) + 1), r["band"]["V_3"], color=col, lw=1.6, label=f"{k}: V_3")
                axs[1].semilogy(np.arange(1, len(r["band"]["T_2"]) + 1), r["band"]["T_2"], color=col, lw=1, ls="--", label=f"{k}: T_2")
        axs[1].axhline(1, color="#111", lw=0.8); axs[1].set_ylim(0.3, 1e4)
        axs[1].set_title("v10, 50 years repeating 2010: the same band, x E3SM 2010", fontsize=9.5)
        axs[1].set_xlabel("year of the run"); axs[1].legend(frameon=False, fontsize=7.5)
        fig.tight_layout(); fig.savefig(a.png, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
