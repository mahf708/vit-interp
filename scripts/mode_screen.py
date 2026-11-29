"""Score free runs on the near-grid-scale meridional mode behind the 10-13-year runaway.

For each run (an emu.npz with monthly maps from climate_run.py), per year: emulator / E3SM power of the
zonal-anomaly field in the meridional period band 2.6-3.05 rows (the mode) and 3.3-4.6 rows (a control
band), 60S-60N, for V_3, V_5, T_2; the growth rate of the mode band (log power per year, fitted over years
2..N); and the climate cost: global-mean T bias by level and the time-mean T_3 RMSE against E3SM.

    python scripts/mode_screen.py --ref climate/v9fix-s0/e3sm.npz climate/v9fix-s0 climate/scr-*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FIELDS = ["V_3", "V_5", "T_2"]


def band_power(m, rows, pmin, pmax):
    x = m[:, rows, :]
    x = x - x.mean(-1, keepdims=True)
    F = np.fft.rfft(x, axis=1)
    k = np.arange(F.shape[1])
    per = len(rows) / np.maximum(k, 1)
    sel = (per >= pmin) & (per <= pmax)
    return (np.abs(F[:, sel]) ** 2).sum((1, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--years", type=int, default=8)
    p.add_argument("--json", default=None)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    t = np.load(a.ref)
    names = list(t["names"])
    tm = t["monthly"][: 12 * a.years]  # NpzFile re-reads an array on every access: read once
    lat = t["lat"]
    rows = np.where(np.abs(lat) <= 60)[0]
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(t["lon"])))
    w /= w.sum()
    nm = 12 * a.years
    ref = {}
    for c in FIELDS:
        m = np.asarray(tm[:nm, names.index(c)], dtype=np.float64)
        ref[c] = (band_power(m, rows, 2.6, 3.05), band_power(m, rows, 3.3, 4.6))
    tlev = [f"T_{k}" for k in range(8)]
    ref_gm = np.array([[(np.asarray(tm[i, names.index(c)]) * w).sum() for c in tlev] for i in range(nm)])
    out = {}
    for r in a.runs:
        f = Path(r) / "emu.npz"
        if not f.exists():
            print(r, "missing"); continue
        e = np.load(f)
        em_ = e["monthly"][:nm]
        n = em_.shape[0]
        ny = n // 12
        if ny < 2:
            print(r, "too short", n); continue
        res = {}
        for c in FIELDS:
            m = np.asarray(em_[:ny * 12, names.index(c)], dtype=np.float64)
            rb = band_power(m, rows, 2.6, 3.05) / ref[c][0][:ny * 12]
            rc = band_power(m, rows, 3.3, 4.6) / ref[c][1][:ny * 12]
            yb, yc = rb.reshape(ny, 12).mean(1), rc.reshape(ny, 12).mean(1)
            yrs = np.arange(1, ny + 1)
            slope = float(np.polyfit(yrs[1:], np.log(yb[1:]), 1)[0]) if ny >= 3 else float("nan")
            res[c] = {"band": yb.round(2).tolist(), "ctrl": yc.round(2).tolist(), "slope": round(slope, 3)}
        gm = np.array([[(np.asarray(em_[i, names.index(c)]) * w).sum() for c in tlev] for i in range(ny * 12)])
        bias = (gm - ref_gm[:ny * 12]).reshape(ny, 12, 8).mean(1)
        t3 = np.asarray(em_[:ny * 12, names.index("T_3")], dtype=np.float64).mean(0)
        r3 = np.asarray(tm[:ny * 12, names.index("T_3")], dtype=np.float64).mean(0)  # the same years
        rmse = float(np.sqrt((((t3 - r3) ** 2) * w).sum()))
        res["gm_T_bias_by_year"] = bias.round(2).tolist()
        res["T3_rmse"] = round(rmse, 3)
        out[Path(r).name] = res
        print(f"== {Path(r).name} ({ny} y)  T_3 time-mean RMSE {rmse:.3f} K")
        for c in FIELDS:
            print(f"  {c:4s} mode band x E3SM by year {res[c]['band']}  slope {res[c]['slope']:+.2f}/yr (log power)")
            print(f"  {'':4s} control band            {res[c]['ctrl']}")
        print("  gm T bias, last year, levels 0-7:", bias[-1].round(2).tolist())
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
