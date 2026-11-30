"""E3SM's own 6-hour wave propagator against the emulator's and the Rossby-Haurwitz law's.

For every 6-hourly pair (x_t, x_t+1) of E3SM data, the complex amplitude a_s of zonal wavenumber s of V_k in a Gaussian
band (exege's projection: area weight x envelope x exp(-i s lon)); amplitudes are taken as anomalies from their monthly
mean so stationary waves do not pin the phase. The propagator is the least-squares complex ratio
r_s = sum a_t+1 conj(a_t) / sum |a_t|^2, giving a phase rate omega = -arg(r)/6h (rad/day, eastward positive) and a growth
rate ln|r|/6h. The emulator's propagator uses its one-step prediction from the same E3SM state x_t (raw network with
the checkpoint's correctors, noise zero). The law: omega = k U - beta k / (k^2 + l^2), U the band-mean zonal wind at the
same level, l^2 = 2 / (sigma a)^2 (exege's default). Per year, so years give the spread.

    python scripts/propagator.py --ckpt v10 --years 1955,1960,1963,1965,1970,1975 --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vit_interp import playground as pg
from vit_interp.data import N_ALL, N_PROG

A_EARTH, OMEGA_E, DT = 6.371e6, 7.292e-5, 21600.0
PHIS = (30.0, 45.0, 60.0, -45.0)
LEVELS = (2, 3, 4, 5)
SS = np.arange(1, 13)


def weights(lat, lon, phi0, sigma=10.0):
    band = np.exp(-(((lat - phi0) / sigma) ** 2))
    w = (np.cos(np.deg2rad(lat)) * band)[:, None] * np.ones((1, len(lon)))
    E = np.exp(-1j * SS[:, None] * np.deg2rad(lon)[None, :])  # (S, W)
    return w, E, band


def amps(field, w, E):
    """field (..., H, W) -> (..., S) complex amplitudes."""
    return np.einsum("...hw,hw,sw->...s", field, w, E)


def bandmean(field, lat, band):
    w = np.cos(np.deg2rad(lat)) * band ** 2
    return float((field.mean(-1) * w).sum() / w.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="v10")
    p.add_argument("--years", required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    em, meta = pg.load(a.ckpt, device="cuda")
    lat, lon = pg.lat_lon()
    W = {phi: weights(lat, lon, phi) for phi in PHIS}
    noise = torch.zeros(1, em.cfg.n_tokens, em.cfg.noise_dim, device=dev) if em.cfg.noise_dim else None
    vch = {k: pg.ch(f"V_{k}") for k in LEVELS}
    uch = {k: pg.ch(f"U_{k}") for k in LEVELS}
    res = {"ckpt": a.ckpt, "phis": PHIS, "levels": LEVELS, "s": SS.tolist(), "years": {}}
    for y in [int(v) for v in a.years.split(",")]:
        t0 = time.time()
        arr = np.load(Path(pg.DATA_ROOT) / f"{y}.npy", mmap_mode="r")
        times = json.loads((Path(pg.DATA_ROOT) / f"{y}.times.json").read_text())
        month = np.array([int(t[5:7]) for t in times])
        T = arr.shape[0]
        idx = np.arange(0, T - 1, a.stride)
        A0 = {(phi, k): [] for phi in PHIS for k in LEVELS}
        A1, A1e, Ub = ({key: [] for key in A0} for _ in range(3))
        for t in idx:
            x0 = np.asarray(arr[t, :N_ALL], dtype=np.float32)
            x1 = np.asarray(arr[t + 1, :N_PROG], dtype=np.float32)
            with torch.no_grad():
                xt = torch.from_numpy(x0).to(dev)[None]
                nxt, _, _ = em.step_corrected(xt, None, noise=noise, forcing_next=torch.from_numpy(
                    np.asarray(arr[t + 1, N_PROG:N_ALL], dtype=np.float32)).to(dev)[None])
                e1 = nxt[0].float().cpu().numpy()
            for phi in PHIS:
                w, E, band = W[phi]
                for k in LEVELS:
                    A0[(phi, k)].append(amps(x0[vch[k]], w, E))
                    A1[(phi, k)].append(amps(x1[vch[k]], w, E))
                    A1e[(phi, k)].append(amps(e1[vch[k]], w, E))
                    Ub[(phi, k)].append(bandmean(x0[uch[k]], lat, band))
        mo = month[idx]
        yr = {}
        for key in A0:
            a0, a1, ae = (np.array(d[key]) for d in (A0, A1, A1e))  # (n, S)
            for m in np.unique(mo):  # monthly-mean removal (the same mean for t and t+1)
                sel = mo == m
                mean = a0[sel].mean(0)
                a0[sel] -= mean
                a1[sel] -= mean
                ae[sel] -= mean
            den = (np.abs(a0) ** 2).sum(0)
            r_e3 = (a1 * np.conj(a0)).sum(0) / den
            r_em = (ae * np.conj(a0)).sum(0) / den
            U = float(np.mean(Ub[key]))
            phi = key[0]
            kz = SS / (A_EARTH * np.cos(np.deg2rad(phi)))
            beta = 2 * OMEGA_E * np.cos(np.deg2rad(phi)) / A_EARTH
            l2 = 2.0 / (np.deg2rad(10.0) * A_EARTH) ** 2
            law = (kz * U - beta * kz / (kz ** 2 + l2)) * 86400.0
            yr[f"{phi:g}_L{key[1]}"] = {
                "U": U, "law_omega": law.tolist(),
                "e3sm_omega": (-np.angle(r_e3) / DT * 86400).tolist(), "e3sm_growth": (np.log(np.abs(r_e3)) / DT * 86400).tolist(),
                "emu_omega": (-np.angle(r_em) / DT * 86400).tolist(), "emu_growth": (np.log(np.abs(r_em)) / DT * 86400).tolist(),
                "doppler": (kz * U * 86400).tolist(), "n": int(len(a0))}
        res["years"][str(y)] = yr
        print(f"{y}: {len(idx)} pairs in {(time.time() - t0) / 60:.1f} min", flush=True)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / f"propagator-{Path(str(a.ckpt)).stem}.json").write_text(json.dumps(res))
    # summary at 45N, level 3
    ys = list(res["years"])
    for key in ("45_L3", "-45_L3"):
        e = np.array([res["years"][y][key]["e3sm_omega"] for y in ys]); m = np.array([res["years"][y][key]["emu_omega"] for y in ys])
        law = np.array([res["years"][y][key]["law_omega"] for y in ys])
        print(key, "s:", SS.tolist())
        print("  E3SM ", np.round(e.mean(0), 2), "+-", np.round(e.std(0), 2))
        print("  emu  ", np.round(m.mean(0), 2))
        print("  law  ", np.round(law.mean(0), 2))


if __name__ == "__main__":
    main()
