"""Weather-forecast skill and ensemble calibration, as in McGibbon et al. (2026, ACE2.5-ERA5): weekly starts over
a held-out year, an n-member ensemble each, out to 10 days (true forcings, prescribed ocean TS, correctors, patch
jitter + seam filter). Per lead day: global RMSE of the ensemble mean and of one member, fair CRPS, spread, the
spread/skill ratio (skill = ensemble-mean RMSE corrected for finite ensemble size), and the rank of E3SM within
the sorted ensemble pooled over grid points (every 4th), starts and leads 1-10 days.

    python scripts/forecast_calib.py --ckpt v8 --year 2012 --members 8 --out FILE.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vit_interp.corrector import attach, diag_names_of
from vit_interp.data import N_ALL, N_PROG, PROG_NAMES, Stats, resolve_checkpoint
from vit_interp.emulator import Emulator
from vit_interp.evaluate import Stepper, _prescribe, _to
from vit_interp.filters import PatchJitter, SeamFilter

DATA = "/lcrc/globalscratch/ac.ngmahfouz/vit-interp/data-v2"
VARS = ["PS", "T_7", "U_3", "V_3", "specific_total_water_7", "T_0", "U_0", "surface_precipitation_rate"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--year", type=int, default=2012)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--days", type=int, default=10)
    p.add_argument("--n-starts", type=int, default=52)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--state-diss", type=float, default=0.0, help="filters.StateDissipation eps (T, U, V, q), with the seam filter first")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    meta = json.loads((Path(DATA) / "meta.json").read_text())
    lat, lon = np.asarray(meta["lat"]), np.asarray(meta["lon"])
    em, ck = Emulator.load(resolve_checkpoint(a.ckpt), Stats(DATA), lat, map_location=dev)
    em = em.to(dev).eval()
    attach(em, ck, meta)
    dnames = diag_names_of(ck)
    names_all = meta["names"]
    sdiss = None
    if a.state_diss:
        from vit_interp.data import PROG_NAMES
        from vit_interp.filters import StateDissipation
        ch = [i for i, n in enumerate(PROG_NAMES) if n.rsplit("_", 1)[0] in ("T", "U", "V", "specific_total_water")]
        sdiss = StateDissipation(lat, ch, a.state_diss).to(dev)
    step = Stepper(em, dev, SeamFilter(lat, len(lon), 60.0, 1).to(dev), PatchJitter(em.cfg.patch, "cycle16"),
                   smooth_first=bool(a.state_diss), state_filter=sdiss)
    arr = np.load(Path(DATA) / f"{a.year}.npy", mmap_mode="r")
    n, M, L = 4 * a.days, a.members, a.days
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    w = torch.tensor(w / w.sum(), device=dev, dtype=torch.float32)
    starts = np.linspace(0, arr.shape[0] - n - 2, a.n_starts).round().astype(int)
    pv = [(v, PROG_NAMES.index(v)) if v in PROG_NAMES else (v, N_PROG + dnames.index(v)) for v in VARS]
    tv = [names_all.index(v) for v in VARS]
    se_m = np.zeros((len(VARS), L)); se_1 = np.zeros((len(VARS), L)); crps = np.zeros((len(VARS), L)); var = np.zeros((len(VARS), L))
    ranks = np.zeros((len(VARS), M + 1))
    for s0 in starts:
        x = _to(dev, np.repeat(arr[s0][None, :N_PROG], M, 0))
        step.reset()
        for t in range(n):
            forcing = _to(dev, np.repeat(arr[s0 + t][None, N_PROG:N_ALL], M, 0))
            tr = _to(dev, arr[s0 + t + 1][None, :N_ALL])
            x = step(x, forcing, tr[:, N_PROG:N_ALL].expand(M, -1, -1, -1))
            x = _prescribe(x, tr.expand(M, -1, -1, -1))
            if (t + 1) % 4:
                continue
            d = (t + 1) // 4 - 1
            full = torch.cat([x, step.diag], 1) if step.diag is not None else x
            truth = _to(dev, arr[s0 + t + 1][tv])
            for i, (v, ci) in enumerate(pv):
                e = full[:, ci].float()  # (M, H, W)
                y = truth[i].float()
                mean = e.mean(0)
                se_m[i, d] += float(((mean - y) ** 2 * w).sum()) / len(starts)
                se_1[i, d] += float(((e[0] - y) ** 2 * w).sum()) / len(starts)
                var[i, d] += float((e.var(0, unbiased=True) * w).sum()) / len(starts)
                # fair CRPS: E|X-y| - 1/(2 M (M-1)) sum_{i!=j} |X_i - X_j|
                t1 = (e - y).abs().mean(0)
                t2 = (e[:, None] - e[None]).abs().sum((0, 1)) / (2 * M * (M - 1))
                crps[i, d] += float(((t1 - t2) * w).sum()) / len(starts)
                sub = (slice(None), slice(None, None, 4), slice(None, None, 4))
                r = (e[sub] < y[sub[1:]]).sum(0).flatten()
                ranks[i] += torch.bincount(r, minlength=M + 1).cpu().numpy()
        print("start", s0, flush=True)
    rmse_m, rmse_1, spread = np.sqrt(se_m), np.sqrt(se_1), np.sqrt(var)
    skill = rmse_m * np.sqrt(M / (M + 1))  # finite-ensemble correction (Leutbecher & Palmer 2008 style)
    res = {"ckpt": a.ckpt, "year": a.year, "members": M, "starts": starts.tolist(), "vars": VARS,
           "rmse_ens_mean": rmse_m.tolist(), "rmse_member": rmse_1.tolist(), "crps": crps.tolist(),
           "spread": spread.tolist(), "spread_skill": (spread / skill).tolist(),
           "rank_hist": (ranks / ranks.sum(1, keepdims=True)).tolist()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for i, v in enumerate(VARS):
        print(f"{v}: RMSE day1/5/10 {rmse_m[i, 0]:.3g}/{rmse_m[i, 4]:.3g}/{rmse_m[i, 9]:.3g}, spread/skill "
              f"{(spread / skill)[i, 0]:.2f}/{(spread / skill)[i, 4]:.2f}/{(spread / skill)[i, 9]:.2f}", flush=True)


if __name__ == "__main__":
    main()
