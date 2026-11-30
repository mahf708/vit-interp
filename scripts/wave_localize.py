"""Which components implement the emulator's (correct) wave propagation? Resample ablation on held-out years.

For pairs (x_t, x_t+1) of never-used E3SM years, the emulator's one-step propagator of V's zonal wavenumbers in latitude
bands (as scripts/propagator.py: monthly-anomaly amplitudes, least-squares complex ratio, phase rate in rad/day) is
measured with the network intact and with ONE component resample-ablated: its output replaced by its output on a donor
state from another time (the same batch rolled by one), which keeps activations on-distribution, unlike mean ablation.
Effect = change in the phase-rate error against E3SM's own propagator (s = 3-10), for V at level 3 at 45N and 45S, and
as a specificity control the change in the one-step RMSE of V_3. Raw network (noise zero, no correctors).

    python scripts/wave_localize.py --ckpt v10 --years 1965,1975 --stride 4 --out DIR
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

DT = 21600.0
KEYS = ((45.0, 3), (-45.0, 3), (30.0, 3), (60.0, 3))
SS = np.arange(1, 13)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="v10")
    p.add_argument("--years", default="1965,1975")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    em, _ = pg.load(a.ckpt, device="cuda")
    lat, lon = pg.lat_lon()
    noise = lambda b: torch.zeros(b, em.cfg.n_tokens, em.cfg.noise_dim, device=dev) if em.cfg.noise_dim else None  # noqa: E731
    comps = [f"L{i}H{h}" for i in range(em.cfg.depth) for h in range(em.cfg.heads)] + [f"L{i}MLP" for i in range(em.cfg.depth)]
    hook_of = {c: (f"blocks.{int(c[1:-3])}.hook_mlp_out" if c.endswith("MLP") else f"blocks.{int(c[1:].split('H')[0])}.attn.hook_result")
               for c in comps}
    head_of = {c: (None if c.endswith("MLP") else int(c.split("H")[1])) for c in comps}
    names = sorted(set(hook_of.values()))
    W = {}
    for phi, _ in KEYS:
        band = np.exp(-(((lat - phi) / 10.0) ** 2))
        w = (np.cos(np.deg2rad(lat)) * band)[:, None] * np.ones((1, len(lon)))
        E = np.exp(-1j * SS[:, None] * np.deg2rad(lon)[None, :])
        W[phi] = (torch.tensor(w, device=dev, dtype=torch.float32), torch.tensor(E, device=dev, dtype=torch.complex64))
    vch = {lv: pg.ch(f"V_{lv}") for _, lv in KEYS}

    def amps(f):  # f (B, H, W) -> {phi: (B, S)}
        return {phi: torch.einsum("bhw,hw,sw->bs", f.to(torch.complex64), W[phi][0].to(torch.complex64), W[phi][1])
                for phi, _ in KEYS}

    variants = ["intact"] + comps
    A0 = {k: [] for k in KEYS}
    A1 = {k: [] for k in KEYS}
    AE = {v: {k: [] for k in KEYS} for v in variants}
    SE = {v: 0.0 for v in variants}
    MO, nn = [], 0
    t0 = time.time()
    for y in [int(v) for v in a.years.split(",")]:
        arr = np.load(Path(pg.DATA_ROOT) / f"{y}.npy", mmap_mode="r")
        times = json.loads((Path(pg.DATA_ROOT) / f"{y}.times.json").read_text())
        idx = np.arange(0, arr.shape[0] - 1, a.stride)
        for b0 in range(0, len(idx), a.batch):
            ii = idx[b0:b0 + a.batch]
            x0 = torch.from_numpy(np.stack([np.asarray(arr[t, :N_ALL], np.float32) for t in ii])).to(dev)
            x1 = torch.from_numpy(np.stack([np.asarray(arr[t + 1, :N_PROG], np.float32) for t in ii])).to(dev)
            B = x0.shape[0]
            xn = em.normalize(x0)
            donor = torch.roll(xn, 1, 0) if B > 1 else xn
            with torch.no_grad():
                dc: dict = {}
                em.net(donor, cache=dc, names=set(names), noise=noise(B))
                for v in variants:
                    hooks = None
                    if v != "intact":
                        h, hd = hook_of[v], head_of[v]
                        ref = dc[h]
                        if hd is None:
                            hooks = {h: (lambda t, ref=ref: ref.to(t.dtype))}
                        else:
                            def f(t, ref=ref, hd=hd):
                                o = t.clone()
                                o[..., hd, :] = ref[..., hd, :].to(t.dtype)
                                return o
                            hooks = {h: f}
                    d = em.net(xn, hooks=hooks, noise=noise(B))
                    nxt = x0[:, :N_PROG] + d[:, :N_PROG].float() * em.res_std
                    for (phi, lv) in KEYS:
                        AE[v][(phi, lv)].append(amps(nxt[:, vch[lv]])[phi].cpu().numpy())
                    SE[v] += float(((nxt[:, vch[3]] - x1[:, vch[3]]) ** 2).mean()) * B
            for (phi, lv) in KEYS:
                A0[(phi, lv)].append(amps(x0[:, vch[lv]])[phi].cpu().numpy())
                A1[(phi, lv)].append(amps(x1[:, vch[lv]])[phi].cpu().numpy())
            MO += [f"{y}-{times[t][5:7]}" for t in ii]
            nn += B
        print(f"{y} done: {nn} pairs, {(time.time() - t0) / 60:.1f} min", flush=True)
    MO = np.array(MO)

    def omega(a0, a1):
        a0, a1 = a0.copy(), a1.copy()
        for m in np.unique(MO):
            s = MO == m
            mean = a0[s].mean(0)
            a0[s] -= mean
            a1[s] -= mean
        r = (a1 * np.conj(a0)).sum(0) / (np.abs(a0) ** 2).sum(0)
        return -np.angle(r) / DT * 86400

    sel = (SS >= 3) & (SS <= 10)
    res = {"ckpt": a.ckpt, "years": a.years, "n_pairs": nn, "keys": [f"{p:g}_L{l}" for p, l in KEYS], "s": SS.tolist(),
           "e3sm": {}, "variants": {}}
    for k in KEYS:
        res["e3sm"][f"{k[0]:g}_L{k[1]}"] = omega(np.concatenate(A0[k]), np.concatenate(A1[k])).tolist()
    for v in variants:
        ent = {"rmse_V3": float(np.sqrt(SE[v] / nn))}
        for k in KEYS:
            om = omega(np.concatenate(A0[k]), np.concatenate(AE[v][k]))
            e3 = np.array(res["e3sm"][f"{k[0]:g}_L{k[1]}"])
            ent[f"{k[0]:g}_L{k[1]}"] = {"omega": om.tolist(), "err": float(np.abs(om - e3)[sel].mean())}
        res["variants"][v] = ent
    base = res["variants"]["intact"]
    for v in comps:
        r = res["variants"][v]
        r["d_err"] = float(np.mean([r[kk]["err"] - base[kk]["err"] for kk in res["keys"]]))
        r["d_rmse_rel"] = r["rmse_V3"] / base["rmse_V3"] - 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"wave_localize-{Path(str(a.ckpt)).stem}.json").write_text(json.dumps(res, indent=1))
    print("intact: phase error", {k: round(base[k]["err"], 4) for k in res["keys"]}, "rmse V3", round(base["rmse_V3"], 3))
    for v in sorted(comps, key=lambda c: -res["variants"][c]["d_err"])[:15]:
        r = res["variants"][v]
        print(f"{v:7s} d_err {r['d_err']:+.4f} rad/day   rmse +{100 * r['d_rmse_rel']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
