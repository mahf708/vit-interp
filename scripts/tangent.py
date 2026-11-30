"""The emulator's instability as an operator: Arnoldi on the tangent-linear closed-loop step, restricted to a band.

The closed-loop step is what a free run applies: the network (noise zero), the patch-jitter offset of that step, the
correctors, the seam filter and (optionally) the state dissipation, and the prescribed ocean TS. Its tangent-linear
map about a real 2010 trajectory is applied with forward-mode AD (torch.func.jvp; the math attention backend, which
supports it), composed over one 16-step jitter cycle (the monodromy M), and restricted to the ripple band: zonal
anomalies of every T, U, V and water level over 60S-60N, meridional periods 2.6-3.05 rows, in std-normalized units.
scipy's eigs (Arnoldi) gives M's leading eigenvalues; growth per step = |lambda|^(1/16) - 1.

    python scripts/tangent.py eig --ckpt v10 --eps 0.0 --out DIR [--clamp L0MLP] [--start 0]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

from vit_interp import playground as pg
from vit_interp.data import N_ALL, N_PROG, PROG_NAMES
from vit_interp.evaluate import _prescribe
from vit_interp.filters import PatchJitter, SeamFilter, StateDissipation

ATM = [i for i, n in enumerate(PROG_NAMES) if n.rsplit("_", 1)[0] in ("T", "U", "V", "specific_total_water")]


def make_band(lat, pmin=2.6, pmax=3.05):
    rows = np.where(np.abs(lat) <= 60)[0]
    k = np.arange(len(rows) // 2 + 1)
    per = len(rows) / np.maximum(k, 1e-9)
    keep = torch.tensor(((per >= pmin) & (per <= pmax)).astype(np.float32))
    return torch.tensor(rows), keep


class Closed:
    def __init__(self, em, lat, eps: float, filter_first: bool, dev, clamp: str = ""):
        self.em, self.dev = em, dev
        self.seam = SeamFilter(lat, 360, 60.0, 1).to(dev)
        self.sd = StateDissipation(lat, ATM, eps).to(dev) if eps else None
        self.filter_first = filter_first or bool(eps)
        self.noise = torch.zeros(1, em.cfg.n_tokens, em.cfg.noise_dim, device=dev) if em.cfg.noise_dim else None
        self.clamp = [c for c in clamp.replace("+", ",").split(",") if c]
        self.std = em.std[:, :N_PROG].to(dev)

    def _hooks(self, x_base_n, oy, ox):
        """Hooks that hold the clamped components at their value on the base state (so their response is zero)."""
        if not self.clamp:
            return None
        names, heads = set(), {}
        for c in self.clamp:
            if c.endswith("MLP"):
                names.add(f"blocks.{int(c[1:-3])}.hook_mlp_out")
            else:
                i, h = c[1:].split("H")
                n = f"blocks.{int(i)}.attn.hook_result"
                names.add(n)
                heads.setdefault(n, []).append(int(h))
        cache: dict = {}
        with torch.no_grad():
            self.em.net(PatchJitter._shift(x_base_n, oy, ox), cache=cache, names=names, noise=self.noise)
        hooks = {}
        for n in names:
            ref = cache[n].detach()
            if n in heads:
                hs = heads[n]

                def f(t, ref=ref, hs=hs):
                    out = t.clone()
                    out[..., hs, :] = ref[..., hs, :].to(t.dtype)
                    return out
            else:
                def f(t, ref=ref):
                    return ref.to(t.dtype).expand_as(t)
            hooks[n] = f
        return hooks

    def step(self, prog, forcing, forcing_next, truth_next, oy, ox, hooks=None):
        em = self.em
        x = torch.cat([prog, forcing], 1)
        xn = em.normalize(x)
        d = PatchJitter._unshift(em.net(PatchJitter._shift(xn, oy, ox), hooks=hooks, noise=self.noise), oy, ox)
        nxt, diag = em.physical(x, d)
        if self.filter_first:
            nxt = self.seam.apply(prog, nxt)
            if self.sd is not None:
                nxt = self.sd(nxt)
        if em.corrector is not None:
            nxt, diag, _ = em.corrector(x, nxt, diag, self.ref, forcing_next)
        if not self.filter_first:
            nxt = self.seam.apply(prog, nxt)
        return _prescribe(nxt, truth_next)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["eig", "power"])
    p.add_argument("--cycles", type=int, default=24, help="power: monodromy applications")
    p.add_argument("--init", default="", help="power: start from a saved vector (vec-*.npy) to continue an iteration")
    p.add_argument("--advance", action="store_true",
                   help="power: move the base trajectory on by one cycle each time (finite-time Lyapunov) instead of "
                        "repeating the same 16 steps (Floquet)")
    p.add_argument("--ckpt", default="v10")
    p.add_argument("--eps", type=float, default=0.0)
    p.add_argument("--filter-first", action="store_true", help="seam filter before the correctors (always with --eps)")
    p.add_argument("--start", type=int, default=0, help="2010 index of the base trajectory's first state")
    p.add_argument("--cycle", type=int, default=16, help="steps composed (the jitter cycle is 16)")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--ncv", type=int, default=16)
    p.add_argument("--clamp", default="", help="components held at their base value, e.g. L0MLP,L1MLP or L6H1")
    p.add_argument("--pmin", type=float, default=2.6)
    p.add_argument("--pmax", type=float, default=3.05)
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from scipy.sparse.linalg import LinearOperator, eigs

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    em, _ = pg.load(a.ckpt, device="cuda")
    em = em.float()
    lat, lon = pg.lat_lon()
    rows, keep = make_band(lat, a.pmin, a.pmax)
    rows, keep = rows.to(dev), keep.to(dev)
    cl = Closed(em, lat, a.eps, a.filter_first, dev, a.clamp)
    state = {}

    def setup(start):
        tr = pg.truth(start, a.cycle, 2010, device=dev)[0]  # (cycle + 1, C, H, W)
        jit = PatchJitter(em.cfg.patch, "cycle16")
        offs = [jit.next_shift() for _ in range(start + a.cycle)][start:]
        cl.ref = em.corrector.seed_dry_mass(tr[:1, :N_ALL]) if em.corrector is not None else None
        state.update(tr=tr, offs=offs, hooks=[cl._hooks(em.normalize(tr[t:t + 1, :N_ALL]), *offs[t]) for t in range(a.cycle)])

    setup(a.start)
    std = cl.std
    H, W = 180, 360
    shape = (len(ATM), len(rows), W)

    def P(u):  # u (32, R, W) normalized -> band-projected
        u = u - u.mean(-1, keepdim=True)
        f = torch.fft.rfft(u, dim=1) * keep[None, :, None]
        return torch.fft.irfft(f, n=len(rows), dim=1)

    def to_state(u):
        v = torch.zeros(1, N_PROG, H, W, device=dev)
        full = torch.zeros(len(ATM), H, W, device=dev)
        full[:, rows] = u
        v[0, ATM] = full * std[0, ATM]
        return v

    def from_state(v):
        return (v[0, ATM] / std[0, ATM])[:, rows]

    nmv = [0]

    def matvec(vec):
        u = P(torch.tensor(np.asarray(vec).real.reshape(shape), dtype=torch.float32, device=dev))
        v = to_state(u)
        with sdpa_kernel(SDPBackend.MATH):
            tr, offs, hooks = state["tr"], state["offs"], state["hooks"]
            for t in range(a.cycle):
                base = tr[t:t + 1, :N_PROG]
                f = lambda s, t=t: cl.step(s, tr[t:t + 1, N_PROG:N_ALL], tr[t + 1:t + 2, N_PROG:N_ALL], tr[t + 1:t + 2],
                                           *offs[t], hooks=hooks[t])
                _, v = jvp(f, (base,), (v,))
        nmv[0] += 1
        return P(from_state(v)).reshape(-1).double().cpu().numpy()

    n = int(np.prod(shape))
    t0 = time.time()

    def describe(u):
        e = (u ** 2).reshape(4, 8, -1).sum(-1)
        f = np.abs(np.fft.rfft(u, axis=1)) ** 2
        kk = np.arange(f.shape[1])
        per = float(len(rows) / max((f.sum((0, 2)) * kk).sum() / f.sum(), 1e-9))
        fz = np.abs(np.fft.rfft(u, axis=2)) ** 2
        kz = float((fz.sum((0, 1)) * np.arange(fz.shape[2])).sum() / fz.sum())
        return {"share_T_U_V_q": (e.sum(1) / e.sum()).tolist(), "level_profile": (e.sum(0) / e.sum()).tolist(),
                "mean_meridional_period_rows": per, "mean_zonal_wavenumber": kz}

    if a.what == "power":
        # band-restricted power iteration on the monodromy (Floquet / finite-time Lyapunov estimate): the log-growth
        # per cycle converges to the top growth rate even when eigenvalues cluster
        rng = np.random.default_rng(0)
        v0n = np.load(a.init) if a.init else rng.standard_normal(shape)
        v = P(torch.tensor(v0n, dtype=torch.float32, device=dev)).reshape(-1).double().cpu().numpy()
        v /= np.linalg.norm(v)
        logs, descs = [], []
        for c in range(a.cycles):
            tc = time.time()
            if a.advance and c:
                setup((a.start + c * a.cycle) % (1440 - a.cycle))
            w = matvec(v)
            g = np.linalg.norm(w)
            logs.append(float(np.log(g)))
            v = w / g
            descs.append(describe(v.reshape(shape)))
            print(f"cycle {c + 1}: growth per step {np.exp(logs[-1] / a.cycle) - 1:+.3e}  "
                  f"V share {descs[-1]['share_T_U_V_q'][2]:.3f}  ({time.time() - tc:.0f} s)", flush=True)
        half = len(logs) // 2
        rate = float(np.exp(np.mean(logs[half:]) / a.cycle) - 1)
        se = float(np.std(logs[half:]) / np.sqrt(max(1, len(logs) - half)) / a.cycle)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        tag = a.tag or (f"power-{Path(str(a.ckpt)).stem}-eps{a.eps:g}" + ("-ff" if a.filter_first else "")
                        + f"-s{a.start}" + ("-adv" if a.advance else "") + (f"-clamp{a.clamp}" if a.clamp else ""))
        res = {"ckpt": a.ckpt, "eps": a.eps, "start": a.start, "cycle": a.cycle, "clamp": a.clamp, "band": [a.pmin, a.pmax],
               "log_growth_per_cycle": logs, "growth_per_step": rate, "growth_per_step_se": se,
               "final": descs[-1], "minutes": (time.time() - t0) / 60}
        (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
        np.save(out / f"vec-{tag}.npy", v.reshape(shape).astype(np.float32))
        print(f"growth per step (last half) {rate:+.3e} +- {se:.1e}; final structure {descs[-1]}", flush=True)
        return
    v0 = P(torch.randn(shape, device=dev)).reshape(-1).double().cpu().numpy()
    op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    vals, vecs = eigs(op, k=a.k, ncv=a.ncv, v0=v0, which="LM", tol=1e-4, maxiter=40)
    order = np.argsort(-np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]
    growth = (np.abs(vals) ** (1.0 / a.cycle) - 1.0)
    modes = []
    for j in range(len(vals)):
        u = np.real(vecs[:, j]).reshape(shape)
        e = (u ** 2).reshape(4, 8, -1).sum(-1)  # (var, level) energy
        share = (e.sum(1) / e.sum()).tolist()
        f = np.abs(np.fft.rfft(u, axis=1)) ** 2
        kk = np.arange(f.shape[1])
        per = float(len(rows) / max((f.sum((0, 2)) * kk).sum() / f.sum(), 1e-9))
        fz = np.abs(np.fft.rfft(u, axis=2)) ** 2
        kz = float((fz.sum((0, 1)) * np.arange(fz.shape[2])).sum() / fz.sum())
        modes.append({"lambda": [float(vals[j].real), float(vals[j].imag)], "abs": float(abs(vals[j])),
                      "growth_per_step": float(growth[j]), "share_T_U_V_q": share,
                      "level_profile": (e.sum(0) / e.sum()).tolist(), "mean_meridional_period_rows": per,
                      "mean_zonal_wavenumber": kz})
        print(f"lambda {vals[j]:.5f} |.| {abs(vals[j]):.5f} growth/step {growth[j]:+.2e} share T/U/V/q "
              f"{np.round(share, 3)} period {per:.2f} rows k {kz:.1f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{Path(str(a.ckpt)).stem}-eps{a.eps:g}-s{a.start}" + (f"-clamp{a.clamp}" if a.clamp else "")
    res = {"ckpt": a.ckpt, "eps": a.eps, "start": a.start, "cycle": a.cycle, "clamp": a.clamp, "band": [a.pmin, a.pmax],
           "n_matvec": nmv[0], "minutes": (time.time() - t0) / 60, "modes": modes}
    (out / f"eig-{tag}.json").write_text(json.dumps(res, indent=1))
    np.save(out / f"eigvec-{tag}.npy", np.real(vecs[:, 0]).reshape(shape).astype(np.float32))
    print(f"done: {nmv[0]} matvecs in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
