"""Why does the emulator amplify a meridional ripple of period ~2.8 grid rows? One-step gain of planted waves.

A wave delta = A cos(2 pi i / P) cos(s lon) (i = latitude row, tapered to zero poleward of 60 deg) is planted in
one variable at every level of a real 2010 state; the raw network (no correctors, noise zero) is stepped from
x + delta and x - delta, averaged over patch-jitter offsets, and the half-difference of the next states is
projected on delta:

    g(P) = <next(x + d) - next(x - d), d> / (2 <d, d>)      (1 = carried unchanged, > 1 = amplified)

    python scripts/ripple_probe.py sweep   --ckpt PATH --out DIR          gain vs P (normal, no embedding blur)
    python scripts/ripple_probe.py heads   --ckpt PATH --out DIR --period 2.8   change in gain per mean-ablated head/MLP
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vit_interp import playground as pg
from vit_interp.filters import PatchJitter

PERIODS = [2.2, 2.4, 2.6, 2.7, 2.8, 2.9, 3.0, 3.3, 3.6, 4.0, 5.0, 6.0, 8.0]


def plant(lat, lon, period, s=20, amp=1.0):
    i = np.arange(len(lat))
    taper = np.clip((60.0 - np.abs(lat)) / 10.0, 0, 1)  # 1 inside 50S-50N, 0 poleward of 60
    return (amp * np.cos(2 * np.pi * i / period) * taper)[:, None] * np.cos(np.deg2rad(s * lon))[None, :]


def gain(em, xs, var, d, offsets, hooks=None, noise_draws=0):
    """Mean over states and jitter offsets of the projected one-step gain for a plant d in var_0..var_7.
    noise_draws > 0: the stochastic model's noise switched on, the same draw for x + d and x - d, averaged over draws."""
    dt = torch.as_tensor(d, dtype=torch.float32, device=xs[0].device)
    chans = [pg.ch(f"{var}_{k}") for k in range(8)]
    num, den = 0.0, 0.0
    for x in xs:
        xp, xm = x.clone(), x.clone()
        for c in chans:
            xp[0, c] += dt
            xm[0, c] -= dt
        for oy, ox in offsets:
            sh = lambda z: PatchJitter._shift(z, oy, ox)  # noqa: E731
            un = lambda z: PatchJitter._unshift(z, oy, ox)  # noqa: E731
            for k in range(max(1, noise_draws)):
                nz = em.net.sample_noise(1, x.device) if noise_draws else None
                a, _ = pg.step(em, sh(xp), hooks=hooks, noise=nz)
                b, _ = pg.step(em, sh(xm), hooks=hooks, noise=nz)
                r = 0.5 * un(a - b)[0]
                for c in chans:
                    num += float((r[c] * dt).sum())
                    den += float((dt * dt).sum())
    return num / den


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["sweep", "heads", "mode"])
    p.add_argument("--mode-src", default="/lcrc/globalscratch/ac.ngmahfouz/vit-interp/climate/v9fix-s0",
                   help="mode: a climate_run dir with emu.npz and e3sm.npz; the grown ripple is read from it")
    p.add_argument("--mode-month", type=int, default=90, help="mode: monthly index (90 = year 8 of a 2000 start)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--period", type=float, default=2.8)
    p.add_argument("--amp", type=float, default=0.5, help="plant amplitude (m/s for V/U, K for T)")
    p.add_argument("--var", default="V")
    p.add_argument("--n-states", type=int, default=8)
    p.add_argument("--n-offsets", type=int, default=16)
    p.add_argument("--noise-draws", type=int, default=0, help="> 0: stochastic noise on (same draw for the pair)")
    p.add_argument("--amps", default="", help="sweep the plant amplitude instead (comma list, at --period): nonlinearity")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    em, _ = pg.load(a.ckpt)
    dev = next(em.parameters()).device
    lat, lon = pg.lat_lon()
    xs = [pg.state(int(t)).to(dev) for t in np.linspace(0, 1400, a.n_states)]
    allo = [(oy, ox) for oy in range(4) for ox in range(4)]
    offsets = allo[:: max(1, 16 // a.n_offsets)]
    res: dict = {"var": a.var, "amp": a.amp, "n_states": a.n_states, "offsets": offsets}
    if a.what == "mode":
        # the ripple a free run actually grew: band-pass (2.6-3.05 rows, 60S-60N, zonal anomaly) the monthly-mean
        # emulator-minus-E3SM difference of every T, U, V, water level, then plant it whole or one variable at a time
        e = np.load(Path(a.mode_src) / "emu.npz")
        t = np.load(Path(a.mode_src) / "e3sm.npz")
        nm = list(e["names"])
        diff = (e["monthly"][a.mode_month] - t["monthly"][a.mode_month]).astype(np.float64)
        rows = np.where(np.abs(lat) <= 60)[0]
        k = np.fft.rfftfreq(len(rows)) * len(rows)
        per = len(rows) / np.maximum(k, 1e-9)
        keep = ((per >= 2.6) & (per <= 3.05)).astype(float)
        groups = {"T": [], "U": [], "V": [], "specific_total_water": []}
        pat = {}
        for v in groups:
            for lv in range(8):
                c = f"{v}_{lv}"
                x = diff[nm.index(c)][rows]
                x = x - x.mean(-1, keepdims=True)
                f = np.fft.irfft(np.fft.rfft(x, axis=0) * keep[:, None], n=len(rows), axis=0)
                full = np.zeros((len(lat), len(lon)))
                full[rows] = f
                pat[c] = full
        std = em.std[0, :, 0, 0].cpu().numpy()
        scale = a.amp / max(np.sqrt(np.mean(pat[f"V_{lv}"] ** 2)) for lv in range(8))  # V rms -> amp (m/s)
        res["mode"] = {"src": a.mode_src, "month": a.mode_month, "scale": float(scale)}

        def gain_multi(sel):
            num = den = 0.0
            per_var = {v: [0.0, 0.0] for v in groups}
            for x in xs:
                xp, xm = x.clone(), x.clone()
                ds = {}
                for c in pat:
                    if c.rsplit("_", 1)[0] in sel:
                        dtc = torch.as_tensor(pat[c] * scale, dtype=torch.float32, device=dev)
                        ds[c] = dtc
                        xp[0, pg.ch(c)] += dtc
                        xm[0, pg.ch(c)] -= dtc
                for oy, ox in offsets:
                    an, _ = pg.step(em, PatchJitter._shift(xp, oy, ox))
                    bn, _ = pg.step(em, PatchJitter._shift(xm, oy, ox))
                    r = 0.5 * PatchJitter._unshift(an - bn, oy, ox)[0]
                    for c, dtc in ds.items():
                        sd = float(std[pg.ch(c)]) ** 2
                        nu, de = float((r[pg.ch(c)] * dtc).sum()) / sd, float((dtc * dtc).sum()) / sd
                        num += nu; den += de
                        pv = per_var[c.rsplit("_", 1)[0]]; pv[0] += nu; pv[1] += de
            return num / den, {v: (p_[0] / p_[1] if p_[1] else None) for v, p_ in per_var.items()}

        for lab, sel in (("all four (the grown mode)", set(groups)), ("V only", {"V"}), ("T only", {"T"}),
                         ("U only", {"U"}), ("water only", {"specific_total_water"}), ("U and V", {"U", "V"})):
            g, pv = gain_multi(sel)
            res["mode"][lab] = {"gain": g, "per_var": pv}
            print(f"{lab:28s} gain {g:.5f}   per variable " + ", ".join(f"{v}: {x:.4f}" for v, x in pv.items() if x is not None), flush=True)
        (out / "mode.json").write_text(json.dumps(res, indent=1))
        return
    if a.what == "sweep":
        cfg = em.net.cfg
        orig = cfg.embed_filter
        for label, filt in (("normal", cfg.embed_filter), ("no embedding blur", ())):
            cfg.embed_filter = filt
            res[label] = {}
            for P in PERIODS:
                g = gain(em, xs, a.var, plant(lat, lon, P, amp=a.amp), offsets, noise_draws=a.noise_draws)
                res[label][str(P)] = g
                print(f"{label:18s} P={P:4.1f} rows  gain {g:.5f}", flush=True)
        cfg.embed_filter = orig
        if a.amps:  # amplitude dependence at --period (normal embedding), noise as set
            res["amps"] = {}
            for am in (float(v) for v in a.amps.replace("+", ",").split(",")):
                g = gain(em, xs, a.var, plant(lat, lon, a.period, amp=am), offsets, noise_draws=a.noise_draws)
                res["amps"][str(am)] = g
                print(f"amp {am:6.3f}  P={a.period} gain {g:.5f}", flush=True)
        (out / f"sweep-{a.var}.json").write_text(json.dumps(res, indent=1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for label, c in (("normal", "#8e44ad"), ("no embedding blur", "#e0a800")):
            ax.plot(PERIODS, [res[label][str(P)] for P in PERIODS], "-o", ms=4, color=c, label=label)
        ax.axhline(1, color="#111", lw=0.8); ax.axvspan(2.6, 3.05, color="#ddd", alpha=0.6, lw=0)
        ax.set_xlabel("meridional period of the planted wave (grid rows)"); ax.set_ylabel("one-step gain")
        ax.set_title(f"Raw network, plant in {a.var} at all levels (zonal wavenumber 20)", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"sweep-{a.var}.png", dpi=130); plt.close(fig)
    else:
        from emergent import _ablation_hooks  # noqa: E402  (scripts/ on sys.path when run as a script)
        d = plant(lat, lon, a.period, amp=a.amp)
        base = gain(em, xs, a.var, d, offsets)
        res["base"] = base
        print(f"base gain at P={a.period}: {base:.5f}", flush=True)
        comps = [f"L{i}H{h}" for i in range(em.cfg.depth) for h in range(em.cfg.heads)] + [f"L{i}MLP" for i in range(em.cfg.depth)]
        res["delta"] = {}
        for c in comps:
            g = gain(em, xs, a.var, d, offsets, hooks=_ablation_hooks(em, c))
            res["delta"][c] = g - base
            print(f"  ablate {c:7s} gain {g:.5f}  change {g - base:+.5f}", flush=True)
        (out / f"heads-{a.var}-P{a.period}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()


def figure(d: Path, out_png: Path):
    """The three-panel summary used on the evaluation page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sv, st = json.loads((d / "sweep-V.json").read_text()), json.loads((d / "sweep-T.json").read_text())
    hd = json.loads((d / "heads-V-P2.8.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for s, c, nm in ((sv, "#8e44ad", "V"), (st, "#e67e22", "T")):
        axs[0].plot(PERIODS, [s["normal"][str(P)] for P in PERIODS], "-o", ms=4, color=c, label=f"plant in {nm}")
        axs[0].plot(PERIODS, [s["no embedding blur"][str(P)] for P in PERIODS], "--", color=c, lw=1, label=f"{nm}, embedding blur off")
    axs[0].axhline(1, color="#111", lw=0.8); axs[0].axvspan(2.6, 3.05, color="#ddd", alpha=0.6, lw=0)
    axs[0].set_xlabel("meridional period (grid rows)"); axs[0].set_title("one-step gain of a planted wave", fontsize=9.5)
    axs[0].legend(frameon=False, fontsize=7.5)
    zp = [P for P in PERIODS if P <= 3.3]
    for s, c, nm in ((sv, "#8e44ad", "V"), (st, "#e67e22", "T")):
        axs[1].plot(zp, [1e3 * (s["normal"][str(P)] - 1) for P in zp], "-o", ms=4, color=c, label=nm)
    axs[1].axhline(0, color="#111", lw=0.8); axs[1].axvspan(2.6, 3.05, color="#ddd", alpha=0.6, lw=0)
    axs[1].set_ylim(-20, 3); axs[1].set_xlabel("meridional period (grid rows)")
    axs[1].set_title("zoom: (gain - 1) x 1000; > 0 grows", fontsize=9.5); axs[1].legend(frameon=False, fontsize=8)
    items = sorted(hd["delta"].items(), key=lambda t: t[1])
    sel = items[:6] + items[-4:]
    axs[2].barh([k for k, _ in sel], [1e3 * v for _, v in sel], color=["#2a78d6" if v < 0 else "#c0392b" for _, v in sel])
    axs[2].axvline(0, color="#111", lw=0.8); axs[2].invert_yaxis()
    axs[2].set_title(f"change of the 2.8-row V gain when mean-ablated (x 1000; base +{1e3 * (hd['base'] - 1):.2f})", fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
