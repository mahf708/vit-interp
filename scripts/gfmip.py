"""SST Green's functions following the GFMIP protocol (Bloch-Johnson et al. 2024), as Wu et al. (2025) did for
ACE2-EAMv3: a control run with a repeating climatological SST / sea-ice annual cycle, and +-2 K SST patch runs
(cos^2 patches every 10 deg of latitude and 40 deg of longitude, over ice-free ocean). Patches run in batches
(one batch element per patch). Saves annual global-mean net TOA radiation per run and time-mean net TOA maps.

    python scripts/gfmip.py clim  --out DIR                     (build the climatological forcing once, CPU)
    python scripts/gfmip.py run   --ckpt v8 --years 5 --patches 0-15 --sign 1 --out DIR/v8
    python scripts/gfmip.py run   --ckpt v8 --years 20 --control --out DIR/v8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DATA = "/lcrc/globalscratch/ac.ngmahfouz/vit-interp/data-v2"
A_P = 2.0


def patch_list(lat, lon, ocean_icefree):
    """GFMIP patch centres (10 deg x 40 deg spacing, alternate latitude rows offset by 20 deg) keeping those
    with >= 3% of their footprint on ice-free ocean; returns [(phi0, theta0, dSST map)]."""
    out = []
    for i, phi0 in enumerate(np.arange(-80, 81, 10)):
        for theta0 in np.arange(0 if i % 2 == 0 else 20, 360, 40):
            dphi = np.minimum(np.abs(lat - phi0) / 10.0, 0.5)
            dth = np.minimum(np.abs(((lon - theta0 + 180) % 360) - 180) / 40.0, 0.5)
            shape = np.cos(np.pi * dphi)[:, None] ** 2 * np.cos(np.pi * dth)[None, :] ** 2
            foot = shape > 0
            if foot.sum() == 0 or (ocean_icefree & foot).sum() / foot.sum() < 0.03:
                continue
            out.append((float(phi0), float(theta0), (shape * ocean_icefree).astype(np.float32)))
    return out


def clim(a):
    meta = json.loads((Path(DATA) / "meta.json").read_text())
    names = meta["names"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acc = {c: None for c in ("TS", "ICEFRAC", "OCNFRAC")}
    years = range(2001, 2011)
    for y in years:
        arr = np.load(Path(DATA) / f"{y}.npy", mmap_mode="r")
        for c in acc:
            x = np.asarray(arr[:1460, names.index(c)], dtype=np.float32)
            acc[c] = x if acc[c] is None else acc[c] + x
        print("clim", y, flush=True)
    arr = np.load(Path(DATA) / "2005.npy", mmap_mode="r")
    np.savez(out / "clim_forcing.npz", TS=acc["TS"] / len(years), ICEFRAC=acc["ICEFRAC"] / len(years),
             OCNFRAC=acc["OCNFRAC"] / len(years), SOLIN=np.asarray(arr[:1460, names.index("SOLIN")], dtype=np.float32),
             init=np.asarray(arr[0, :39], dtype=np.float32))
    print("wrote clim_forcing.npz", flush=True)


def official(a):
    """Interpolate the official GFMIP +2 K patch anomalies (gfmip.org, 'patches' file: 109 patches, monthly, regular
    1 deg grid) to the data grid's latitudes; save official_patches.npz (names, phi0, theta0, anom (P, 12, H, W) f16)."""
    import re

    import netCDF4

    meta = json.loads((Path(DATA) / "meta.json").read_text())
    lat = np.asarray(meta["lat"])
    d = netCDF4.Dataset(a.src)
    olat = np.asarray(d.variables["latitude"][:], dtype=np.float64)
    cen = []
    for n in d.variables:
        m = re.match(r"sst_patch_([\d.]+)E_(-?[\d.]+)N_2K_anomaly$", n)
        if m:
            cen.append((float(m.group(2)), float(m.group(1)), n))
    cen.sort()
    out = np.zeros((len(cen), 12, len(lat), 360), np.float16)
    for k, (_, _, n) in enumerate(cen):
        x = np.ma.filled(d.variables[n][:].astype(np.float64), 0.0)
        x[~np.isfinite(x) | (np.abs(x) > 100)] = 0.0
        for mth in range(12):  # linear interpolation in latitude, column by column (longitudes already match)
            out[k, mth] = np.stack([np.interp(lat, olat, x[mth, :, j]) for j in range(x.shape[-1])], 1)
        print("patch", k, n, flush=True)
    np.savez(Path(a.out) / "official_patches.npz", names=np.array([c[2] for c in cen]), phi0=np.array([c[0] for c in cen]),
             theta0=np.array([c[1] for c in cen]), anom=out)
    print("wrote official_patches.npz", len(cen), "patches", flush=True)


MONTH_OF_ROW = np.repeat(np.arange(12), 4 * np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))  # noleap, 6-hourly


def run(a):
    import torch

    from vit_interp.corrector import attach, diag_names_of
    from vit_interp.data import N_ALL, N_PROG, Stats, resolve_checkpoint
    from vit_interp.emulator import Emulator
    from vit_interp.evaluate import Stepper
    from vit_interp.filters import PatchJitter, SeamFilter

    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    meta = json.loads((Path(DATA) / "meta.json").read_text())
    names = meta["names"]
    lat, lon = np.asarray(meta["lat"]), np.asarray(meta["lon"])
    root = Path(a.out).parent
    c = dict(np.load(root / "clim_forcing.npz"))  # read every array once (NpzFile re-reads on each access)
    ocean = c["OCNFRAC"].mean(0) > 0.5
    icefree = c["ICEFRAC"].max(0) < 0.001
    if a.official:  # the official GFMIP patches (monthly anomalies), from `gfmip.py official`
        op = np.load(root / "official_patches.npz")
        patches = [(float(op["phi0"][i]), float(op["theta0"][i]), None) for i in range(len(op["names"]))]
    else:
        patches = patch_list(lat, lon, ocean & icefree)
    if a.control:  # --control-batch n: n independent control members in one batch (batch-size check)
        nb = max(1, a.control_batch)
        sel, dsst = [(f"control{i}", 0, 0) for i in range(nb)], np.zeros((nb, 1, 180, 360), np.float32)
    else:
        i0, i1 = (int(x) for x in a.patches.split("-"))
        idx = list(range(i0, min(i1 + 1, len(patches))))
        sel = [(f"p{i:03d}", patches[i][0], patches[i][1]) for i in idx]
        if a.official:
            dsst = np.stack([a.sign * op["anom"][i].astype(np.float32) for i in idx])  # (B, 12, H, W), +-2 K at the centre
        else:
            dsst = np.stack([a.sign * A_P * patches[i][2] for i in idx])[:, None]  # (B, 1, H, W)
    B = len(sel)
    em, ck = Emulator.load(resolve_checkpoint(a.ckpt), Stats(DATA), lat, map_location=dev)
    em = em.to(dev).eval()
    attach(em, ck, meta)
    dn = diag_names_of(ck)
    isw, ifl = N_PROG + dn.index("top_of_atmos_upward_shortwave_flux"), N_PROG + dn.index("FLUT")
    sdiss = None
    if a.state_diss:
        from vit_interp.data import PROG_NAMES
        from vit_interp.filters import StateDissipation
        ch = [i for i, n in enumerate(PROG_NAMES) if n.rsplit("_", 1)[0] in ("T", "U", "V", "specific_total_water")]
        sdiss = StateDissipation(lat, ch, a.state_diss).to(dev)
    step = Stepper(em, dev, SeamFilter(lat, len(lon), 60.0, 1).to(dev), PatchJitter(em.cfg.patch, "cycle16"),
                   smooth_first=bool(a.state_diss), state_filter=sdiss)
    fi = {n: names.index(n) - N_PROG for n in ("SOLIN", "PHIS", "LANDFRAC", "OCNFRAC", "ICEFRAC")}
    its = names.index("TS")
    init = torch.tensor(c["init"], device=dev)
    state = init[None, :N_PROG].repeat(B, 1, 1, 1)
    forc0 = init[N_PROG:N_ALL][None].repeat(B, 1, 1, 1)
    dsst_t = torch.tensor(dsst, device=dev)
    ocean_t = torch.tensor(c["OCNFRAC"].mean(0) > 0.5, device=dev)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    wt = torch.tensor(w / w.sum(), device=dev, dtype=torch.float64)
    annual, tmap, nmap = [], torch.zeros(B, 180, 360, device=dev, dtype=torch.float64), 0
    gpu = {k: torch.tensor(c[k], device=dev) for k in ("SOLIN", "ICEFRAC", "OCNFRAC", "TS")}  # (1460, H, W) each
    t0 = time.time()
    for y in range(a.years):
        acc, n = torch.zeros(B, device=dev, dtype=torch.float64), 0
        for r in range(1460):
            r1 = (r + 1) % 1460
            def forcing(rr):
                f = forc0.clone()
                f[:, fi["SOLIN"]] = gpu["SOLIN"][rr]
                f[:, fi["ICEFRAC"]] = gpu["ICEFRAC"][rr]
                f[:, fi["OCNFRAC"]] = gpu["OCNFRAC"][rr]
                return f
            fnow, fnext = forcing(r), forcing(r1)
            state = step(state, fnow, fnext)
            ts = gpu["TS"][r1][None] + (dsst_t[:, MONTH_OF_ROW[r1]] if dsst_t.shape[1] == 12 else dsst_t[:, 0])
            state[:, its] = torch.where(ocean_t[None], ts, state[:, its])
            net = fnext[:, fi["SOLIN"]] - step.diag[:, isw - N_PROG] - step.diag[:, ifl - N_PROG]
            acc += (net.double() * wt).sum((-2, -1)); n += 1
            if y >= a.spinup:
                tmap += net.double(); nmap += 1
        annual.append((acc / n).cpu().numpy())
        if not torch.isfinite(state).all():
            print("non-finite state; stopping", flush=True)
            break
        print(f"year {y + 1}/{a.years}: mean net TOA {float((acc / n).mean()):+.2f} W/m2 "
              f"({(time.time() - t0) / (y + 1):.0f} s/yr for {B} runs)", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = ("control" if a.control_batch <= 1 else f"control-b{a.control_batch}") if a.control else f"{'warm' if a.sign > 0 else 'cool'}-{a.patches}"
    np.savez(out / f"{tag}.npz", names=np.array([s[0] for s in sel]), phi0=np.array([s[1] for s in sel]),
             theta0=np.array([s[2] for s in sel]), annual=np.array(annual), tmap=(tmap / max(nmap, 1)).float().cpu().numpy(),
             mean_dsst=np.array([float((dsst[i].mean(0) * w * (ocean & icefree)).sum() / (w * (ocean & icefree)).sum())
                                 for i in range(B)]), spinup=a.spinup)
    print("wrote", out / f"{tag}.npz", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["clim", "run", "list", "official"])
    p.add_argument("--src", default=None, help="official: the GFMIP patches netCDF")
    p.add_argument("--official", action="store_true", help="run: use the official GFMIP patches (official_patches.npz)")
    p.add_argument("--state-diss", type=float, default=0.0, help="run: StateDissipation eps (v10: 0.02)")
    p.add_argument("--ckpt", default="v8")
    p.add_argument("--years", type=int, default=5)
    p.add_argument("--spinup", type=int, default=0)
    p.add_argument("--patches", default="0-15")
    p.add_argument("--sign", type=int, default=1)
    p.add_argument("--control", action="store_true")
    p.add_argument("--control-batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.what == "clim":
        clim(a)
    elif a.what == "official":
        official(a)
    elif a.what == "list":
        meta = json.loads((Path(DATA) / "meta.json").read_text())
        c = np.load(Path(a.out) / "clim_forcing.npz")
        ps = patch_list(np.asarray(meta["lat"]), np.asarray(meta["lon"]), (c["OCNFRAC"].mean(0) > 0.5) & (c["ICEFRAC"].max(0) < 0.001))
        print(len(ps), "patches")
    else:
        run(a)


if __name__ == "__main__":
    main()
