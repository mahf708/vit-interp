"""A multi-year free run that accumulates, for the emulator AND for E3SM over the same years (processed by
the same code), the diagnostics used by the ACE evaluation papers (Duncan et al. 2024; Wu et al. 2025, 2026;
Clark et al. 2025; McGibbon et al. 2026):

  monthly means      every prognostic and diagnostic channel + net TOA radiation (float32)
  daily means        precipitation, FLUT, U_7, U_2, V_7 in 25S-25N (float16); 10S-10N precipitation (Hovmoller)
  histograms         daily-mean precipitation (global, tropical ocean 10S-10N, CONUS), 400 log bins
  spectra            spherical power spectrum of daily-mean precipitation (time mean)
  global means       6-hourly, every channel; total energy path and net energy flux into the atmosphere
  polar vortex       6-hourly zonal-mean U_0 at 60N and 60S
  cyclones           6-hourly candidate tropical cyclones (a simplified TempestExtremes-like detector)

    python scripts/climate_run.py --ckpt v8 --years 2000-2015 --seed 0 --out DIR/v8-s0 [--truth]
    python scripts/climate_run.py --ckpt v8 --repeat 2010 --n-years 80 --out DIR/v8-repeat   (stability)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vit_interp.corrector import attach, diag_names_of
from vit_interp.data import N_ALL, N_PROG, PROG_NAMES, Stats, resolve_checkpoint
from vit_interp.emulator import Emulator
from vit_interp.ensemble import RealSHT
from vit_interp.evaluate import Stepper, _prescribe, _to
from vit_interp.filters import PatchJitter, SeamFilter, StateDissipation

DATA = "/lcrc/globalscratch/ac.ngmahfouz/vit-interp/data-v2"
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
BANDF = ["surface_precipitation_rate", "FLUT", "U_7", "U_2", "V_7"]
EDGES = np.concatenate([[0.0], np.logspace(-3, np.log10(1000.0), 400)])  # mm/day


class Acc:
    """Accumulators for one source (emulator or E3SM)."""

    def __init__(self, names, lat, lon, landfrac, ocnfrac, dev):
        self.names, self.dev, self.light = names, dev, False
        self.lat, self.lon = lat, lon
        self.C = len(names) + 1  # + net TOA
        self.mon_sum = torch.zeros(self.C, len(lat), len(lon), device=dev, dtype=torch.float64)
        self.mon_n, self.monthly = 0, []
        self.day_sum = torch.zeros(len(names) + 1, len(lat), len(lon), device=dev, dtype=torch.float64)
        self.day_n = 0
        self.band = np.abs(lat) <= 25
        self.eq = np.abs(lat) <= 10
        self.daily_band, self.daily_eq = [], []
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
        self.w = torch.tensor(w / w.sum(), device=dev)
        trop_ocean = (np.abs(lat)[:, None] <= 10) & (ocnfrac > 0.5)
        conus = ((lat >= 25) & (lat <= 50))[:, None] & ((lon >= 235) & (lon <= 293))[None, :] & (landfrac > 0.5)
        self.regions = {"global": torch.tensor(w, device=dev), "tropical_ocean": torch.tensor(w * trop_ocean, device=dev),
                        "conus": torch.tensor(w * conus, device=dev)}
        self.hist = {k: np.zeros(len(EDGES) - 1) for k in self.regions}
        self.edges = torch.tensor(EDGES, device=dev)
        self.spec_sum, self.spec_n = None, 0
        self.gm, self.vortex, self.energy, self.tc = [], [], [], []

    def add(self, fields: torch.Tensor):
        """fields (C-1, H, W) physical, one 6-h sample; returns nothing."""
        self.day_sum[:-1] += fields.double()
        self.day_n += 1
        self.gm.append((fields.double() * self.w).sum((-2, -1)).float().cpu().numpy())

    def end_day(self, sht, precip_i):
        d = (self.day_sum[:-1] / max(self.day_n, 1)).float()
        self.day_sum.zero_(); self.day_n = 0
        p = d[precip_i] * 86400.0  # kg m-2 s-1 -> mm/day
        for k, rw in self.regions.items():
            m = rw > 0
            idx = torch.bucketize(p[m].clamp(min=0), self.edges, right=True) - 1  # bin i: EDGES[i] <= p < EDGES[i+1]
            idx = idx.clamp(0, len(EDGES) - 2)
            self.hist[k] += torch.bincount(idx, weights=rw[m].float(), minlength=len(EDGES) - 1).double().cpu().numpy()
        c = sht(p[None])[0]
        pw = (c.abs() ** 2)
        pw[:, 1:] *= 2
        s = pw.sum(-1).double()  # power by total wavenumber l
        self.spec_sum = s if self.spec_sum is None else self.spec_sum + s
        self.spec_n += 1
        idx = [self.names.index(f) for f in BANDF]
        if not self.light:
            self.daily_band.append(d[idx][:, torch.as_tensor(self.band, device=d.device)].half().cpu().numpy())
        self.daily_eq.append(p[torch.as_tensor(self.eq, device=d.device)].mean(0).float().cpu().numpy())
        return d


def _tc_candidates(ps, u7, v7, t3, lat, lon):
    """Candidate tropical cyclones on one 6-h field (torch, (H, W)): local PS minimum within ~4.5 deg, PS rising
    >= 200 Pa within ~6 deg (closed contour), warm core (T_3 within 2 deg exceeding its 6 deg box mean by
    >= 0.5 K), |lat| <= 40. Returns rows (lat, lon, ps_min Pa, max level-7 wind within 4 deg m/s)."""
    def pool(x, k, mode):
        x = x[None, None]
        x = torch.cat([x[..., -(k // 2):], x, x[..., :k // 2]], -1)
        x = F.pad(x, (0, 0, k // 2, k // 2), mode="replicate")
        return (F.max_pool2d(x, k, 1) if mode == "max" else F.avg_pool2d(x, k, 1))[0, 0]
    pmin = -pool(-ps, 9, "max")
    pmax = pool(ps, 13, "max")
    tmax = pool(t3, 5, "max")
    tmean = pool(t3, 13, "avg")
    wmax = pool(torch.sqrt(u7 ** 2 + v7 ** 2), 9, "max")
    lt = torch.as_tensor(np.abs(lat)[:, None] <= 40, device=ps.device)
    cand = (ps <= pmin) & (pmax - ps >= 200) & (tmax - tmean >= 0.5) & lt
    ii, jj = torch.nonzero(cand, as_tuple=True)
    if len(ii) == 0:
        return []
    return np.stack([lat[ii.cpu().numpy()], lon[jj.cpu().numpy()], ps[ii, jj].cpu().numpy(), wmax[ii, jj].cpu().numpy()], 1).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--years", default="2000-2015")
    p.add_argument("--repeat", type=int, default=None, help="repeat this year's forcing (stability run)")
    p.add_argument("--n-years", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--damp-small-top", type=float, default=0.0)
    p.add_argument("--damp-levels", type=int, default=2, help="--damp-small-top acts on levels below this (8 = all)")
    p.add_argument("--jitter", default="cycle16", help="patch jitter mode: cycle16, cycle16d, lon, random")
    p.add_argument("--seam-shapiro", type=int, default=1, help="1-2-1 latitude passes in the seam filter")
    p.add_argument("--filter-first", action="store_true", help="seam filter before the correctors")
    p.add_argument("--no-inference-recipe", action="store_true", help="ignore the checkpoint's inference recipe")
    p.add_argument("--unaccounted-heating", type=float, default=None,
                   help="override the checkpoint's energy-corrector unaccounted heating (W/m2)")
    p.add_argument("--state-diss", type=float, default=0.0,
                   help="eps of the 8th-order meridional state dissipation (filters.StateDissipation), before the correctors")
    p.add_argument("--state-diss-vars", default="T,U,V,specific_total_water", help="atmospheric variables it acts on")
    p.add_argument("--truth", action="store_true", help="also accumulate E3SM over the same years")
    p.add_argument("--light", action="store_true", help="skip monthly maps and daily tropical bands (stability runs)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    meta = json.loads((Path(DATA) / "meta.json").read_text())
    lat, lon = np.asarray(meta["lat"]), np.asarray(meta["lon"])
    em, ck = Emulator.load(resolve_checkpoint(a.ckpt), Stats(DATA), lat, map_location=dev)
    em = em.to(dev).eval()
    attach(em, ck, meta)
    inf = ck.get("inference") or {}
    if inf.get("state_diss") and not a.state_diss and not a.no_inference_recipe:  # a release's recipe (v10)
        a.state_diss, a.filter_first = float(inf["state_diss"]), bool(inf.get("filter_first", True))
        print("inference recipe from the checkpoint:", inf, flush=True)
    if a.unaccounted_heating is not None:
        import dataclasses
        em.corrector.cfg = dataclasses.replace(em.corrector.cfg, unaccounted_heating=a.unaccounted_heating)
        print("unaccounted heating", em.corrector.cfg.unaccounted_heating, "W/m2", flush=True)
    dnames = diag_names_of(ck)
    names = PROG_NAMES + dnames
    all_names = meta["names"]
    tidx = [all_names.index(n) for n in names]
    if a.jitter not in ("cycle16", "cycle16d", "lon", "random"):
        raise SystemExit(f"--jitter: unknown mode {a.jitter}")
    sdiss = None
    if a.state_diss:
        vs = [v.strip() for v in a.state_diss_vars.replace("+", ",").split(",") if v.strip()]
        known = {"T", "U", "V", "specific_total_water"}
        if not vs or set(vs) - known:
            raise SystemExit(f"--state-diss-vars: unknown or empty {vs}; choose from {sorted(known)}")
        ch = [i for i, nme in enumerate(PROG_NAMES) if "_" in nme and nme.rsplit("_", 1)[1].isdigit() and nme.rsplit("_", 1)[0] in vs]
        sdiss = StateDissipation(lat, ch, a.state_diss).to(dev)
        print("state dissipation eps", a.state_diss, "on", len(ch), "channels", flush=True)
    step = Stepper(em, dev, SeamFilter(lat, len(lon), 60.0, a.seam_shapiro).to(dev), PatchJitter(em.cfg.patch, a.jitter, seed=a.seed),
                   smooth_first=a.filter_first, state_filter=sdiss)
    small = None
    if a.damp_small_top:
        small = SeamFilter(lat, len(lon), 30.0, 2).to(dev)
        fr = torch.zeros(N_PROG, device=dev)
        for i, nme in enumerate(PROG_NAMES):
            if "_" in nme and nme.rsplit("_", 1)[1].isdigit() and int(nme.rsplit("_", 1)[1]) < a.damp_levels:
                fr[i] = a.damp_small_top
        fr = fr[None, :, None, None]
    sht = RealSHT(lat, len(lon)).to(dev)
    arr0 = np.load(Path(DATA) / f"{2010}.npy", mmap_mode="r")
    landfrac, ocnfrac = arr0[0][all_names.index("LANDFRAC")], arr0[0][all_names.index("OCNFRAC")]
    src = {"emu": Acc(names, lat, lon, landfrac, ocnfrac, dev)}
    if a.truth:
        src["e3sm"] = Acc(names, lat, lon, landfrac, ocnfrac, dev)
    ip, iflut, isw = names.index("surface_precipitation_rate"), names.index("FLUT"), names.index("top_of_atmos_upward_shortwave_flux")
    isol, iphis = all_names.index("SOLIN"), all_names.index("PHIS")
    sfc = {n: names.index(n) for n in ("FSDS", "surface_upward_shortwave_flux", "FLDS", "surface_upward_longwave_flux", "LHFLX", "SHFLX")}
    for A in src.values():
        A.light = a.light
    if a.repeat is not None:
        years = [a.repeat] * a.n_years
    else:
        y0, y1 = (int(x) for x in a.years.split("-"))
        years = list(range(y0, y1 + 1))
    state, last_forcing, prev_e = None, None, {}
    t0, k = time.time(), 0
    phis = None
    blow = None
    for yi, y in enumerate(years):
        arr = np.load(Path(DATA) / f"{y}.npy", mmap_mode="r")
        rows = list(range(arr.shape[0]))
        day_in_month, month = 0, 0
        for r in rows:
            truth = _to(dev, arr[r][None, :N_ALL])
            if phis is None:
                phis = truth[:, iphis]
            if state is None:
                state = truth[:, :N_PROG].clone()
                prev_e = {s: None for s in src}
                continue
            forcing = last_forcing if r == 0 else _to(dev, arr[r - 1][None, N_PROG:N_ALL])
            prev = state
            state = step(state, forcing, truth[:, N_PROG:N_ALL])
            if small is not None:
                inc = state - prev
                low = small(inc)
                state = prev + low + (1 - fr) * (inc - low)
            state = _prescribe(state, truth)
            if not torch.isfinite(state).all():
                blow = {"year": y, "row": r}
                break
            k += 1
            sol = truth[0, isol]
            fields = {"emu": torch.cat([state[0], step.diag[0]], 0)}
            if "e3sm" in src:
                fields["e3sm"] = _to(dev, arr[r][tidx])
            for s, f in fields.items():
                A = src[s]
                A.add(f)
                # energy budget (global means): total energy path and net energy flux into the atmosphere
                e_path = em.corrector.gmean(em.corrector.total_energy_path(f[None, :N_PROG].double(), phis.double()))[0]
                toa = sol - f[isw] - f[iflut]
                sfc_rad = f[sfc["FSDS"]] - f[sfc["surface_upward_shortwave_flux"]] + f[sfc["FLDS"]] - f[sfc["surface_upward_longwave_flux"]]
                fnet = ((toa - sfc_rad + f[sfc["LHFLX"]] + f[sfc["SHFLX"]]).double() * A.w).sum()
                A.energy.append([float(e_path), float(fnet), float((toa.double() * A.w).sum())])
                zu = f[PROG_NAMES.index("U_0")].mean(-1)
                A.vortex.append([float(zu[np.argmin(np.abs(lat - 60))]), float(zu[np.argmin(np.abs(lat + 60))])])
                tc = _tc_candidates(f[PROG_NAMES.index("PS")], f[PROG_NAMES.index("U_7")], f[PROG_NAMES.index("V_7")],
                                    f[PROG_NAMES.index("T_3")], lat, lon)
                A.tc.extend([[k] + c for c in tc])
                # monthly accumulation incl. net TOA
                A.mon_sum[:-1] += f.double(); A.mon_sum[-1] += toa.double(); A.mon_n += 1
            if (r % 4) == 3 or r == rows[-1] and (r % 4) == 3:
                for s in src:
                    src[s].end_day(sht, ip)
                day_in_month += 1
                if day_in_month == MONTH_DAYS[month]:
                    for s in src:
                        A = src[s]
                        if not a.light:
                            A.monthly.append((A.mon_sum / max(A.mon_n, 1)).float().cpu().numpy())
                        A.mon_sum.zero_(); A.mon_n = 0
                    day_in_month, month = 0, month + 1
        last_forcing = _to(dev, arr[-1][None, N_PROG:N_ALL])
        if blow:
            break
        g = src["emu"].gm[-1]
        print(f"year {yi + 1}/{len(years)} ({y}) done, {k} steps, {(time.time() - t0) / max(k, 1):.3f} s/step; "
              f"T_0 {g[PROG_NAMES.index('T_0')]:.1f} T_7 {g[PROG_NAMES.index('T_7')]:.1f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s, A in src.items():
        np.savez(out / f"{s}.npz", monthly=np.array(A.monthly), names=np.array(names + ["net_TOA_down"]),
                 daily_band=np.array(A.daily_band), band_fields=np.array(BANDF), band_lat=lat[A.band],
                 daily_eq_precip=np.array(A.daily_eq), lat=lat, lon=lon,
                 hist_edges=EDGES, **{f"hist_{kk}": v for kk, v in A.hist.items()},
                 spectrum=(A.spec_sum / max(A.spec_n, 1)).cpu().numpy(), gm=np.array(A.gm), gm_names=np.array(names),
                 energy=np.array(A.energy), vortex=np.array(A.vortex), tc=np.array(A.tc) if A.tc else np.zeros((0, 5)),
                 years=np.array(years), blow=json.dumps(blow))
    print("wrote", out, "blow-up:", blow, flush=True)


if __name__ == "__main__":
    main()
