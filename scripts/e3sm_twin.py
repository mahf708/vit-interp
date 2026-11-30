"""The E3SM twin of the emulator's planted-wave experiments: write +/- perturbed EAMv3 initial conditions.

The perturbation is exactly exege's barotropic Rossby plant (exege/laws/waves.py, Rossby.perturbation): streamfunction
psi = A G(lat) cos(s lon), u = -(A/a) G'(lat) cos(s lon), v = -(A s / (a cos lat)) G sin(s lon), plus the geostrophic
surface pressure rho_s 2 Omega sin(lat) psi; G a Gaussian band (phi0, sigma 10 deg). It is added to U and V on every
EAM level whose mid-pressure lies in the emulator's levels 2-4 (139-590 hPa), on the dynamics (GLL, ncol_d) grid,
and to PS. Two files, +plant and -plant; the paired difference of the two E3SM runs isolates E3SM's linear response,
which is what scripts/emergent.py and LAWFUL measure for the emulator.

    python scripts/e3sm_twin.py --src .../eam.i.1943-01-01-00000.nc --out DIR --s 6 --phi0 45 --amp 5
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import netCDF4
import numpy as np

A_EARTH, OMEGA = 6.371229e6, 7.292e-5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--s", type=int, default=6)
    p.add_argument("--phi0", type=float, default=45.0)
    p.add_argument("--sigma", type=float, default=10.0)
    p.add_argument("--amp", type=float, default=5.0, help="peak meridional wind, m/s")
    p.add_argument("--pmin", type=float, default=139.1e2)
    p.add_argument("--pmax", type=float, default=590.0e2)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sign, tag in ((1.0, "plus"), (-1.0, "minus")):
        dst = out / f"{Path(a.src).stem}.{tag}_s{a.s}_phi{a.phi0:g}_amp{a.amp:g}.nc"
        shutil.copy(a.src, dst)
        with netCDF4.Dataset(dst, "r+") as d:
            lat, lon = np.asarray(d["lat_d"][:], float), np.asarray(d["lon_d"][:], float)
            G = np.exp(-(((lat - a.phi0) / a.sigma) ** 2))
            dG = G * (-2 * (lat - a.phi0) / a.sigma ** 2) * (180 / np.pi)
            A = a.amp * A_EARTH * np.cos(np.deg2rad(a.phi0)) / a.s
            lam, phi = np.deg2rad(lon), np.deg2rad(lat)
            u = -(A / A_EARTH) * dG * np.cos(a.s * lam)
            v = -(A * a.s / (A_EARTH * np.cos(phi))) * G * np.sin(a.s * lam)
            psi = A * G * np.cos(a.s * lam)
            ps = np.asarray(d["PS"][0], float)
            hyam, hybm = np.asarray(d["hyam"][:], float), np.asarray(d["hybm"][:], float)
            P0 = float(d["P0"][...]) if "P0" in d.variables else 1e5
            pm = hyam[:, None] * P0 + hybm[:, None] * ps[None, :]  # (lev, ncol_d)
            mask = (pm >= a.pmin) & (pm <= a.pmax)
            U, V = d["U"], d["V"]
            U[0] = np.asarray(U[0], float) + sign * mask * u[None, :]
            V[0] = np.asarray(V[0], float) + sign * mask * v[None, :]
            d["PS"][0] = ps + sign * 1.2 * 2 * OMEGA * np.sin(phi) * psi
            d.setncattr("vit_interp_twin", f"{tag} exege Rossby plant s={a.s} phi0={a.phi0} sigma={a.sigma} amp={a.amp} m/s "
                                           f"on levels with {a.pmin / 100:.0f}-{a.pmax / 100:.0f} hPa, and PS")
            print(tag, dst, "levels planted per column (median):", int(np.median(mask.sum(0))))


if __name__ == "__main__":
    main()
