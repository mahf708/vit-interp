"""Write a release checkpoint: a trained checkpoint's weights plus an inference recipe, read-only.

    python scripts/make_release.py --src runs/v9-fix/best.pt --name v10 --state-diss 0.02 --filter-first \
        [--unaccounted-heating 0.9] [--note "..."]

The recipe is stored as ck["inference"]; pg.load / pg.rollout, climate_run.py and long_run.py apply it.
"""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path

import torch

RELEASE = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/vit-p4-d384-l8/release")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--state-diss", type=float, default=0.0)
    p.add_argument("--filter-first", action="store_true")
    p.add_argument("--unaccounted-heating", type=float, default=None)
    p.add_argument("--note", default="")
    a = p.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    for k in ("opt", "sched", "raw_net"):  # training state is not needed to run the model
        ck.pop(k, None)
    inf = {"filter_first": bool(a.filter_first)}
    if a.state_diss:
        inf["state_diss"] = a.state_diss
    if a.unaccounted_heating is not None:
        inf["unaccounted_heating"] = a.unaccounted_heating
    if a.note:
        inf["note"] = a.note
    ck["inference"] = inf
    ck["release"] = {"name": a.name, "source": str(a.src)}
    out = RELEASE / f"{a.name}.pt"
    if out.exists():
        os.chmod(out, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    torch.save(ck, out)
    os.chmod(out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only, like the other releases
    print("wrote", out, "inference:", inf)


if __name__ == "__main__":
    main()
