import numpy as np
import torch

from vit_interp.data import N_PROG, PROG_NAMES
from vit_interp.filters import StateDissipation, inference_state_filter

LAT = np.linspace(-89.5, 89.5, 180)


def test_response_matches_theory():
    for per in (2.0, 2.8, 4.0, 6.0):
        y = np.arange(180)
        x = torch.tensor(np.cos(2 * np.pi * y / per))[None, None, :, None].repeat(1, 1, 1, 8).float()
        out = StateDissipation(LAT, [0], 0.1)(x)
        r = float((out[0, 0, 40:140, 0] * x[0, 0, 40:140, 0]).sum() / (x[0, 0, 40:140, 0] ** 2).sum())
        assert abs(r - (1 - 0.1 * np.sin(np.pi / per) ** 8)) < 1e-4


def test_keeps_area_weighted_means_and_other_channels():
    x = torch.randn(2, 3, 180, 36)
    out = StateDissipation(LAT, [0, 2], 0.5)(x)
    w = torch.tensor(np.cos(np.deg2rad(LAT)), dtype=torch.float32)[:, None]
    gm = lambda a: (a * w).sum((-2, -1)) / (w.sum() * a.shape[-1])  # noqa: E731
    assert torch.allclose(gm(out), gm(x), atol=1e-5)
    assert torch.equal(out[:, 1], x[:, 1])


def test_inference_recipe():
    assert inference_state_filter({}, LAT) is None
    f = inference_state_filter({"state_diss": 0.02, "filter_first": True}, LAT)
    names = [PROG_NAMES[i] for i in f.idx.tolist()]
    assert len(names) == 32 and "PS" not in names and "TS" not in names and f.eps == 0.02
    assert max(f.idx.tolist()) < N_PROG
