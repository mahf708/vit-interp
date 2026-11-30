"""The 'deeper, not bigger' v10 study on the site: figures and the section HTML, from the outputs of
scripts/propagator.py (wave propagation against E3SM on never-used years) and scripts/tangent.py (the instability as an
operator), with the pre-registered predictions (docs/v10_deep_preregistration.md) and their outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/v10-deep")
RUNS = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs")


def _j(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def fig_propagation(out: Path) -> bool:
    p10, p8 = _j(D / "propagator" / "propagator-v10.json"), _j(D / "propagator" / "propagator-v8.json")
    if not p10:
        return False
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
    S = np.array(p10["s"])
    for ax, key, title in ((axs[0], "45_L3", "45°N"), (axs[1], "-45_L3", "45°S")):
        ys = list(p10["years"])
        g = lambda d, f: np.array([d["years"][y][key][f] for y in ys])  # noqa: E731
        dop = g(p10, "doppler")
        e = g(p10, "e3sm_omega") - dop
        ax.fill_between(S, e.mean(0) - 2 * e.std(0), e.mean(0) + 2 * e.std(0), color="#111", alpha=0.15, lw=0)
        ax.plot(S, e.mean(0), "-", color="#111", lw=2.2, label="E3SM (6 never-used years, ±2 sd)")
        ax.plot(S, (g(p10, "emu_omega") - dop).mean(0), "o", color="#8e44ad", ms=5, label="v10, one step from E3SM states")
        if p8:
            ax.plot(S, (g(p8, "emu_omega") - dop).mean(0), "x", color="#2a78d6", ms=5, label="v8")
        ax.plot(S, (g(p10, "law_omega") - dop).mean(0), "--", color="#c0392b", lw=1.6, label="Rossby–Haurwitz law (as configured)")
        if key == "45_L3":
            r = (_j(RUNS / "v9-fix" / "explore-final" / "rossby_phi45.json") or {}).get("measure", {}).get("rows", [])
            if r:
                ax.plot([x["alpha"] for x in r], [x["model"] for x in r], "s", mfc="none", color="#e67e22", ms=6,
                        label="v10, LAWFUL planted wave (2010)")
        ax.axhline(0, color="#999", lw=0.7)
        ax.set_xlabel("zonal wavenumber s"); ax.set_ylabel("intrinsic frequency (rad/day)")
        ax.set_title(f"V at level 3, {title}: frequency relative to the flow", fontsize=9.5)
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    # error panel: |omega_emu - omega_e3sm| over all bands, both models
    keys = [k for k in p10["years"][next(iter(p10["years"]))]]
    for d, c, lab in ((p10, "#8e44ad", "v10"), (p8, "#2a78d6", "v8")):
        if not d:
            continue
        errs = [np.mean([np.abs(np.array(d["years"][y][k]["emu_omega"]) - np.array(d["years"][y][k]["e3sm_omega"]))
                         for y in d["years"]], 0) for k in keys]
        axs[2].plot(S, np.mean(errs, 0), "-o", color=c, ms=3, label=f"{lab}: |error| of the phase rate")
    sd = [np.std([d_["e3sm_omega"] for d_ in (p10["years"][y][k] for y in p10["years"])], 0) for k in keys]
    axs[2].plot(S, np.mean(sd, 0), "--", color="#111", label="E3SM's own year-to-year sd")
    axs[2].set_xlabel("zonal wavenumber s"); axs[2].set_ylabel("rad/day")
    axs[2].set_title("emulator vs E3SM, 4 latitudes × 4 levels", fontsize=9.5); axs[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(out / "deep_propagation.png", dpi=130); plt.close(fig)
    return True


def fig_operator(out: Path) -> bool:
    T = D / "tangent"
    base = _j(T / "power-v10-eps0-s0.json")
    if not base:
        return False
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1.1]})
    series = [("power-v10-eps0-s0", "v10 network, no dissipation", "#8e44ad", "-"),
              ("power-v10-eps0-s0-cont", None, "#8e44ad", "-"),
              ("power-v8-eps0-s0", "v8", "#2a78d6", "-"), ("power-v10net-eps0-s0", "v10-net (ripple-loss fine-tune)", "#1baf7a", "-"),
              ("power-v10-eps0.0005-s0", "eps 0.0005", "#c39bd3", "--"), ("power-v10-eps0.001-s0", "eps 0.001", "#a569bd", "--"),
              ("power-v10-eps0.02-s0", "eps 0.02 (v10 as released: -64, below the axis)", "#4a235a", "--"),
              ("power-v10-eps0-s0-clampL0MLP", "clamp L0 MLP", "#e67e22", ":"), ("power-v10-eps0-s0-clampL1MLP", "clamp L1 MLP", "#d35400", ":"),
              ("power-v10-eps0-s0-clampL6H1", "clamp L6H1", "#c0392b", ":"),
              ("power-v10-eps0-s0-clampL3H0+L5H2", "clamp 2 random heads", "#999", ":")]
    for tag, lab, c, ls in series:
        d = _j(T / f"{tag}.json")
        if not d:
            continue
        l = np.array(d["log_growth_per_cycle"]) / d["cycle"] * 1e4
        x0 = 300 if tag.endswith("-cont") else 0
        axs[0].plot(np.arange(1, len(l) + 1) + x0, l, ls, color=c, lw=1.3, label=lab)
    axs[0].axhline(3.7, color="#111", lw=0.9, ls="-.", label="free-run growth (v9-fix)")
    axs[0].axhline(0, color="#999", lw=0.7)
    axs[0].set_ylim(-8, 6); axs[0].set_xlabel("power-iteration cycle (16 steps each)")
    axs[0].set_ylabel("growth per step (×10⁻⁴)"); axs[0].set_title("leading ripple-band mode of the closed-loop step", fontsize=9.5)
    axs[0].legend(frameon=False, fontsize=6.6, ncol=2, loc="lower right")
    v = T / "vec-power-v10-eps0-s0-cont.npy"
    if v.exists():
        u = np.load(v)  # (32 = T,U,V,q x 8 levels, rows 60S-60N, 360)
        lat = np.linspace(-59.5, 59.5, u.shape[1])
        V = u[16:24]
        k = int(np.argmax((V ** 2).sum((1, 2))))
        m = np.abs(V[k]).max()
        axs[1].pcolormesh(np.arange(360) + 0.5, lat, V[k], cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
        axs[1].set_title(f"the mode: V at level {k} (900 cycles)", fontsize=9.5)
        axs[1].set_xlabel("longitude"); axs[1].set_ylabel("latitude")
        sub = V[k][(lat > 20) & (lat < 45)][:, 120:200]
        axs[2].pcolormesh(np.arange(120, 200) + 0.5, lat[(lat > 20) & (lat < 45)], sub, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
        axs[2].set_title("zoom 20–45°N, 120–200°E: a stationary 2.8-row wave train", fontsize=9.5)
        axs[2].set_xlabel("longitude")
    fig.tight_layout(); fig.savefig(out / "deep_operator.png", dpi=130); plt.close(fig)
    return True


def fig_localize(out: Path):
    d = _j(D / "localize" / "wave_localize-v10.json")
    if not d:
        return None
    V = d["variants"]
    comps = [c for c in V if c != "intact"]
    de = np.array([V[c]["d_err"] for c in comps]); dr = np.array([V[c]["d_rmse_rel"] for c in comps]) * 100
    kind = ["MLP" if c.endswith("MLP") else ("vertical head" if int(c.split("H")[1]) >= 4 else "horizontal head") for c in comps]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, c in (("horizontal head", "#2a78d6"), ("vertical head", "#1baf7a"), ("MLP", "#e67e22")):
        m = np.array([x == k for x in kind])
        ax.scatter(dr[m], de[m], s=24, color=c, label=k)
    fit = np.polyfit(dr, de, 1)
    xx = np.linspace(0, dr.max(), 10)
    ax.plot(xx, np.polyval(fit, xx), "--", color="#888", lw=1)
    res = de - np.polyval(fit, dr)
    for i in np.argsort(-np.abs(res))[:7]:
        ax.annotate(comps[i], (dr[i], de[i]), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("one-step V_3 error increase when resample-ablated (%)")
    ax.set_ylabel("increase of the phase-rate error vs E3SM (rad/day)")
    ax.set_title(f"which components carry wave propagation? r = {np.corrcoef(de, dr)[0, 1]:.2f}", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "deep_localize.png", dpi=130); plt.close(fig)
    return {"r": float(np.corrcoef(de, dr)[0, 1]), "n_pairs": d["n_pairs"], "intact": V["intact"],
            "top": [(comps[i], float(res[i] / res.std())) for i in np.argsort(-res)[:6]]}


def deep_section(out: Path, table, img) -> str:
    a = fig_propagation(out)
    b = fig_operator(out)
    if not (a or b):
        return ""
    rows = [
        ["PA1", "E3SM's natural waves (never-used 1955–1975) depart from the configured Rossby law by > 2×",
         "<b>pass</b>: E3SM's intrinsic frequency is 2.5–3.2× the law's at 45°N (2–4× elsewhere; not a uniform factor at level 5)"],
        ["PA2", "v10's one-step propagator matches E3SM's (phase within 20%, amplitude 0.9–1.1)",
         "<b>pass</b>: within 0.006–0.012 rad/day (1–2.5%), far inside E3SM's year-to-year spread; amplitude 0.990–1.007"],
        ["PA3", "the LAWFUL planted wave's frequency is biased relative to natural waves",
         "<b>pass</b>: planted −2.0 rad/day vs natural −1.1 to −1.4 at s = 3–5; the planted wave mostly measures adjustment"],
        ["P1", "the closed-loop step's leading ripple-band mode grows at 1.9–7.4×10⁻⁴ per step, period 2.7–2.9 rows, V-led",
         "<b>pass</b>: +4.5×10⁻⁴ per step (free runs 3.7×10⁻⁴), period 2.82 rows, zonal wavenumber 22, 99% V"],
        ["P2", "with eps 0.02 the mode decays by ≥ 5×10⁻³ per step", "<b>pass</b>: −6.4×10⁻³ per step"],
        ["P3", "minimum stabilizing eps ≈ 9×10⁻⁴; eps 0.0005 grows, 0.001 near neutral",
         "<b>pass</b>: 0.0005 grows (+0.51/yr), 0.001 near neutral (+0.12/yr); operator slope 0.39 per unit eps (predicted 0.42)"],
        ["P4", "v10-net's mode still grows, ~0.65× v10's, with more T",
         "<b>pass</b> (matched cycles): 0.45×, T share 0.17 vs 0.13; v8 > v10 > v10-net as in free runs"],
        ["P5", "clamping the L0 or L1 MLP removes > half the growth; random heads < a quarter",
         "<b>pass</b>: L0 MLP −99%, L1 MLP −83%, random heads 0%; and L6H1 is a damper (clamped: +93%)"],
    ]
    return ("<h2 id='deep'>Deeper: is v10 right for the right reasons?</h2>"
            "<p>A different kind of study from the inventories above, asked for as \"deeper, not bigger\" and designed with "
            "three AI reviewers (Fable 5.2, GPT-6.2, Gemini 4): instead of rerunning v8's analyses on v10, use E3SM itself "
            "and never-used data as the referee, treat the instability as an operator rather than a probe, and write every "
            "prediction down before testing it. The predictions were committed first "
            "(<code>docs/v10_deep_preregistration.md</code>, with the task in <code>docs/v10_deep_task.md</code>); "
            "all eight passed.</p>"
            + table(["", "pre-registered prediction", "outcome"], rows)
            + "<h3>Wave propagation: E3SM, not the textbook law, is the referee</h3>"
              "<p>For every 6-hourly pair of E3SM states in six years no model was trained or tuned on (1955, 1960, 1963 with "
              "the Agung eruption, 1965, 1970, 1975: 8,754 pairs), the complex amplitude of each zonal wavenumber of V in a "
              "latitude band (exege's projection) at t + 6 h is regressed on its value at t: E3SM's own propagator. The "
              "emulator's is the same regression on its one-step prediction from the same E3SM state "
              "(<code>scripts/propagator.py</code>). v10 propagates E3SM's waves almost exactly, to 1–2.5% in frequency. "
              "The Rossby–Haurwitz law that LAWFUL measures against, as configured (steering by the level's own band-mean "
              "wind, the band's l²), underestimates E3SM's westward intrinsic propagation by 2–4×, and LAWFUL's planted "
              "three-level wave is unbalanced and mostly adjusts: its apparent frequency is biased by ~50% against the natural "
              "waves of the same model. The Rossby-law results elsewhere on this site measure the response to that plant; "
              "the emulator's actual wave dynamics are right.</p>" + img("deep_propagation.png", "wave propagation vs E3SM")
            + "<h3>The instability as an operator</h3>"
              "<p>The exact tangent-linear map of the whole inference step (network with noise at zero, the jitter offset of "
              "each step, correctors, seam filter and optionally the state dissipation; forward-mode autodiff through the "
              "math attention kernel), composed over the 16-step jitter cycle and restricted to the ripple band, iterated "
              "until its leading mode emerges (<code>scripts/tangent.py</code>; Arnoldi cannot separate the many near-neutral "
              "modes of the band, power iteration can). With no dissipation the mode grows at +4.5×10⁻⁴ per step and is the "
              "free-run ripple itself: V, a 2.8-row period, zonal wavenumber ~22, stationary. The dissipation lowers its growth "
              "by 0.39 per unit eps, so eps ≈ 0.0008 is the threshold and the released 0.02 decays it 15× faster than the "
              "network grows it. Clamping a component's response inside the tangent map is the causal test: the first two "
              "MLPs carry the growth, two random heads carry none, and head L6H1 actively damps it. The training-time ripple "
              "loss (v10-net) halves the growth and shifts energy toward T but does not remove the mode.</p>"
            + img("deep_operator.png", "the instability as an operator")
            + _loc_html(out, img)
            + "<p><b>What this does not show.</b> The tangent map is taken about E3SM's own states for 4 days of January 2010; "
              "free runs drift away from those states, so the agreement with the free-run growth rate (within 25%) is "
              "partly fortunate. The E3SM twin experiment, running EAMv3 itself from the same planted wave, is prepared "
              "(<code>scripts/e3sm_twin.py</code>, <code>docs/e3sm_twin_experiment.md</code>: ±perturbed initial "
              "conditions and a ready-to-run recipe) but needs a Chrysalis session, which this agent cannot open (Duo MFA). "
              "And one training seed: replication on an independently trained 3D model is still to do.</p>")


def _loc_html(out, img):
    L = fig_localize(out)
    if not L:
        return ""
    top = ", ".join(f"{c} ({z:+.1f} sd)" for c, z in L["top"][:6])
    return ("<h3>Which components carry wave propagation? Not a sparse circuit</h3>"
            f"<p>Each of the 56 components (48 heads, 8 MLPs) resample-ablated in turn (its output replaced by its output on "
            f"another state, which keeps activations on-distribution), and the propagator re-measured on {L['n_pairs']} "
            "held-out pairs from 1965 and 1975 (<code>scripts/wave_localize.py</code>). The damage to wave propagation "
            f"tracks the damage to the step as a whole (correlation {L['r']:.2f} across components): the emulator's correct "
            "wave dynamics are a distributed property of the network, not a localizable circuit. Above that trend the "
            f"most wave-specific components are {top}; the layer-0 MLP and head L6H1 are the same components that drive and "
            "damp the ripple, consistent with the ripple being a side effect of the machinery that propagates resolved waves. "
            "The block-6 vertical heads (L6H4, L6H5) barely affect the step's skill yet shift the phase.</p>"
            + img("deep_localize.png", "wave-propagation localization"))
