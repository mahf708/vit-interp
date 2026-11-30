"""'Inside v10': the interpretability studies of v8 rerun on v10's network (the v9-fix weights), side by side.

v10 is v8 continued for one epoch (raw-bias penalty, area-weighted CRPS) and run with a state dissipation. These
tables ask what the fine-tune changed inside: are v8's heads still the same heads, does the Rossby law still live
in the same components, are the circuits the same edges, and is the emergent physics intact? Every number is read
from the JSON the studies write (scripts/explore.pbs, scripts/v8_lab.py --ckpt v10, scripts/emergent.py --ckpt v10).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RUNS = Path("/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs")
DIRS = {"v8": RUNS / "f3d-rope", "v10": RUNS / "v9-fix"}
EMERGE = RUNS / "f3d-rope" / "lab" / "emergent"


def _j(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _both(rel: str):
    return {m: _j(d / rel) for m, d in DIRS.items()}


def _f(x, fmt="{:.2f}"):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt.format(x)


def _heads_kept(table):
    """Correlation across heads of the attention atlas (v8 vs v10) and of the vertical heads' reading patterns."""
    at = _both("lab/atlas.json")
    vr = _both("lab/vertical_reading.json")
    out = {}
    if at["v8"] and at["v10"]:
        key = lambda r: (r["layer"], r["head"], r.get("band"))  # noqa: E731
        a8, a10 = {key(r): r for r in at["v8"]}, {key(r): r for r in at["v10"]}
        ks = sorted(set(a8) & set(a10))
        for m in ("dist", "entropy", "dx", "dy", "self"):
            x = np.array([a8[k][m] for k in ks], float); y = np.array([a10[k][m] for k in ks], float)
            ok = np.isfinite(x) & np.isfinite(y)
            out[m] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 3 else None
        out["n"] = len(ks)
    if vr["v8"] and vr["v10"]:
        key = lambda r: (r["layer"], r["head"], r["columns"])  # noqa: E731
        b8, b10 = {key(r): r for r in vr["v8"]}, {key(r): r for r in vr["v10"]}
        cs = [float(np.corrcoef(np.ravel(b8[k]["pattern"]), np.ravel(b10[k]["pattern"]))[0, 1]) for k in sorted(set(b8) & set(b10))]
        out["vertical_pattern_corr_median"] = float(np.median(cs)) if cs else None
        out["vertical_pattern_corr_min"] = float(np.min(cs)) if cs else None
        sw8 = [b8[k]["surface_weight"] for k in sorted(set(b8) & set(b10))]
        sw10 = [b10[k]["surface_weight"] for k in sorted(set(b8) & set(b10))]
        out["surface_weight"] = (float(np.mean(sw8)), float(np.mean(sw10)))
    return out


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def inside_v10_section(out: Path, table, img) -> str:
    """table(header, rows) and img(src, alt) are the site's helpers."""
    have = any((DIRS["v10"] / p).exists() for p in ("explore-final", "lab/atlas.json", "lab/transmission.json"))
    if not have:
        return ""
    parts = ["<h2 id='inside-v10'>Inside v10: what the fine-tune changed</h2>"
             "<p>v10's network is v8 continued for one epoch with a penalty on its hidden raw cold bias (and run with a "
             "state dissipation, which never enters a single step's hooks). The studies that took v8 apart, rerun on v10 "
             "with identical settings (<code>scripts/explore.pbs</code>, <code>scripts/v8_lab.py --ckpt v10</code>, "
             "<code>scripts/emergent.py --ckpt v10</code>): did the fine-tune keep v8's heads, its Rossby-law circuit and "
             "its edge circuits, and its emergent physics? The mechanism of the ripple that v10's dissipation removes is on "
             "the <a href='evaluation.html#stability'>evaluation page</a>.</p>"]
    # 1. the same heads?
    hk = _heads_kept(table)
    if hk:
        rows = [[m, _f(hk.get(m), "{:.3f}")] for m in ("dist", "entropy", "dx", "dy", "self") if m in hk]
        if "vertical_pattern_corr_median" in hk:
            rows.append(["vertical heads' level-reading pattern (median / lowest over 64 head×column types)",
                         f"{_f(hk['vertical_pattern_corr_median'])} / {_f(hk['vertical_pattern_corr_min'])}"])
            rows.append(["vertical heads' mean weight on the surface token, v8 → v10",
                         f"{hk['surface_weight'][0]:.3f} → {hk['surface_weight'][1]:.3f}"])
        parts.append("<h3>Are they still the same heads?</h3><p>The head atlas (each head's mean attention distance, "
                     "direction, entropy and self-attention, per latitude band) correlated head by head between v8 and v10, "
                     f"over {hk.get('n', 0)} head×band entries; and the vertical heads' reading pattern over the 9 levels:</p>"
                     + table(["atlas property", "correlation v8 vs v10"], rows))
    wd = _j(DIRS["v10"] / "lab" / "weight_diff.json")
    if wd:
        mk = wd["median_by_kind"]
        top = sorted(wd["rows"], key=lambda r: -r["rel"])[:5]
        parts.append("<h3>Where the fine-tune moved the weights</h3><p>Relative weight change v8 → v10 per component "
                     "(<code>scripts/weight_diff.py</code>; each head's Q, K, V and O slices together). Medians: "
                     + ", ".join(f"{k} {100 * v:.1f}%" for k, v in mk.items())
                     + ". The largest: " + ", ".join(f"{r['component']} {100 * r['rel']:.1f}%" for r in top)
                     + ". The change is small and spread over every component, slightly larger in the early horizontal "
                       "heads: the fine-tune nudged the whole network rather than editing one part, and its attention "
                       "patterns, read above, barely moved.</p>" + img("v10_weight_diff.png", "weight change per component"))
    # 2. the Rossby law
    ex = {m: d / "explore-final" for m, d in DIRS.items()}
    rows = []
    for lab, f in (("45°N, eq. 10 score", "rossby_phi45.json"), ("30°N", "rossby_phi30.json"), ("60°N", "rossby_phi60.json"),
                   ("45°S", "rossby_phi-45.json"), ("45°N with Doppler shift", "rossby_doppler_phi45.json"),
                   ("45°N, correlation with U_3 steering", "rossby_corr_phi45_U_3.json"),
                   ("45°N, correlation with U_5 steering", "rossby_corr_phi45_U_5.json")):
        v = [(_j(ex[m] / f) or {}).get("measure", {}).get("M") for m in ("v8", "v10")]
        if any(x is not None for x in v):
            rows.append([lab] + [_f(x, "{:.3g}") for x in v])
    if rows:
        parts.append("<h3>The Rossby law (LAWFUL)</h3><p>How well each model's response to a planted wave follows "
                     "Rossby–Haurwitz dispersion (exege <code>laws rossby</code>, 8 states of 2010; correlation scores: 1 = "
                     "perfect, eq. 10: closer to 0 is better):</p>" + table(["law measurement", "v8", "v10"], rows))
    lg = _both("lab/lawful_groups.json")
    if lg["v8"] and lg["v10"]:
        rows = []
        for hemi in ("45N", "45S"):
            for g in ("horizontal heads", "vertical heads", "MLPs"):
                d8, d10 = lg["v8"][hemi]["groups"].get(g, {}), lg["v10"][hemi]["groups"].get(g, {})
                rows.append([f"{hemi}: {g}", f"{_f(d8.get('d_suf'))} / {_f(d8.get('d_nec'))}",
                             f"{_f(d10.get('d_suf'))} / {_f(d10.get('d_nec'))}"])
        circ = {}
        for m in ("v8", "v10"):
            s = lg[m]["45N"].get("search") or []
            c = next((c for c in s if abs(c["tau"] - 0.5) < 1e-6), s[0] if s else None)
            circ[m] = ", ".join(c["units"]) if c else "–"
        parts.append("<p><b>Where the law lives</b> (LAWFUL deviations with each group of components kept alone "
                     "(sufficiency, d<sub>suf</sub>) or removed (necessity, d<sub>nec</sub>); lower d<sub>suf</sub> = the group "
                     "carries the law by itself, higher d<sub>nec</sub> = the law breaks without it):</p>"
                     + table(["group", "v8: d_suf / d_nec", "v10: d_suf / d_nec"], rows)
                     + f"<p>The LAWFUL circuit found by search at 45°N (τ = 0.5): v8 <i>{circ['v8']}</i>; v10 <i>{circ['v10']}</i>.</p>")
    # 3. edge circuits
    pr = {m: _j(ex[m] / "prune_v3_npac.json") for m in ex}
    ea = {m: _j(ex[m] / "eap_v3_npac.json") for m in ex}
    sc = _both("lab/surface_circuits.json")
    rows = []
    if pr["v8"] and pr["v10"]:
        rows.append(["North Pacific V_3 (Jan 15 vs Jan 20), greedy prune τ 0.02",
                     f"{pr['v8']['n_edges']} edges, recovery {pr['v8']['recovery']:.2f}",
                     f"{pr['v10']['n_edges']} edges, recovery {pr['v10']['recovery']:.2f}",
                     f"{_jaccard(pr['v8']['edges'], pr['v10']['edges']):.2f}"])
    if sc["v8"] and sc["v10"]:
        for reg in sc["v8"]:
            for fld in ("T_7", "T_5", "T_3"):
                a8, a10 = sc["v8"][reg].get(fld), (sc["v10"].get(reg) or {}).get(fld)
                if a8 and a10:
                    rows.append([f"{reg}: +5 K surface → {fld}", f"{a8['n_edges']} edges, recovery {a8['recovery']:.2f}",
                                 f"{a10['n_edges']} edges, recovery {a10['recovery']:.2f}", f"{_jaccard(a8['edges'], a10['edges']):.2f}"])
    if rows:
        top = ""
        if ea["v8"] and ea["v10"]:
            t8 = sorted(ea["v8"]["scores"].items(), key=lambda t: -abs(t[1]))[:6]
            t10 = sorted(ea["v10"]["scores"].items(), key=lambda t: -abs(t[1]))[:6]
            top = ("<p>Strongest edges by attribution (North Pacific V_3): v8 " + ", ".join(f"<code>{k}</code> {v:+.2f}" for k, v in t8)
                   + "; v10 " + ", ".join(f"<code>{k}</code> {v:+.2f}" for k, v in t10) + ".</p>")
        parts.append("<h3>Circuits (Vi-CD)</h3><p>The same circuit questions as for v8: the edges that carry a change of "
                     "inputs to a chosen output (exege <code>circuits prune</code>; recovery = fraction of the output change the "
                     "circuit alone reproduces), and their overlap (Jaccard index of the edge sets):</p>"
                     + table(["circuit", "v8", "v10", "edge overlap"], rows) + top)
    # 4. vertical transmission
    tr = _both("lab/transmission.json")
    if tr["v8"] and tr["v10"]:
        def off(m):
            a = np.array(m, float)
            return float((a.sum() - np.trace(a)) / a.sum())
        rows = [[k, f"{off(tr['v8'][k]):.2f}", f"{off(tr['v10'][k]):.2f}"]
                for k in ("intact", "no vertical heads", "no horizontal heads") if k in tr["v8"] and k in tr["v10"]]
        c = float(np.corrcoef(np.ravel(tr["v8"]["intact"]), np.ravel(tr["v10"]["intact"]))[0, 1])
        parts.append("<h3>What the vertical heads carry between levels</h3><p>A wave planted at one level: the share of the "
                     "V response that lands on <i>other</i> levels (the rest stays at the planted level), intact and with "
                     f"each head kind mean-ablated. The full 8×8 response matrices of v8 and v10 correlate {c:.2f}.</p>"
                     + table(["model state", "v8: share on other levels", "v10"], rows))
    # 5. who writes the bias
    er = _both("lab/error_components.json")
    if er["v8"] and er["v10"]:
        b8, b10 = np.array(er["v8"]["baseline_bias"]) * 4, np.array(er["v10"]["baseline_bias"]) * 4
        rows = [[f"T_{k}", f"{b8[k]:+.3f}", f"{b10[k]:+.3f}"] for k in range(8)]
        top = {}
        for m in ("v8", "v10"):
            comps = sorted(er[m]["components"], key=lambda r: r["top_bias_change"])
            top[m] = ", ".join(f"{r['component']} ({r['top_bias_change'] * 4:+.3f})" for r in comps[:4])
        da = {}
        for c, v in er["v10"].get("t0_direct_attribution", {}).items():
            if c in er["v8"].get("t0_direct_attribution", {}):
                da[c] = (v - er["v8"]["t0_direct_attribution"][c]) * 4
        chg = sorted(da.items(), key=lambda t: -abs(t[1]))[:6]
        chg_txt = ("<p>Which components changed their direct contribution to the raw model-top temperature tendency "
                   "(direct attribution, v10 minus v8, K/day): " + ", ".join(f"<code>{c}</code> {v:+.3f}" for c, v in chg)
                   + ".</p>") if chg else ""
        parts.append("<h3>The raw bias, and who writes it</h3><p>The raw network's mean global temperature tendency error "
                     "per level (K/day, 24 states of 2010, before the correctors): the fine-tune's target.</p>"
                     + table(["level", "v8", "v10"], rows)
                     + f"<p>Components whose mean-ablation most reduces the top-level bias (K/day): v8 {top['v8']}; v10 {top['v10']}.</p>"
                     + chg_txt)
    # 6. emergent physics
    ej = lambda n: _j(EMERGE / f"{n}.json")  # noqa: E731
    rows = []
    g = {m: ej(f"gill-{m}") for m in ("v8", "v10")}
    if g["v8"] and g["v10"]:
        rows.append(["Matsuno–Gill: U_7 east / west of the heating (m/s); upper–lower corr"] +
                    [f"{g[m]['u7_east_mean']:+.2f} / {g[m]['u7_west_mean']:+.2f}; {g[m]['corr_U2_U7']:+.2f}" for m in ("v8", "v10")])
    k = {m: ej(f"kelvin-{m}") for m in ("v8", "v10")}
    if k["v8"] and k["v10"]:
        rows.append(["Kelvin wave phase speed (m/s; anti-Kelvin)"] +
                    [f"{k[m]['variants']['kelvin']['phase_speed_m_s']:+.0f} ({k[m]['variants']['anti']['phase_speed_m_s']:+.1f})" for m in ("v8", "v10")])
    a = {m: ej(f"adjust-{m}") for m in ("v8", "v10")}
    if a["v8"] and a["v10"]:
        def adj(d):
            r = {x["lat"]: x["step1"] for x in d["rows"]}
            return f"kept {r[0]['ps_kept']:.2f} at 0°, {r[45]['ps_kept']:.2f} at 45°N"
        rows.append(["geostrophic adjustment: pressure kept after 6 h", adj(a["v8"]), adj(a["v10"])])
    b = {m: ej(f"baroclinic-{m}") for m in ("v8", "v10")}
    if b["v8"] and b["v10"]:
        def bg(v):
            x = np.sqrt(np.array(v["E"]) / v["E"][0]); i = int(np.argmin(x[:12]))
            return float(np.log(x[-1] / x[i]) / ((len(x) - 1 - i) / 4.0))
        rows.append(["baroclinic growth, west-tilted / east-tilted (per day)"] +
                    [f"{bg(b[m]['variants']['west']):.2f} / {bg(b[m]['variants']['east']):.2f}" for m in ("v8", "v10")])
    h = {m: ej(f"hydrostatic-{m}") for m in ("v8", "v10")}
    if h["v8"] and h["v10"]:
        rows.append(["hydrostatic: correlation / slope against theory"] +
                    [f"{h[m].get('corr_V', float('nan')):.2f} / {h[m].get('slope_V', float('nan')):.2f}" for m in ("v8", "v10")])
    ln = {m: ej(f"lamb-{m}") for m in ("v8", "v10")}
    if ln["v8"] and ln["v10"]:
        rows.append(["Lamb pulse: Pa left at the centre after 6 h (of 200)"] +
                    [f"{ln[m]['steps']['1']['center_Pa']:.0f}" for m in ("v8", "v10")])
    if rows:
        parts.append("<h3>Emergent physics</h3><p>The probes of the <a href='#emergent'>emergent dynamics</a> section, v8 "
                     "against v10:</p>" + table(["probe", "v8", "v10"], rows))
    return "".join(parts)
