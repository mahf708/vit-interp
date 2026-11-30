"""Where did a fine-tune write its change? Relative weight change ||W_b - W_a|| / ||W_a|| per component (each
attention head's Q, K, V, O slices together; each MLP; each block's norms; embeddings and output layers), between
two checkpoints of the same architecture.

    python scripts/weight_diff.py --a v8 --b v10 --out runs/v9-fix/lab
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vit_interp.data import resolve_checkpoint  # noqa: E402


def rel(a, b):
    a, b = torch.cat([t.flatten().double() for t in a]), torch.cat([t.flatten().double() for t in b])
    return float((b - a).norm() / a.norm())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="v8")
    p.add_argument("--b", default="v10")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    A = torch.load(resolve_checkpoint(args.a), map_location="cpu", weights_only=False)["state_dict"]
    B = torch.load(resolve_checkpoint(args.b), map_location="cpu", weights_only=False)["state_dict"]
    depth = 1 + max(int(k.split(".")[2]) for k in A if k.startswith("net.blocks."))
    heads = A["net.blocks.0.attn.W_Q"].shape[0]
    rows = []
    for i in range(depth):
        pre = f"net.blocks.{i}."
        for h in range(heads):
            ks = [pre + f"attn.W_{x}" for x in "QKVO"]
            rows.append({"component": f"L{i}H{h}", "kind": "vertical head" if h >= 4 else "horizontal head",
                         "rel": rel([A[k][h] for k in ks], [B[k][h] for k in ks]),
                         "rel_qk": rel([A[k][h] for k in ks[:2]], [B[k][h] for k in ks[:2]]),
                         "rel_ov": rel([A[k][h] for k in ks[2:]], [B[k][h] for k in ks[2:]])})
        mk = [k for k in A if k.startswith(pre + "mlp.")]
        rows.append({"component": f"L{i}MLP", "kind": "MLP", "rel": rel([A[k] for k in mk], [B[k] for k in mk])})
        nk = [k for k in A if k.startswith(pre) and (".ln" in k)]
        rows.append({"component": f"L{i}norms", "kind": "norms (incl. noise conditioning)",
                     "rel": rel([A[k] for k in nk], [B[k] for k in nk])})
    for name, pat in (("patch embedding", "net.embed_"), ("level embedding", "net.level_embed"), ("final norm", "net.ln_final"),
                      ("output heads", "net.head_"), ("output conv", "net.out_conv")):
        ks = [k for k in A if k.startswith(pat)]
        if ks:
            rows.append({"component": name, "kind": "in/out", "rel": rel([A[k] for k in ks], [B[k] for k in ks])})
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r["rel"])
    summary = {k: float(np.median(v)) for k, v in kinds.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "weight_diff.json").write_text(json.dumps({"a": args.a, "b": args.b, "rows": rows, "median_by_kind": summary}, indent=1))
    # figure: block x head grid of relative change, plus MLP / norms per block
    H = np.array([[next(r["rel"] for r in rows if r["component"] == f"L{i}H{h}") for h in range(heads)] for i in range(depth)])
    M = np.array([next(r["rel"] for r in rows if r["component"] == f"L{i}MLP") for i in range(depth)])
    N = np.array([next(r["rel"] for r in rows if r["component"] == f"L{i}norms") for i in range(depth)])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    im = axs[0].imshow(H.T * 100, cmap="viridis", aspect="auto")
    axs[0].set_xlabel("block"); axs[0].set_ylabel("head (4-5 vertical)"); axs[0].set_xticks(range(depth)); axs[0].set_yticks(range(heads))
    axs[0].set_title(f"attention heads: ‖Δ(Q,K,V,O)‖ / ‖·‖, % ({args.a} → {args.b})", fontsize=9.5)
    fig.colorbar(im, ax=axs[0], shrink=0.85)
    axs[1].plot(range(depth), M * 100, "-o", label="MLP"); axs[1].plot(range(depth), N * 100, "-s", label="norms (noise conditioning)")
    axs[1].plot(range(depth), H.mean(1) * 100, "-^", label="heads (mean)")
    axs[1].set_xlabel("block"); axs[1].set_ylabel("relative change (%)"); axs[1].legend(frameon=False, fontsize=8)
    axs[1].set_title("per block", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / "weight_diff.png", dpi=130); plt.close(fig)
    for r in sorted(rows, key=lambda r: -r["rel"])[:12]:
        print(f"{r['component']:16s} {r['kind']:34s} {100 * r['rel']:.2f}%")
    print("median by kind (%):", {k: round(100 * v, 2) for k, v in summary.items()})


if __name__ == "__main__":
    main()
