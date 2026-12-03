"""Evaluate the hybrid AI + Monte Carlo workflow.

For every test case:
  1. The U-Net predicts the dose 20 times with dropout on (MC dropout).
     Mean = the prediction, spread = an uncertainty estimate.
  2. Uncertainty score = average spread inside the predicted high-dose region.
     (Uses only the prediction, never the reference, so this works in practice.)
  3. If the score is above a threshold, don't trust the AI: rerun Monte Carlo.

This is the "AI surrogate + uncertainty-triggered MC verification" pattern
(Section 4 of Chow, Encyclopedia 2026, 6, 55), done per case rather than per region.

Usage: python scripts/04_hybrid_eval.py [--device cuda]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcdose.data import load_split                        # noqa: E402
from mcdose.metrics import gamma_pass_rate, mae_percent   # noqa: E402
from mcdose.phantom import VOXEL                          # noqa: E402
from mcdose.transport import simulate                     # noqa: E402
from mcdose.unet import UNet3D, enable_mc_dropout         # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--passes", type=int, default=20, help="MC-dropout forward passes")
p.add_argument("--flag-pct", type=float, default=80,
               help="flag cases above this percentile of in-distribution uncertainty")
p.add_argument("--fallback-photons", type=int, default=10_000_000,
               help="photons for the fallback MC run (fewer = faster but noisier)")
a = p.parse_args()

ckpt = torch.load(ROOT / "models" / "unet.pt", map_location=a.device)
model = UNet3D().to(a.device)
model.load_state_dict(ckpt["state_dict"])
scale = ckpt["scale"]


def run_split(name):
    X, ref, rho, beams = load_split(ROOT / "data" / f"{name}.npz")
    rows, examples = [], []
    for i in range(len(X)):
        x = torch.from_numpy(X[i:i + 1]).to(a.device)
        # plain prediction (dropout off) - this is what you'd time
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            model(x)
        if a.device == "cuda":
            torch.cuda.synchronize()
        t_ai = time.time() - t0
        # MC dropout for uncertainty
        enable_mc_dropout(model)
        with torch.no_grad():
            samples = torch.cat([model(x) for _ in range(a.passes)]).cpu().numpy() * scale
        mean, std = samples.mean(0), samples.std(0)
        region = mean > 0.1 * mean.max()
        unc = 100 * std[region].mean() / mean.max()
        rows.append({
            "split": name, "case": i, "w": beams[i]["w"], "uncertainty": float(unc),
            "mae": float(mae_percent(mean, ref[i])),
            "gamma": float(gamma_pass_rate(mean, ref[i], VOXEL)), "t_ai": t_ai,
        })
        examples.append((rho[i], ref[i], mean, std))
        print(f"  {name} {i:3d}  MAE {rows[-1]['mae']:.2f}%  gamma {rows[-1]['gamma']:.1f}%  "
              f"uncertainty {unc:.2f}")
    return rows, examples


print("Predicting test set (same distribution as training)...")
test, ex_test = run_split("test")
print("Predicting out-of-distribution set (wider fields, more inserts)...")
ood, ex_ood = run_split("ood")

# Threshold chosen from in-distribution cases only
threshold = np.percentile([r["uncertainty"] for r in test], a.flag_pct)

# Hybrid: flagged cases fall back to a fresh Monte Carlo run
print(f"\nFlag threshold: uncertainty > {threshold:.2f}. Rerunning MC for flagged cases...")
for rows, name in [(test, "test"), (ood, "ood")]:
    _, ref, rho, beams = load_split(ROOT / "data" / f"{name}.npz")
    for r in rows:
        r["flagged"] = bool(r["uncertainty"] > threshold)
        if r["flagged"]:
            i, b = r["case"], beams[r["case"]]
            t0 = time.time()
            mc = simulate(rho[i].astype(float), VOXEL, b, a.fallback_photons, seed=10_000 + i)
            r["t_mc"] = time.time() - t0
            mc *= b["w"] ** 2
            r["hybrid_mae"] = float(mae_percent(mc, ref[i]))
            r["hybrid_gamma"] = float(gamma_pass_rate(mc, ref[i], VOXEL))
        else:
            r["hybrid_mae"], r["hybrid_gamma"] = r["mae"], r["gamma"]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


summary = {}
lines = ["| Set | Cases | AI MAE (%) | AI gamma 3%/5mm (%) | Flagged | Hybrid MAE (%) | "
         "Hybrid gamma (%) | Spearman(uncertainty, MAE) |", "|---" * 8 + "|"]
for name, rows in [("In-distribution test", test), ("Out-of-distribution", ood)]:
    s = {
        "cases": len(rows),
        "ai_mae": np.mean([r["mae"] for r in rows]),
        "ai_gamma": np.mean([r["gamma"] for r in rows]),
        "flagged": np.mean([r["flagged"] for r in rows]) * 100,
        "hybrid_mae": np.mean([r["hybrid_mae"] for r in rows]),
        "hybrid_gamma": np.mean([r["hybrid_gamma"] for r in rows]),
        "spearman": spearman([r["uncertainty"] for r in rows], [r["mae"] for r in rows]),
    }
    summary[name] = s
    lines.append(f"| {name} | {s['cases']} | {s['ai_mae']:.2f} | {s['ai_gamma']:.1f} | "
                 f"{s['flagged']:.0f}% | {s['hybrid_mae']:.2f} | {s['hybrid_gamma']:.1f} | "
                 f"{s['spearman']:.2f} |")
t_ai = np.median([r["t_ai"] for r in test + ood])
t_mc = [r["t_mc"] for r in test + ood if "t_mc" in r]
lines.append(f"\nMedian AI inference: {1000 * t_ai:.0f} ms per case ({a.device}). "
             + (f"Median MC ({a.fallback_photons:.0e} photons): {np.median(t_mc):.1f} s per case."
                if t_mc else ""))
table = "\n".join(lines)
print("\n" + table)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "results.md").write_text(table + "\n")
(ROOT / "results" / "per_case.json").write_text(json.dumps(test + ood, indent=1))

# ---- Figures
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(5.5, 4))
for rows, label, c in [(test, "in-distribution", "tab:blue"), (ood, "out-of-distribution", "tab:red")]:
    ax.scatter([r["uncertainty"] for r in rows], [r["mae"] for r in rows], label=label, c=c, s=18)
ax.axvline(threshold, ls="--", c="k", lw=1, label="MC fallback threshold")
ax.set(xlabel="Predicted uncertainty (MC dropout)", ylabel="Actual error: MAE (% of max dose)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "uncertainty_vs_error.png", dpi=130)

for tag, examples, rows in [("test", ex_test, test), ("ood", ex_ood, ood)]:
    i = int(np.argsort([r["mae"] for r in rows])[len(rows) // 2])   # median case
    rho, ref, mean, std = examples[i]
    ys = int(np.argmax(ref.sum(axis=(0, 2))))   # slice through the beam
    panels = [(rho[:, ys], "Density", "gray", None),
              (ref[:, ys], "Monte Carlo (reference)", "inferno", (0, ref.max())),
              (mean[:, ys], "U-Net prediction", "inferno", (0, ref.max())),
              (np.abs(mean - ref)[:, ys] / ref.max() * 100, "|Difference| (% max)", "viridis", (0, 10)),
              (std[:, ys] / ref.max() * 100, "Uncertainty (% max)", "viridis", (0, 5))]
    fig, ax = plt.subplots(1, 5, figsize=(19, 3.8))
    for axi, (img, title, cmap, lim) in zip(ax, panels):
        im = axi.imshow(img.T, cmap=cmap, extent=[0, 16, 16, 0],
                        vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
        axi.set(title=title, xlabel="x (cm)", ylabel="depth (cm)")
        fig.colorbar(im, ax=axi, fraction=0.046)
    fig.suptitle(f"{tag}: median case, MAE {rows[i]['mae']:.2f}%, gamma {rows[i]['gamma']:.1f}%")
    plt.tight_layout()
    plt.savefig(FIG / f"example_{tag}.png", dpi=110)
print("saved results/ and figures/")
