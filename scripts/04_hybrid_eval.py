"""Evaluate the hybrid AI + Monte Carlo workflow.

For every test case:
  1. The U-Net predicts the dose 100 times with dropout on (MC dropout).
     Mean = the prediction, spread = an uncertainty estimate.
  2. Uncertainty score = average spread inside the predicted high-dose region.
     (Uses only the prediction, never the reference, so this works in practice.)
  3. If the score is above a threshold, don't trust the AI: rerun Monte Carlo.

This is the "AI surrogate + uncertainty-triggered MC verification" pattern
(Section 4 of Chow, Encyclopedia 2026, 6, 55), done per case rather than per region.

Speed notes:
  * the 100 dropout passes run as ONE batch of 100 copies (each copy gets its own
    random dropout mask, so this equals 20 separate passes, just faster);
  * flagged cases' Monte Carlo runs in parallel, one case per CPU core;
  * dropout is seeded per case, so rerunning gives identical numbers.

Usage: python scripts/04_hybrid_eval.py [--device mps|cuda|cpu] [--workers 8]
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
from mcdose.ai.data import load_split                     # noqa: E402
from mcdose.ai.unet import UNet3D, enable_mc_dropout      # noqa: E402
from mcdose.mc.transport import simulate_many             # noqa: E402
from mcdose.metrics import gamma_pass_rate, mae_percent   # noqa: E402
from mcdose.phantom import VOXEL                          # noqa: E402


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    """GPUs run asynchronously: wait for them to finish before reading a timer."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def predict_split(model, scale, data, name, a):
    """AI step: prediction + uncertainty for every case (no reference used)."""
    X, ref, rho, beams = data
    rows, examples = [], []
    for i in range(len(X)):
        x = torch.from_numpy(X[i:i + 1]).to(a.device)

        # plain prediction (dropout off): this is the speed you'd quote
        model.eval()
        with torch.no_grad():
            sync(a.device)
            t0 = time.perf_counter()
            model(x)
            sync(a.device)
        t_ai = time.perf_counter() - t0

        # MC dropout: 20 copies of the input in one batch, each with its own mask
        enable_mc_dropout(model)
        torch.manual_seed(a.seed + i)
        with torch.no_grad():
            t0 = time.perf_counter()
            samples = model(x.expand(a.passes, -1, -1, -1, -1)).cpu().numpy() * scale
        t_unc = time.perf_counter() - t0
        mean, std = samples.mean(0), samples.std(0)
        region = mean > 0.1 * mean.max()
        unc = 100 * std[region].mean() / mean.max()

        rows.append({
            "split": name, "case": i, "w": float(beams[i]["w"]), "uncertainty": float(unc),
            "mae": float(mae_percent(mean, ref[i])),
            "gamma": float(gamma_pass_rate(mean, ref[i], VOXEL)),
            "t_ai": t_ai, "t_unc": t_unc,
        })
        examples.append((rho[i], ref[i], mean, std))
        print(f"  {name} {i:3d}  MAE {rows[-1]['mae']:.2f}%  gamma {rows[-1]['gamma']:.1f}%  "
              f"uncertainty {unc:.2f}")
    return rows, examples


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=default_device())
    p.add_argument("--passes", type=int, default=100,
                   help="MC-dropout forward passes (20 gave run-to-run swings in the results)")
    p.add_argument("--flag-pct", type=float, default=80,
                   help="flag cases above this percentile of in-distribution uncertainty")
    p.add_argument("--fallback-photons", type=int, default=10_000_000,
                   help="photons for the fallback MC run (fewer = faster but noisier)")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel MC processes (default: all CPU cores)")
    p.add_argument("--seed", type=int, default=0, help="seed for the dropout masks")
    a = p.parse_args()
    t_start = time.perf_counter()

    ckpt = torch.load(ROOT / "models" / "unet.pt", map_location=a.device)
    model = UNet3D().to(a.device)
    model.load_state_dict(ckpt["state_dict"])
    scale = ckpt["scale"]

    # Load each split once (inputs, reference doses, densities, beams)
    data = {name: load_split(ROOT / "data" / f"{name}.npz") for name in ["test", "ood"]}

    # ---- 1. AI: prediction + uncertainty
    print(f"Predicting test set (same distribution as training) on {a.device}...")
    test, ex_test = predict_split(model, scale, data["test"], "test", a)
    print("Predicting out-of-distribution set (wider fields, more inserts)...")
    ood, ex_ood = predict_split(model, scale, data["ood"], "ood", a)
    t_ai_total = time.perf_counter() - t_start

    # ---- 2. Decide: threshold chosen from in-distribution cases only
    threshold = np.percentile([r["uncertainty"] for r in test], a.flag_pct)
    for r in test + ood:
        r["flagged"] = bool(r["uncertainty"] > threshold)

    # ---- 3. Hybrid: flagged cases fall back to Monte Carlo, all in parallel
    flagged = [r for r in test + ood if r["flagged"]]
    jobs = []
    for r in flagged:
        _, _, rho, beams = data[r["split"]]
        jobs.append({"density": rho[r["case"]].astype(float), "voxel_cm": VOXEL,
                     "beam": beams[r["case"]], "n_photons": a.fallback_photons,
                     "seed": 10_000 + r["case"]})
    print(f"\nFlag threshold: uncertainty > {threshold:.2f}. "
          f"Running Monte Carlo for {len(jobs)} flagged cases in parallel...")
    t0 = time.perf_counter()
    mc_results = simulate_many(jobs, workers=a.workers)
    t_mc_wall = time.perf_counter() - t0
    for r, (mc, secs) in zip(flagged, mc_results):
        ref, beams = data[r["split"]][1], data[r["split"]][3]
        mc = mc * beams[r["case"]]["w"] ** 2          # dose per unit fluence, like the data
        r["t_mc"] = secs
        r["hybrid_mae"] = float(mae_percent(mc, ref[r["case"]]))
        r["hybrid_gamma"] = float(gamma_pass_rate(mc, ref[r["case"]], VOXEL))
    for r in test + ood:
        if not r["flagged"]:
            r["hybrid_mae"], r["hybrid_gamma"] = r["mae"], r["gamma"]

    # ---- 4. Summary table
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
        lines.append(f"| {name} | {s['cases']} | {s['ai_mae']:.2f} | {s['ai_gamma']:.1f} | "
                     f"{s['flagged']:.0f}% | {s['hybrid_mae']:.2f} | {s['hybrid_gamma']:.1f} | "
                     f"{s['spearman']:.2f} |")
    t_ai = np.median([r["t_ai"] for r in test + ood])
    t_unc = np.median([r["t_unc"] for r in test + ood])
    t_mc = [r["t_mc"] for r in flagged]
    lines.append(f"\nMedian AI inference: {1000 * t_ai:.1f} ms per case, "
                 f"{1000 * t_unc:.0f} ms with {a.passes}-pass uncertainty ({a.device}). "
                 + (f"Median MC ({a.fallback_photons:.0e} photons): {np.median(t_mc):.1f} s per case "
                    f"({len(t_mc)} cases in {t_mc_wall:.0f} s wall time, run in parallel)."
                    if t_mc else ""))
    lines.append(f"\nFlag threshold: uncertainty > {threshold:.2f} (the {a.flag_pct:.0f}th percentile of "
                 f"in-distribution uncertainty; {a.passes} MC-dropout passes, seed {a.seed}; "
                 f"fallback MC uses {a.fallback_photons:.0e} photons).")
    lines.append("\nError metrics: MAE = mean |prediction - reference| as % of max reference dose, "
                 "over voxels receiving > 10% of max dose. Gamma = global 3%/5 mm pass rate over the "
                 "same region. Clinical reference point: ~3% dose agreement.")
    table = "\n".join(lines)
    print("\n" + table)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.md").write_text(table + "\n")
    # Settings needed to interpret the results (read by 05_analyze_results.py)
    (ROOT / "results" / "settings.json").write_text(json.dumps({
        "flag_threshold": float(threshold), "flag_pct": a.flag_pct, "passes": a.passes,
        "fallback_photons": a.fallback_photons, "device": a.device, "seed": a.seed}, indent=1))
    (ROOT / "results" / "per_case.json").write_text(json.dumps(test + ood, indent=1))

    # ---- 5. Figures
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for rows, label, c in [(test, "in-distribution", "tab:blue"), (ood, "out-of-distribution", "tab:red")]:
        ax.scatter([r["uncertainty"] for r in rows], [r["mae"] for r in rows], label=label, c=c, s=18)
    ax.axvline(threshold, ls="--", c="k", lw=1, label="MC fallback threshold")
    ax.set(xlabel="Predicted uncertainty (MC dropout)", ylabel="Actual error: MAE (% of max dose)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "uncertainty_vs_error.png", dpi=130)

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
        plt.savefig(fig_dir / f"example_{tag}.png", dpi=110)
    print(f"saved results/ and figures/  (total {time.perf_counter() - t_start:.0f} s: "
          f"AI {t_ai_total:.0f} s, MC fallback {t_mc_wall:.0f} s)")


if __name__ == "__main__":
    main()
