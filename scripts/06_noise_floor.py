"""Measure the Monte Carlo noise floor: how well does MC agree with ITSELF?

For a few test and OOD cases, rerun Monte Carlo with a different random seed
and score it against the stored reference with the same metrics used for the
AI (MAE and gamma). Even a perfect dose engine can't beat this score, because
the reference itself is noisy.

It also checks noise vs bug: random noise must shrink with more photons as
1/sqrt(N); a bug would not. With the reference at N_ref photons and a rerun at
N photons, the expected error is proportional to sqrt(1/N + 1/N_ref).

Writes results/noise_floor.md.
Usage: python scripts/06_noise_floor.py [--cases 3]   (~20 s per case)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcdose.ai.data import load_split                        # noqa: E402
from mcdose.metrics import gamma_pass_rate, mae_percent   # noqa: E402
from mcdose.phantom import VOXEL                          # noqa: E402
from mcdose.mc.transport import simulate                     # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--cases", type=int, default=3,
               help="cases per split: the narrowest, median and widest beam")
p.add_argument("--low", type=int, default=10_000_000, help="photons for the smaller rerun")
a = p.parse_args()

lines = ["# Monte Carlo noise floor (MC rerun vs stored reference)", "",
         "| Split | Case | Beam (cm) | Photons | MAE (%) | Gamma (%) |", "|---|---|---|---|---|---|"]
ratios = []
for name in ["test", "ood"]:
    _, ref, rho, beams = load_split(ROOT / "data" / f"{name}.npz")
    n_ref = int(np.load(ROOT / "data" / f"{name}.npz")["photons"])
    # pick cases spread across beam widths: narrowest ... widest
    order = np.argsort([b["w"] for b in beams])
    picks = order[np.linspace(0, len(order) - 1, a.cases).round().astype(int)]
    for i in picks:
        b = beams[i]
        mae = {}
        for n in [a.low, n_ref]:
            # seed differs from the one used to make the reference -> independent noise
            mc = simulate(rho[i].astype(float), VOXEL, b, n, seed=900_000 + i) * b["w"] ** 2
            mae[n] = mae_percent(mc, ref[i])
            lines.append(f"| {name} | {i} | {b['w']:.1f} | {n / 1e6:.0f}M | {mae[n]:.2f} | "
                         f"{gamma_pass_rate(mc, ref[i], VOXEL):.1f} |")
            print(lines[-1], flush=True)
        ratios.append(mae[a.low] / mae[n_ref])

expected = np.sqrt(1 / a.low + 1 / n_ref) / np.sqrt(2 / n_ref)
lines += ["", "## Noise or bug?", "",
          f"Error ratio ({a.low / 1e6:.0f}M vs {n_ref / 1e6:.0f}M photons): "
          f"measured {np.mean(ratios):.2f} ± {np.std(ratios):.2f}, "
          f"expected {expected:.2f} if the disagreement is pure statistical noise.",
          "A match means the MC-vs-MC disagreement is noise, not a physics error."]
text = "\n".join(lines)
print("\n" + "\n".join(lines[-4:]))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "noise_floor.md").write_text(text + "\n")
print("saved results/noise_floor.md")
