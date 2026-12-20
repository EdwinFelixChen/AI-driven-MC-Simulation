"""Generate Monte Carlo training data: random phantoms + beams -> dose.

Three splits:
  train : noisy MC (fewer photons) - cheap, like the 'low statistics' MC the
          paper mentions; the network learns to look past the noise
  test  : same distribution, but simulated with 32x more photons so the
          reference is much cleaner (~1% voxel noise instead of ~4%)
  ood   : 'out of distribution' - wider fields and more inserts than anything
          in training, to see whether the model knows when it's guessing

Usage: python scripts/02_make_dataset.py [--n-train 800] [--photons 1000000]
Takes ~35 min on a laptop with the defaults. For a quick dry run:
    python scripts/02_make_dataset.py --n-train 50 --n-test 5 --n-ood 5 --ref-factor 8
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcdose.phantom import VOXEL, random_beam, random_phantom   # noqa: E402
from mcdose.mc.transport import simulate                          # noqa: E402


def make_split(name, n_cases, photons, seed, width=(2.0, 8.0), n_inserts=(1, 4)):
    rng = np.random.default_rng(seed)
    rhos, beams, doses = [], [], []
    t0 = time.time()
    for i in range(n_cases):
        rho = random_phantom(rng, n_inserts=n_inserts)
        beam = random_beam(rng, width=width)
        dose = simulate(rho, VOXEL, beam, photons, seed=seed * 100_000 + i)
        rhos.append(rho.astype(np.float16))
        beams.append([beam["cx"], beam["cy"], beam["w"]])
        # dose per unit fluence: removes the trivial 1/field-area scaling
        doses.append((dose * beam["w"] ** 2).astype(np.float32))
        if (i + 1) % 25 == 0 or i + 1 == n_cases:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {name}: {i + 1}/{n_cases}  ({rate:.2f} s/case, "
                  f"~{rate * (n_cases - i - 1) / 60:.1f} min left)")
    out = ROOT / "data" / f"{name}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, rho=np.array(rhos), beam=np.array(beams),
                        dose=np.array(doses), photons=photons)
    print(f"  saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-test", type=int, default=40)
    p.add_argument("--n-ood", type=int, default=20)
    p.add_argument("--photons", type=int, default=1_000_000)
    p.add_argument("--ref-factor", type=int, default=32,
                   help="test/ood references use this many times more photons")
    a = p.parse_args()
    make_split("train", a.n_train, a.photons, seed=1)
    make_split("test", a.n_test, a.ref_factor * a.photons, seed=2)
    make_split("ood", a.n_ood, a.ref_factor * a.photons, seed=3, width=(9.0, 12.0), n_inserts=(5, 7))
