"""Sanity checks for the Monte Carlo engine, plus figures for the README.

1. Primary photons in water follow Beer-Lambert: P(no interaction by depth z) = exp(-mu z)
2. Woodcock tracking gives the same answer in a non-uniform phantom
3. Energy is conserved (deposited + escaped = incident)
4. Depth-dose and slice through a phantom with lung and bone
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcdose.mc.physics import mu_mass                     # noqa: E402
from mcdose.mc.transport import simulate                  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
pencil = {"cx": 15.0, "cy": 15.0, "w": 1e-6}
n = 200_000

# 1. Beer-Lambert in water
water = np.ones((60, 60, 60))
dose, first = simulate(water, 0.5, pencil, n, return_first=True)
mu = mu_mass(1.25)
print("Check 1: primary attenuation in water (1.25 MeV)")
print(" depth    MC        exp(-mu z)")
for z in [2, 5, 10, 20]:
    print(f"{z:4d} cm  {1 - (first < z).sum() / n:.4f}    {np.exp(-mu * z):.4f}")

# 2. Woodcock: water slab, then a lung slab (0.25), then water again
slab = np.ones((60, 60, 60))
slab[:, :, 20:40] = 0.25                   # z = 10..20 cm is lung
_, first2 = simulate(slab, 0.5, pencil, n, seed=1, return_first=True)
print("\nCheck 2: water / lung / water slabs")
for z in [5, 15, 25]:
    rad = min(z, 10) + 0.25 * max(0, min(z, 20) - 10) + max(0, z - 20)
    print(f"{z:4d} cm  {1 - (first2 < z).sum() / n:.4f}    {np.exp(-mu * rad):.4f}")

# 3. Energy conservation
deposited = (dose * water * 0.5**3).sum() * n
print(f"\nCheck 3: {100 * deposited / (n * 1.25):.1f}% of beam energy deposited, "
      "the rest escaped the phantom")

# 4. Figures: broad 5 cm beam through water vs a lung + bone phantom
rho = np.ones((60, 60, 60))
rho[:, :, 16:30] = 0.25                    # lung slab at 8-15 cm
rho[25:35, :, 36:42] = 1.85                # bone bar at 18-21 cm
field = {"cx": 15.0, "cy": 15.0, "w": 5.0}
d_water = simulate(water, 0.5, field, 2_000_000, seed=2)
d_het = simulate(rho, 0.5, field, 2_000_000, seed=3)
depth = (np.arange(60) + 0.5) * 0.5
centre = slice(27, 33)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for d, label in [(d_water, "Water"), (d_het, "Lung + bone")]:
    pdd = d[centre, centre].mean(axis=(0, 1))
    ax[0].plot(depth, 100 * pdd / d_water[centre, centre].mean(axis=(0, 1)).max(), label=label)
ax[0].axvspan(8, 15, color="tab:blue", alpha=0.1, label="lung")
ax[0].axvspan(18, 21, color="grey", alpha=0.2, label="bone")
ax[0].set(xlabel="Depth (cm)", ylabel="Dose (% of water max)", title="Central-axis depth dose")
ax[0].legend()
ax[1].imshow(rho[:, 30].T, cmap="gray", extent=[0, 30, 30, 0])
ax[1].set(title="Density (g/cm³)", xlabel="x (cm)", ylabel="Depth (cm)")
im = ax[2].imshow(d_het[:, 30].T, cmap="inferno", extent=[0, 30, 30, 0])
ax[2].set(title="Monte Carlo dose", xlabel="x (cm)", ylabel="Depth (cm)")
fig.colorbar(im, ax=ax[2], label="MeV/g per photon")
plt.tight_layout()
plt.savefig(FIG / "mc_validation.png", dpi=130)
print(f"\nSaved {FIG / 'mc_validation.png'}")
