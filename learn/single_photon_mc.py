"""
The simplest possible version: one photon at a time with basic Python loops.
Read this first. mcdose/transport.py does exactly the same thing, but for
hundreds of thousands of photons at once with numpy (and through
non-uniform phantoms).

Goal: send a pencil beam of 1.25 MeV photons (about Co-60 energy) into a
30 x 30 x 30 cm block of water, track every photon interaction, and
record where energy is deposited in a 60 x 60 x 60 voxel grid.

Physics simplifications (keep these in mind; you'll list them in the README):
  - Only two interactions: Compton scattering and photoelectric absorption.
    (Pair production needs E > 1.022 MeV and is tiny here; coherent
    scattering barely changes direction or energy.)
  - Electrons deposit their energy right where they're created (no electron
    transport). That's why there's no "build-up region" near the surface.
    Real codes like EGSnrc track electrons too.
  - Photons below 10 keV are absorbed on the spot.

Run:  python learn/single_photon_mc.py            (20,000 photons)
      python learn/single_photon_mc.py --n 2000  (choose your own number)
"""
import time

import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------ PHYSICS HELPERS
# Physical constants
ME = 0.511             # electron rest energy, MeV
RE = 2.8179403e-13     # classical electron radius, cm
NE_WATER = 3.343e23    # electrons per gram of water
RHO_WATER = 1.0        # g/cm^3

# NIST XCOM mass attenuation coefficients for water (cm^2/g)
E_TAB = np.array([.01, .015, .02, .03, .04, .05, .06, .08, .1, .15, .2,
                  .3, .4, .5, .6, .8, 1., 1.25, 1.5, 2.])
MU_TAB = np.array([5.329, 1.673, .8096, .3756, .2683, .2269, .2059, .1837,
                   .1707, .1505, .137, .1186, .1061, .09687, .08956, .07865,
                   .07072, .06323, .05754, .04942])


def mu_total(E):
    """Total linear attenuation coefficient (1/cm) at energy E (MeV). Chance per centimeter that
    a photon hits something AND either comptons or gets absorbed (photoelectric). 
    Log-log interpolation of the NIST table. Essentially calculating the 
    linear attenuaiton coefficient for any Energy level of the photon"""
    return RHO_WATER * np.exp(np.interp(np.log(E), np.log(E_TAB), np.log(MU_TAB)))


def sigma_kn(E):
    """Klein-Nishina Compton cross-section per electron (cm^2)."""
    "likelihood that a photon undergoes compton scattering off of one electron. in cm^2, so"
    "describes the 'size' of the target area that an electron produces. "
    k = E / ME
    a = (1 + k) / k**2 * (2 * (1 + k) / (1 + 2 * k) - np.log(1 + 2 * k) / k)
    b = np.log(1 + 2 * k) / (2 * k) - (1 + 3 * k) / (1 + 2 * k) ** 2
    return 2 * np.pi * RE**2 * (a + b)


def mu_compton(E):
    """Compton linear attenuation coefficient (1/cm)."""
    return RHO_WATER * NE_WATER * sigma_kn(E)


def sample_compton(E, rng):
    """Sample a Compton scatter from the Klein-Nishina distribution.
    Returns (eps, cos_theta): the scattered photon keeps energy eps*E and
    bends by angle theta. Method: Butcher & Messel rejection sampling (same
    idea as Geant4)."""
    k = E / ME
    e0 = 1 / (1 + 2 * k)
    a1, a2 = -np.log(e0), (1 - e0**2) / 2
    while True:
        r1, r2, r3 = rng.random(3)
        if r1 < a1 / (a1 + a2):
            eps = np.exp(-a1 * r2)
            e2 = eps * eps
        else:
            e2 = e0 * e0 + (1 - e0 * e0) * r2
            eps = np.sqrt(e2)
        t = (1 - eps) / (k * eps)          # t = 1 - cos(theta)
        if r3 < 1 - eps * t * (2 - t) / (1 + e2):
            return eps, 1 - t


def rotate(u, cos_t, phi):
    """New unit direction after scattering by polar angle theta (given as
    cos_t) and azimuth phi relative to the old direction u."""
    sin_t = np.sqrt(max(0.0, 1 - cos_t * cos_t))
    ux, uy, uz = u
    if abs(uz) > 0.99999:  # moving (almost) along z: simple formula
        return np.array([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t * np.sign(uz)])
    d = np.sqrt(1 - uz * uz)
    return np.array([
        ux * cos_t + sin_t * (ux * uz * np.cos(phi) - uy * np.sin(phi)) / d,
        uy * cos_t + sin_t * (uy * uz * np.cos(phi) + ux * np.sin(phi)) / d,
        uz * cos_t - d * sin_t * np.cos(phi),
    ])


# Geometry
N = 60          # voxels per side
VOX = 0.5       # voxel size, cm
L = N * VOX     # phantom side length, cm
E_CUT = 0.01    # MeV; below this, absorb the photon locally


# ------------------------------------------------------- THE MONTE CARLO PART
def sample_distance(E, rng):
    """How far does the photon travel before its next interaction?

    The free path s follows an exponential distribution with rate mu_total(E):
        P(s > x) = exp(-mu * x)
    Inverse-transform sampling: take a uniform random number r in (0, 1) and
    solve r = exp(-mu * s) for s, giving s = -ln(r) / mu.
    """
    return -np.log(rng.random()) / mu_total(E)


def is_compton(E, rng):
    """Decide which interaction happens.

    Each process wins with probability proportional to its own coefficient.
    True = Compton (prob = mu_compton / mu_total), False = photoelectric.
    """
    return rng.random() < mu_compton(E) / mu_total(E) 
# weighted coin flip


def simulate(n_photons, E0=1.25, seed=0):
    """The transport loop: follow each photon until it is absorbed or escapes.

    Returns:
        dose:  (N, N, N) array of deposited energy (MeV) per voxel
        first: depth z (cm) of each photon's FIRST interaction (for validation)
    """
    rng = np.random.default_rng(seed)
    dose = np.zeros((N, N, N))
    first = []

    for _ in range(n_photons):
        pos = np.array([L / 2, L / 2, 0.0])   # enters at centre of the top face
        u = np.array([0.0, 0.0, 1.0])         # heading straight down +z
        E = E0
        is_primary = True

        while True:
            # (a) move to the next interaction point
            pos = pos + sample_distance(E, rng) * u
            # (b) escaped the phantom?
            if np.any(pos < 0) or np.any(pos >= L):
                break
            # (c) which voxel are we in?
            idx = tuple((pos / VOX).astype(int))
            # (d) remember where unscattered photons first interact (validation)
            if is_primary:
                first.append(pos[2])
                is_primary = False
            # (e) interact
            if is_compton(E, rng):
                eps, cos_t = sample_compton(E, rng)
                dose[idx] += E * (1 - eps)      # recoil electron's energy, deposited here
                E *= eps                        # photon continues with less energy...
                u = rotate(u, cos_t, 2 * np.pi * rng.random())   # ...in a new direction
                if E < E_CUT:
                    dose[idx] += E
                    break
            else:                               # photoelectric: absorbed completely
                dose[idx] += E
                break

    return dose, np.array(first)


# ------------------------------------------------------------- VALIDATION
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000, help="number of photons to simulate")
    n = p.parse_args().n
    t0 = time.time()
    dose, first = simulate(n)
    print(f"Simulated {n} photons in {time.time() - t0:.1f} s")

    # Check 1: primary photons should follow Beer-Lambert, exp(-mu z).
    # A photon "survives" to depth z if its first interaction is deeper than z
    # (or it never interacted at all).
    mu = mu_total(1.25)
    print("\n depth   MC survival   exp(-mu z)")
    for z in [2, 5, 10, 20]:
        mc = 1 - (first < z).sum() / n
        print(f"{z:5d} cm   {mc:10.4f}   {np.exp(-mu * z):10.4f}")

    # Check 2: energy conservation. Deposited + escaped should equal n * E0;
    # print what fraction stayed in the phantom.
    print(f"\nFraction of beam energy deposited: {dose.sum() / (n * 1.25):.3f}")

    # Plots: depth-dose curve and a central slice
    depth = (np.arange(N) + 0.5) * VOX
    pdd = dose.sum(axis=(0, 1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(depth, 100 * pdd / pdd.max())
    ax[0].set(xlabel="Depth (cm)", ylabel="Relative dose (%)", title="Depth-dose curve")
    im = ax[1].imshow(np.log10(dose[N // 2] + 1e-6).T, origin="upper",
                      extent=[0, L, L, 0], cmap="inferno")
    ax[1].set(xlabel="x (cm)", ylabel="Depth z (cm)", title="Central slice (log dose)")
    fig.colorbar(im, ax=ax[1])
    plt.tight_layout()
    plt.savefig("single_photon_mc.png", dpi=120)
    print("Saved single_photon_mc.png")
