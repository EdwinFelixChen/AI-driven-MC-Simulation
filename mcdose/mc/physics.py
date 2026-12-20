"""Photon interaction physics.

Simplifications (all stated in the README):
  * Interactions: Compton scattering (Klein-Nishina) and photoelectric absorption.
    Pair production and coherent scattering are ignored.
  * Every material is treated as "water with a different density": attenuation
    scales with mass density. This is close for Compton-dominated energies
    (~0.2-2 MeV) but ignores that bone absorbs more low-energy photons.
  * Secondary electrons deposit their energy where they are created (no electron
    transport), so there is no build-up region and dose at interfaces is too sharp.
"""
import numpy as np

ME = 0.511              # electron rest energy (MeV)
RE = 2.8179403e-13      # classical electron radius (cm)
NE_WATER = 3.343e23     # electrons per gram of water

# NIST XCOM mass attenuation coefficients for water (cm^2/g)
E_TAB = np.array([.01, .015, .02, .03, .04, .05, .06, .08, .1, .15, .2,
                  .3, .4, .5, .6, .8, 1., 1.25, 1.5, 2.])
MU_TAB = np.array([5.329, 1.673, .8096, .3756, .2683, .2269, .2059, .1837,
                   .1707, .1505, .137, .1186, .1061, .09687, .08956, .07865,
                   .07072, .06323, .05754, .04942])
_LOGE, _LOGMU = np.log(E_TAB), np.log(MU_TAB)


def mu_mass(E):
    """Total mass attenuation coefficient of water (cm^2/g), log-log interpolated."""
    return np.exp(np.interp(np.log(E), _LOGE, _LOGMU))


def sigma_kn(E):
    """Klein-Nishina total Compton cross-section per electron (cm^2)."""
    k = E / ME
    a = (1 + k) / k**2 * (2 * (1 + k) / (1 + 2 * k) - np.log(1 + 2 * k) / k)
    b = np.log(1 + 2 * k) / (2 * k) - (1 + 3 * k) / (1 + 2 * k) ** 2
    return 2 * np.pi * RE**2 * (a + b)


def compton_fraction(E, mu=None):
    """Probability that an interaction at energy E is Compton (vs photoelectric).

    mu: mu_mass(E) if the caller already has it (saves a second table lookup)."""
    if mu is None:
        mu = mu_mass(E)
    return np.clip(NE_WATER * sigma_kn(E) / mu, 0.0, 1.0)


def sample_compton(E, rng):
    """Vectorised Klein-Nishina sampling (Butcher & Messel rejection method).

    E: array of photon energies (MeV). Returns (eps, cos_theta) arrays where the
    scattered photon keeps energy eps*E and is deflected by angle theta.
    """
    n = E.size
    eps = np.empty(n)
    cos_t = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        k = E[todo] / ME
        e0 = 1 / (1 + 2 * k)
        a1, a2 = -np.log(e0), (1 - e0**2) / 2
        r1, r2, r3 = rng.random((3, todo.size))
        branch1 = r1 < a1 / (a1 + a2)
        e = np.where(branch1, np.exp(-a1 * r2), np.sqrt(e0**2 + (1 - e0**2) * r2))
        t = (1 - e) / (k * e)                    # t = 1 - cos(theta)
        accept = r3 < 1 - e * t * (2 - t) / (1 + e * e)
        done = todo[accept]
        eps[done] = e[accept]
        cos_t[done] = 1 - t[accept]
        todo = todo[~accept]
    return eps, cos_t


def rotate(u, cos_t, phi):
    """Rotate unit vectors u (n,3) by polar angle theta and azimuth phi.

    Written column by column (x, y, z) rather than with np.stack / np.linalg.norm:
    numpy is much faster on long columns than on short rows of 3."""
    sin_t = np.sqrt(np.clip(1 - cos_t**2, 0, None))
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    d = np.sqrt(np.clip(1 - uz**2, 1e-12, None))
    cp, sp = np.cos(phi), np.sin(phi)
    new = np.empty_like(u)
    new[:, 0] = ux * cos_t + sin_t * (ux * uz * cp - uy * sp) / d
    new[:, 1] = uy * cos_t + sin_t * (uy * uz * cp + ux * sp) / d
    new[:, 2] = uz * cos_t - d * sin_t * cp
    # Photons travelling (almost) along z: the general formula divides by ~0
    along_z = np.abs(uz) > 0.99999
    if along_z.any():
        st, c, s = sin_t[along_z], cp[along_z], sp[along_z]
        new[along_z] = np.stack([st * c, st * s, cos_t[along_z] * np.sign(uz[along_z])], axis=1)
    # renormalise to remove round-off drift
    norm = np.sqrt(new[:, 0] ** 2 + new[:, 1] ** 2 + new[:, 2] ** 2)
    return new / norm[:, None]
