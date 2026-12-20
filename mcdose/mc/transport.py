"""Vectorised photon Monte Carlo through a voxelised phantom.

Uses Woodcock (delta) tracking: every photon takes steps as if the whole phantom
were filled with the densest material (rho_max). At each stop we accept a "real"
interaction with probability rho(voxel)/rho_max; otherwise it is a "virtual"
collision and the photon just keeps going. This avoids computing exact
voxel-boundary crossings and is exact in distribution.
"""
import numpy as np

from .physics import compton_fraction, mu_mass, rotate, sample_compton

E_CUT = 0.01  # MeV: photons below this are absorbed locally


def simulate(density, voxel_cm, beam, n_photons, energy=1.25, seed=0,
             batch=200_000, return_first=False):
    """Run the Monte Carlo and return dose per incident photon (MeV/g).

    density:  (N, N, N) array of mass densities in g/cm^3, indexed [x, y, z];
              the beam enters at z = 0 and travels in +z.
    beam:     dict with centre (cx, cy) in cm and square field width w in cm.
              Photons start uniformly over the field, all heading straight down.
    Returns   dose (N, N, N); also the depth of each photon's first real
              interaction if return_first=True (used to validate Beer-Lambert).
    """
    rng = np.random.default_rng(seed)
    n = density.shape[0]
    size = n * voxel_cm
    rho_max = density.max()
    edep = np.zeros(density.size)
    flat = density.ravel()
    firsts = []

    for start in range(0, n_photons, batch):
        m = min(batch, n_photons - start)
        half = beam["w"] / 2
        pos = np.empty((m, 3))
        pos[:, 0] = beam["cx"] + rng.uniform(-half, half, m)
        pos[:, 1] = beam["cy"] + rng.uniform(-half, half, m)
        pos[:, 2] = 0.0
        u = np.tile([0.0, 0.0, 1.0], (m, 1))
        E = np.full(m, energy)
        primary = np.ones(m, bool)
        first = np.full(m, np.inf)  # inf = never interacted

        while E.size:
            # 1) step to the next tentative collision (as if density were rho_max)
            s = -np.log(rng.random(E.size)) / (mu_mass(E) * rho_max)
            pos += s[:, None] * u
            inside = np.all((pos >= 0) & (pos < size), axis=1)
            pos, u, E, primary = pos[inside], u[inside], E[inside], primary[inside]
            ijk = (pos / voxel_cm).astype(int)
            vox = np.ravel_multi_index(ijk.T, density.shape)

            # 2) real or virtual collision?
            real = rng.random(E.size) * rho_max < flat[vox]
            if return_first:
                hit = real & primary
                firsts.append(pos[hit, 2])
            primary &= ~real

            # 3) for real collisions choose Compton vs photoelectric
            compton = real & (rng.random(E.size) < compton_fraction(E))
            photo = real & ~compton

            # photoelectric: all energy deposited, photon gone
            np.add.at(edep, vox[photo], E[photo])
            # Compton: electron takes E(1 - eps) locally, photon scatters
            if compton.any():
                eps, cos_t = sample_compton(E[compton], rng)
                np.add.at(edep, vox[compton], E[compton] * (1 - eps))
                E[compton] *= eps
                phi = rng.uniform(0, 2 * np.pi, eps.size)
                u[compton] = rotate(u[compton], cos_t, phi)
            # low-energy cutoff
            low = compton & (E < E_CUT)
            np.add.at(edep, vox[low], E[low])

            alive = ~photo & ~low
            pos, u, E, primary = pos[alive], u[alive], E[alive], primary[alive]

    voxel_mass = flat * voxel_cm**3                     # grams
    dose = np.divide(edep, voxel_mass, out=np.zeros_like(edep), where=voxel_mass > 0)
    dose = (dose / n_photons).reshape(density.shape)
    if return_first:
        f = np.concatenate(firsts) if firsts else np.array([])
        return dose, f
    return dose
