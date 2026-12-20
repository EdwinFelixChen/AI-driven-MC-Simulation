"""Vectorised photon Monte Carlo through a voxelised phantom.

Uses Woodcock (delta) tracking: every photon takes steps as if the whole phantom
were filled with the densest material (rho_max). At each stop we accept a "real"
interaction with probability rho(voxel)/rho_max; otherwise it is a "virtual"
collision and the photon just keeps going. This avoids computing exact
voxel-boundary crossings and is exact in distribution.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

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
    nz = density.shape[2]                 # strides for the flat voxel index
    nyz = density.shape[1] * nz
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
        primary = np.ones(m, bool)  # not yet interacted (only tracked if return_first)

        while E.size:
            # 1) step to the next tentative collision (as if density were rho_max)
            mu = mu_mass(E)          # looked up once per step, reused in step 3
            s = -np.log(rng.random(E.size)) / (mu * rho_max)
            pos += s[:, None] * u
            # still inside the phantom? Checked one column (x, y, z) at a time:
            # numpy is much faster on long columns than across short rows of 3.
            x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
            inside = (x >= 0) & (x < size) & (y >= 0) & (y < size) & (z >= 0) & (z < size)
            pos, u, E, mu = pos[inside], u[inside], E[inside], mu[inside]
            if return_first:
                primary = primary[inside]
            ijk = (pos / voxel_cm).astype(int)
            vox = (ijk[:, 0] * nyz + ijk[:, 1] * nz) + ijk[:, 2]   # flat voxel index

            # 2) real or virtual collision?
            real = rng.random(E.size) * rho_max < flat[vox]
            if return_first:
                firsts.append(pos[real & primary, 2])
                primary &= ~real

            # 3) for real collisions choose Compton vs photoelectric
            compton = real & (rng.random(E.size) < compton_fraction(E, mu))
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
            pos, u, E = pos[alive], u[alive], E[alive]
            if return_first:
                primary = primary[alive]

    voxel_mass = flat * voxel_cm**3                     # grams
    dose = np.divide(edep, voxel_mass, out=np.zeros_like(edep), where=voxel_mass > 0)
    dose = (dose / n_photons).reshape(density.shape)
    if return_first:
        f = np.concatenate(firsts) if firsts else np.array([])
        return dose, f
    return dose


def _timed_simulate(kwargs):
    t0 = time.perf_counter()
    dose = simulate(**kwargs)
    return dose, time.perf_counter() - t0


def simulate_many(jobs, workers=None):
    """Run several independent simulate() calls at once, one per CPU core.

    jobs: list of dicts of simulate() keyword arguments.
    Returns [(dose, seconds), ...] in the same order as jobs. Each job keeps its
    own seed, so the doses are identical to running the jobs one by one.

    The calling script must keep its work under `if __name__ == "__main__":`,
    because on macOS/Windows each worker process starts by re-importing it.
    """
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers <= 1:
        return [_timed_simulate(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_timed_simulate, jobs))
