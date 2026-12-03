"""Random voxel phantoms and beams for building a training set."""
import numpy as np

N = 32          # voxels per side
VOXEL = 0.5     # cm  -> 16 cm cube
SIZE = N * VOXEL

LUNG = (0.20, 0.35)   # g/cm^3 range
BONE = (1.60, 1.90)


def _grid():
    c = (np.arange(N) + 0.5) * VOXEL
    return np.meshgrid(c, c, c, indexing="ij")


def random_phantom(rng, n_inserts=(1, 4), bone=BONE, lung=LUNG):
    """Water cube with a few random lung/bone spheres or boxes inside."""
    x, y, z = _grid()
    rho = np.ones((N, N, N))
    for _ in range(rng.integers(n_inserts[0], n_inserts[1] + 1)):
        lo, hi = lung if rng.random() < 0.5 else bone
        value = rng.uniform(lo, hi)
        centre = rng.uniform(3, SIZE - 3, 3)
        if rng.random() < 0.5:   # sphere
            r = rng.uniform(1.0, 3.5)
            mask = (x - centre[0])**2 + (y - centre[1])**2 + (z - centre[2])**2 < r**2
        else:                    # axis-aligned box
            half = rng.uniform(0.75, 3.0, 3)
            mask = ((abs(x - centre[0]) < half[0]) & (abs(y - centre[1]) < half[1])
                    & (abs(z - centre[2]) < half[2]))
        rho[mask] = value
    return rho


def random_beam(rng, width=(2.0, 8.0)):
    """Square parallel photon field entering the top face (z = 0)."""
    return {"cx": rng.uniform(5, SIZE - 5), "cy": rng.uniform(5, SIZE - 5),
            "w": rng.uniform(*width)}


def network_inputs(rho, beam):
    """The 3 input channels the U-Net sees.

    0: density (scaled)
    1: beam mask - 1 for voxels directly under the field, else 0
    2: radiological depth - density integrated along the beam direction
       (a cheap physics feature: how much 'water-equivalent' material the
       beam has crossed to reach each voxel)
    """
    c = (np.arange(N) + 0.5) * VOXEL
    x, y = np.meshgrid(c, c, indexing="ij")
    half = beam["w"] / 2
    in_field = (abs(x - beam["cx"]) < half) & (abs(y - beam["cy"]) < half)
    mask = np.repeat(in_field[:, :, None], N, axis=2).astype(np.float32)
    rad_depth = np.cumsum(rho, axis=2) * VOXEL - 0.5 * rho * VOXEL
    return np.stack([rho / 2.0, mask, rad_depth / SIZE]).astype(np.float32)
