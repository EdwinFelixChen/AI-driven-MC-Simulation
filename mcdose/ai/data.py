"""What the network sees: turn a phantom + beam into input channels, and load a
dataset split ready for training or evaluation (numpy only)."""
import numpy as np

from ..phantom import N, SIZE, VOXEL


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


def load_split(path):
    z = np.load(path)
    rho = z["rho"].astype(np.float32)
    beams = [{"cx": b[0], "cy": b[1], "w": b[2]} for b in z["beam"]]
    X = np.stack([network_inputs(r, b) for r, b in zip(rho, beams)])
    return X, z["dose"].astype(np.float32), rho, beams
