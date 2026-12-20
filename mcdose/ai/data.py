"""Load a dataset split and build the network inputs (numpy only)."""
import numpy as np

from .phantom import network_inputs


def load_split(path):
    z = np.load(path)
    rho = z["rho"].astype(np.float32)
    beams = [{"cx": b[0], "cy": b[1], "w": b[2]} for b in z["beam"]]
    X = np.stack([network_inputs(r, b) for r, b in zip(rho, beams)])
    return X, z["dose"].astype(np.float32), rho, beams
