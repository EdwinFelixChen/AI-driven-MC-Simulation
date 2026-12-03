"""Ways to compare a predicted dose with the Monte Carlo reference."""
import numpy as np


def mae_percent(pred, ref, threshold=0.1):
    """Mean absolute dose difference, as % of the max reference dose,
    over voxels receiving more than `threshold` x max dose."""
    dmax = ref.max()
    region = ref > threshold * dmax
    return 100 * np.abs(pred - ref)[region].mean() / dmax


def gamma_pass_rate(pred, ref, voxel_cm, dose_pct=3.0, dta_cm=0.5,
                    threshold=0.1, search_cm=1.0):
    """Global 3D gamma pass rate (%), brute-force search on the voxel grid.

    A reference voxel passes if some nearby predicted voxel is close in BOTH
    dose and position: min over neighbours of
        sqrt((dose diff / (dose_pct% of max))^2 + (distance / dta)^2) <= 1.
    Note: with 5 mm voxels and no interpolation, 3%/5 mm is the finest
    meaningful criterion here (clinics usually report 3%/3 mm or 2%/2 mm).
    """
    dmax = ref.max()
    dd = dose_pct / 100 * dmax
    r = int(round(search_cm / voxel_cm))
    region = ref > threshold * dmax
    best = np.full(ref.shape, np.inf)
    padded = np.pad(pred, r, mode="edge")
    n = ref.shape[0]
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                dist = voxel_cm * np.sqrt(i * i + j * j + k * k)
                if dist > search_cm:
                    continue
                shifted = padded[r + i:r + i + n, r + j:r + j + n, r + k:r + k + n]
                g2 = ((shifted - ref) / dd) ** 2 + (dist / dta_cm) ** 2
                best = np.minimum(best, g2)
    return 100 * (best[region] <= 1).mean()
