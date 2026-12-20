# mc-dose: a small hybrid AI + Monte Carlo dose calculator

A from-scratch, laptop-sized version of the **hybrid AI–Monte Carlo** idea for
radiotherapy dose calculation:

1. A **photon Monte Carlo (MC) engine** simulates radiation transport through 3D
   voxel phantoms containing water, lung and bone. This is the slow, physically
   grounded ground truth.
2. A **3D U-Net** learns to predict the MC dose from the anatomy and the beam in
   milliseconds.
3. **MC-dropout uncertainty** decides when the network shouldn't be trusted,
   and those cases fall back to a fresh MC calculation.

This mirrors the framework described in J. C. L. Chow, *Hybrid Artificial
Intelligence–Monte Carlo Methods for Radiotherapy Dose Calculation*,
Encyclopedia 2026, 6, 55: AI as a fast surrogate trained on MC data, with MC
kept as the reference for verification, guided by uncertainty quantification.

![Monte Carlo validation](figures/mc_validation.png)

## Quick start

```bash
pip install -r requirements.txt
python scripts/01_validate_mc.py     # physics checks + figure (~10 s)
python scripts/02_make_dataset.py    # MC training data (~35 min on a laptop)
python scripts/03_train_unet.py      # train the U-Net (~20 min CPU, ~2 min GPU)
python scripts/04_hybrid_eval.py     # accuracy, uncertainty, hybrid fallback
```

Start with `learn/single_photon_mc.py`: the whole Monte Carlo method in ~100
readable lines, one photon at a time.

## How it works

**Monte Carlo transport** (`mcdose/mc/transport.py`). Each photon's free path is
sampled from an exponential distribution with the material's attenuation
coefficient (NIST XCOM data for water). At each interaction the photon either
Compton scatters, with angle and energy sampled from the Klein–Nishina
distribution, or is absorbed by the photoelectric effect. Non-uniform phantoms
use **Woodcock (delta) tracking**: photons step as if everything had the
maximum density, and each stop is accepted as a real interaction with
probability ρ(voxel)/ρ_max. All photons in a batch are transported at once with
numpy.

**Validation** (`scripts/01_validate_mc.py`):

| Check | Result |
|---|---|
| Primary attenuation in water vs exp(−μz), 2–20 cm | agrees within 0.1% |
| Same check through water / lung / water slabs | agrees within 0.1% |
| Energy conservation | deposited + escaped = incident |

**Dataset** (`scripts/02_make_dataset.py`). 800 random 16 cm phantoms (1–4
lung or bone spheres or boxes) with random square fields from 2 to 8 cm. The
training doses use 10⁶ photons, so they are deliberately noisy. Test references
use 3.2×10⁷ photons (about 1% voxel noise). A separate **out-of-distribution**
set uses wider fields (9–12 cm) and more inserts, to test whether the
uncertainty estimate notices unfamiliar inputs.

**Network** (`mcdose/ai/unet.py`). A 3D U-Net with 3 input channels: density, a
beam mask, and **radiological depth** (density integrated along the beam, a
cheap physics-informed feature). It is trained with MSE loss, so on noisy MC
targets it learns the average dose, which means it also denoises. Dropout
stays on at inference: 100 passes give a mean (the prediction) and a standard
deviation (the uncertainty).

**Hybrid evaluation** (`scripts/04_hybrid_eval.py`). For each case it reports
mean absolute dose difference, a 3D gamma pass rate (3%/5 mm), and the
uncertainty. Cases whose uncertainty exceeds the 80th percentile of
in-distribution cases are recomputed with MC.

## Results

<!-- paste results/results.md here after running 04_hybrid_eval.py -->
*Run the pipeline and paste `results/results.md` here.*

## Limitations (deliberate simplifications)

- **No electron transport.** Secondary electrons deposit energy where they are
  created (the kerma approximation). So there is no build-up region, and dose
  at lung/bone interfaces is sharper than in reality. EGSnrc/DOSXYZnrc transport
  electrons explicitly.
- **Materials are water at different densities.** That's reasonable where
  Compton scattering dominates, but it ignores bone's higher photoelectric
  absorption at low energies.
- **Monoenergetic 1.25 MeV parallel beam** (about Co-60). There is no linac
  head model, energy spectrum or beam divergence (that's what BEAMnrc
  phase-space files provide).
- **Coarse 5 mm grid**, so gamma is reported at 3%/5 mm instead of the clinical
  3%/3 mm or 2%/2 mm.
- Uncertainty triggers MC per **case**. The paper's framework also describes
  **region-level** selective recalculation, which is a natural next step.

## Possible extensions

Electron transport (condensed history), a real 6 MV spectrum, CT-derived
phantoms, attention-gated U-Net, deep ensembles vs MC dropout, region-level
selective MC recalculation, and physics-informed loss terms.
