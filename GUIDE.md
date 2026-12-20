# Guide: understanding every part of mc-dose

Read this alongside the code, roughly in this order. Each section ends with a
"say it in one sentence" line. If you can say all of those out loud, you can
talk about the project.

---

## 0. The problem (why any of this exists)

Radiotherapy aims beams of radiation at a tumour. Before treatment, the team
needs to know the **dose**, meaning the energy absorbed per kilogram (Gy =
J/kg), in every small cube (**voxel**) of the patient. Tumour voxels should get
a high dose and healthy organs a low one.

- **Fast analytical algorithms** use approximations that break down in
  lung, bone and air.
- **Monte Carlo** simulates individual photons with real physics. It's the most
  accurate, but it needs millions of photons and minutes of compute.
- **Adaptive radiotherapy** re-plans while the patient is on the couch, which
  gives you about 10–15 minutes. Full MC is too slow for that.
- **Hybrid idea:** train a neural network on MC results so it predicts dose in
  seconds, then use MC to check it whenever the network might be wrong.

> One sentence: *MC is accurate but slow, AI is fast but can be wrong in unfamiliar situations, so the AI does the fast work and MC checks it when needed.*

---

## 1. Monte Carlo transport (`learn/single_photon_mc.py`, then `mcdose/mc/transport.py`)

### 1a. How far does a photon go? (exponential sampling)
In a material with attenuation coefficient μ (units 1/cm), the chance a photon
travels further than x without interacting is e^(−μx). To sample a distance,
draw a uniform random r in (0,1) and set **s = −ln(r)/μ**. This is
*inverse-transform sampling*: invert the cumulative distribution.

μ depends on energy (lower-energy photons are absorbed more easily). The
values come from NIST's XCOM table for water, interpolated in log-log space.

### 1b. What happens when it interacts?
At 1.25 MeV in water, about 99.8% of interactions are **Compton scattering**:
the photon hits an electron, gives it some energy, and continues at an angle
with less energy. The rest is **photoelectric absorption**, where the photon is
absorbed completely. Compton becomes less dominant at low energy (about 83% at
50 keV), which is why scattered photons eventually get absorbed.

The probability of Compton is μ_compton/μ_total. μ_compton comes from the
**Klein–Nishina** formula, the quantum-mechanical cross-section for a photon
scattering off a free electron.

### 1c. Which angle and energy after a Compton scatter?
`sample_compton` draws from the Klein–Nishina distribution using **rejection
sampling**: propose a value from a simpler distribution, then accept it with a
probability that corrects toward the true one. The physics is
E' = E / (1 + (E/0.511)(1 − cos θ)). High-energy photons mostly scatter
forward; low-energy ones scatter in all directions.

`rotate` turns the old direction into a new one, given the scattering angle θ
and a random azimuth φ around the old direction.

### 1d. Where does the energy go?
The electron that Compton knocks loose gets E(1−ε). We deposit that energy **in
the voxel where it happened**. Real electrons travel a few mm to cm first,
and that's the biggest simplification here (see the Limitations section of the
README). Dose = deposited energy / voxel mass.

### 1e. Woodcock (delta) tracking: the trick for mixed tissue
With lung and bone, μ changes from voxel to voxel. The exact way would be to
compute every voxel boundary the photon crosses. Woodcock's trick:
1. Pretend everything has the **maximum** density and sample a step with that μ.
2. At the stopping point, accept a **real** interaction with probability
   ρ(here)/ρ_max. Otherwise it's a **virtual** collision and the photon
   keeps going unchanged.

This gives exactly the right distribution. Intuition: thin out a fast Poisson
process and you get a slower one. In lung (ρ ≈ 0.25), most stops are virtual,
so photons travel further.

### 1f. Vectorisation
`transport.py` holds arrays of positions, directions and energies for
200,000 photons and updates them all at once, removing dead photons with
boolean masks. `np.add.at` adds energy to voxels correctly even when many
photons hit the same voxel. This is roughly 50–100× faster than the loop version.

### 1g. Validation (`scripts/01_validate_mc.py`)
Before trusting the engine, compare against something known exactly:
unscattered photons must follow Beer–Lambert, e^(−μz). They do, to within
~0.1%, in water and through lung slabs, which also tests the Woodcock code.
Energy is conserved.

> One sentence: *Each photon takes exponentially distributed steps, Compton-scatters or is absorbed according to Klein–Nishina and NIST data, and Woodcock tracking handles mixed tissue; I validated it against Beer–Lambert.*

---

## 2. The dataset (`mcdose/phantom.py`, `mcdose/ai/data.py`, `scripts/02_make_dataset.py`)

- **Phantom:** a 16 cm water cube in 32³ voxels (5 mm each) with 1–4 random
  lung (0.20–0.35 g/cm³) or bone (1.6–1.9 g/cm³) spheres or boxes.
- **Beam:** a square parallel field of 2–8 cm entering from the top.
- **Label:** MC dose, multiplied by field area (dose per unit fluence), so the
  network doesn't have to learn the trivial "bigger field, less dose per photon".
- **Noise:** training cases use 10⁶ photons, so they're noisy (~4% voxel error).
  Test references use 32× more photons (~1%). MC noise falls as 1/√N, so
  32× the photons gives about 5.7× less noise.
- **Out-of-distribution (OOD) set:** wider fields and more inserts than the
  network ever saw. This tests the paper's warning that AI degrades outside
  its training distribution (Section 3.1).

> One sentence: *I generated about 800 random phantom/beam cases with my MC, kept the training labels cheap and noisy, and held out clean references plus a deliberately unfamiliar set.*

---

## 3. The 3D U-Net (`mcdose/ai/unet.py`, `scripts/03_train_unet.py`)

**Inputs (3 channels, each 32³):**
1. Density.
2. Beam mask: 1 for voxels directly under the field.
3. Radiological depth: density summed along the beam, i.e. how much
   "water-equivalent" material the beam has crossed. This hands the network
   a piece of physics it would otherwise have to learn (*physics-informed
   input*).

**Architecture.** The encoder repeatedly convolves and halves the resolution
(32→16→8→4) to learn broad context, such as where the beam is and what's in
its way. The decoder upsamples back to 32³. **Skip connections** concatenate
each encoder level into the matching decoder level, so fine details (sharp
field edges) aren't lost. This is the structure in Figure 4 of the paper, minus
the attention gates.

**Training.** MSE loss. Key point: when targets are noisy, minimising squared
error makes the network learn the **expected** (average) dose. So a network
trained on noisy MC can be *less* noisy than its own training data. That's
the "low-statistics MC" idea in the paper's ref. 29. Augmentation: mirror x and
y, since the physics doesn't care.

**MC dropout.** Dropout randomly zeroes channels. Leave it on at prediction
time and run the network 100 times. Where the answers disagree, the model is
unsure. That spread approximates *model uncertainty* (paper Section 4,
"Uncertainty Quantification").

> One sentence: *A 3D U-Net takes density, beam and radiological depth and outputs the 3D dose; MC dropout gives a voxel-wise uncertainty map.*

---

## 4. Evaluation and the hybrid loop (`scripts/04_hybrid_eval.py`, `mcdose/metrics.py`)

- **MAE (% of max dose):** average absolute error over voxels above 10% of max.
- **Gamma pass rate:** the standard clinical comparison. A voxel passes if a
  nearby predicted voxel matches in dose within 3% **and** position within
  5 mm, combined as
  √((ΔD/3%)² + (Δr/5 mm)²) ≤ 1. Clinics use 3%/3 mm or finer, but with 5 mm
  voxels and no interpolation, 3%/5 mm is the honest choice here.
- **Uncertainty score per case:** the mean MC-dropout spread in the predicted
  high-dose region. It never looks at the answer, so it would work on a real
  new patient.
- **Hybrid rule:** if uncertainty > the 80th percentile of in-distribution
  cases, rerun MC (10⁷ photons). Report how many cases get flagged, how much
  error drops, and whether uncertainty actually correlates with error
  (Spearman rank correlation).

**What to look for in your results** (report them honestly, whatever they are):
- Is AI error far below the noise of a 10⁶-photon MC run (~4%)? If so, the
  denoising effect is real.
- Are OOD cases flagged more often than test cases? That's the point of
  uncertainty.
- Is the Spearman correlation clearly positive? If it's weak, say so. MC
  dropout is known to be imperfect, and deep ensembles are the usual
  comparison. A known weakness you can explain is better than a hidden one.
- Speed: milliseconds for AI vs seconds for MC.

---

## 5. Questions Dr. Chow might ask, and how to answer them

**"Why not just use EGSnrc?"** Building my own engine made me understand
sampling, cross-sections and tracking. For real work, I'd use EGSnrc/DOSXYZnrc
or GATE/Geant4, since they're validated and transport electrons.

**"What's the biggest physical limitation?"** No electron transport: I use the
kerma approximation. That removes the build-up region and makes lung
interfaces wrong, because in real lung, electrons travel further and the dose
on the beam axis drops. That's exactly where AI models and analytical
algorithms have the most trouble.

**"Why does the network beat the noisy MC it was trained on?"** MSE training
on noisy targets converges to the conditional mean, so the noise averages out
across many training cases.

**"How would you make it clinically meaningful?"** Use CT-derived phantoms
(HU → density and material), a realistic linac spectrum and phase space,
electron transport, a finer grid with 3%/3 mm or 2%/2 mm gamma, and region-level
selective MC recalculation where uncertainty is high.

**"What would you want to do in the lab this summer?"** For example: test
whether uncertainty estimates (MC dropout vs deep ensembles) actually flag
cases where predictions fail, or move to region-level selective MC
recalculation. Both are open questions he raises in Sections 3.1 and 4.
