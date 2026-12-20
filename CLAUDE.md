# Context for Claude

Edwin (first-year CS, University of Waterloo) built this project with Claude to
show Dr. James Chow (Radiation Physics, UHN / Princess Margaret) for the 2027
T-CAIREM summer research program. It mirrors Chow's paper "Hybrid Artificial
Intelligence–Monte Carlo Methods for Radiotherapy Dose Calculation"
(Encyclopedia 2026, 6, 55).

Goal: Edwin should understand every part well enough to explain it to Chow,
even though he didn't write it all. When he asks about code, explain the
physics or ML intuition first, then the code. Keep explanations
beginner-friendly but precise. GUIDE.md is the walkthrough.

Layout: `mcdose/mc/` (physics, transport: the Monte Carlo), `mcdose/ai/` (unet,
data: the network and its inputs), `mcdose/phantom.py` + `metrics.py` (shared),
`scripts/01-06` (run in order), `learn/single_photon_mc.py` (minimal loop
version). Simplifications are listed in README "Limitations". Keep them honest
and don't overclaim clinical relevance.
