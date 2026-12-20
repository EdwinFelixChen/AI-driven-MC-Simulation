"""Analyse the per-case results from 04_hybrid_eval.py.

Reads results/per_case.json and answers:
  1. Does AI error depend on beam width?
  2. Does the MC fallback fix the cases it flags?
  3. Did the uncertainty catch the worst cases? Which bad cases slipped through?
  4. What did the hybrid cost (how many MC reruns)?
If results/baseline/per_case.json exists, it also prints before -> after.

Writes results/analysis.md and figures/error_vs_width.png.
Usage: python scripts/05_analyze_results.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASELINE = RESULTS / "baseline" / "per_case.json"


def load(path):
    rows = json.loads(Path(path).read_text())
    return [r for r in rows if r["split"] == "test"], [r for r in rows if r["split"] == "ood"]


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def summary(test, ood):
    """The headline numbers, used for the before -> after comparison."""
    return {
        "In-dist AI MAE (%)": mean(test, "mae"),
        "In-dist AI gamma (%)": mean(test, "gamma"),
        "OOD AI MAE (%)": mean(ood, "mae"),
        "OOD AI gamma (%)": mean(ood, "gamma"),
        "In-dist hybrid MAE (%)": mean(test, "hybrid_mae"),
        "OOD hybrid MAE (%)": mean(ood, "hybrid_mae"),
        "Cases sent to MC (%)": 100 * mean(test + ood, "flagged"),
    }


def flag_threshold(results_dir, test):
    """The uncertainty cutoff 04 used. Read from settings.json if 04 saved it;
    otherwise recompute it the same way 04 does (80th percentile of the
    in-distribution uncertainties)."""
    path = Path(results_dir) / "settings.json"
    if path.exists():
        s = json.loads(path.read_text())
        return s["flag_threshold"], s["flag_pct"], "from settings.json"
    return float(np.percentile([r["uncertainty"] for r in test], 80)), 80.0, "recomputed"


test, ood = load(RESULTS / "per_case.json")
thr, pct, source = flag_threshold(RESULTS, test)
# "Bad" case cutoff for section 3: AI MAE above the in-distribution 80th percentile
bad_cut = np.percentile([r["mae"] for r in test], 80)
out = ["# Analysis of per-case results", "",
       "## Settings and error thresholds", "",
       f"- **Flag threshold: uncertainty > {thr:.2f}** (the {pct:.0f}th percentile of "
       f"in-distribution uncertainty; {source}). Cases above it are sent to Monte Carlo.",
       f"- **'Bad' case threshold: AI MAE > {bad_cut:.2f}%** (the 80th percentile of "
       "in-distribution AI MAE). Used in section 3 to judge whether flagging caught the bad cases.",
       "- **MAE** = mean |prediction - reference| as % of the max reference dose, measured only "
       "in voxels receiving > 10% of the max dose.",
       "- **Gamma** = global 3% / 5 mm pass rate over the same > 10% region "
       "(on this 5 mm grid it is effectively a pure 3% dose test).",
       "- **Clinical reference point: ~3%** dose agreement. "
       f"Cases with AI MAE below 3%: {sum(r['mae'] < 3 for r in test)}/{len(test)} in-dist, "
       f"{sum(r['mae'] < 3 for r in ood)}/{len(ood)} OOD.", ""]

# 1. Beam width vs AI error (in-distribution only, so the comparison is fair)
out += ["## 1. AI error by beam width (in-distribution)", "",
        "| Beam width | Cases | AI MAE (%) | AI gamma (%) | Uncertainty |", "|---|---|---|---|---|"]
for lo, hi in [(2, 4), (4, 6), (6, 8.01)]:
    s = [r for r in test if lo <= r["w"] < hi]
    out.append(f"| {lo}-{hi:.0f} cm | {len(s)} | {mean(s, 'mae'):.2f} | {mean(s, 'gamma'):.1f} | "
               f"{mean(s, 'uncertainty'):.2f} |")
r_w = np.corrcoef([r["w"] for r in test], [r["mae"] for r in test])[0, 1]
out += ["", f"Correlation between beam width and AI error: {r_w:.2f} "
        "(negative = narrow beams are worse).", ""]

# 2. Does the fallback fix what it flags?
out += ["## 2. Flagged vs not flagged", "",
        "| Set | Flagged? | Cases | AI MAE (%) | After hybrid (%) |", "|---|---|---|---|---|"]
for name, rows in [("In-dist", test), ("OOD", ood)]:
    for f in [True, False]:
        s = [r for r in rows if r["flagged"] == f]
        out.append(f"| {name} | {'yes' if f else 'no'} | {len(s)} | {mean(s, 'mae'):.2f} | "
                   f"{mean(s, 'hybrid_mae'):.2f} |")
out.append("")

# 3. Did the uncertainty catch the bad cases?
# "Bad" = AI error above the in-distribution 80th percentile (same 80% as the flag rule).
allr = test + ood
worst = sorted(allr, key=lambda r: -r["mae"])[:12]
missed = [r for r in allr if r["mae"] > bad_cut and not r["flagged"]]
wasted = [r for r in allr if r["flagged"] and r["mae"] < np.median([x["mae"] for x in test])]
out += ["## 3. Did the uncertainty catch the bad cases?", "",
        f"'Bad' = AI MAE above {bad_cut:.2f}% (in-distribution 80th percentile). "
        f"'Caught' = uncertainty above the flag threshold ({thr:.2f}).", "",
        "| Set | Cases | Bad cases | Caught (flagged) | Missed (not flagged) |", "|---|---|---|---|---|"]
for name, rows in [("In-dist", test), ("OOD", ood), ("Total", allr)]:
    b = [r for r in rows if r["mae"] > bad_cut]
    out.append(f"| {name} | {len(rows)} | {len(b)} | {sum(r['flagged'] for r in b)} | "
               f"{sum(not r['flagged'] for r in b)} |")
out += ["",
        f"- Of the 12 worst AI cases, {sum(r['flagged'] for r in worst)} were flagged.",
        f"- Flagged cases with below-median error (wasted MC runs): {len(wasted)}", ""]
if missed:
    out += ["Missed cases (bad, but uncertainty below the threshold):", "",
            "| Split | Case | Beam width (cm) | AI MAE (%) | Uncertainty | Below threshold by |",
            "|---|---|---|---|---|---|"]
    out += [f"| {r['split']} | {r['case']} | {r['w']:.1f} | {r['mae']:.2f} | {r['uncertainty']:.2f} | "
            f"{thr - r['uncertainty']:.2f} |" for r in sorted(missed, key=lambda r: -r["mae"])]
    out.append("")

# 4. Cost
t_mc = [r["t_mc"] for r in allr if "t_mc" in r]
out += ["## 4. Cost", "",
        f"- {sum(r['flagged'] for r in allr)} of {len(allr)} cases sent to Monte Carlo"
        + (f", median {np.median(t_mc):.1f} s each." if t_mc else "."), ""]

# 5. Before -> after, if a baseline exists
if BASELINE.exists():
    b_test, b_ood = load(BASELINE)
    before = {"Flag threshold": flag_threshold(BASELINE.parent, b_test)[0], **summary(b_test, b_ood)}
    after = {"Flag threshold": thr, **summary(test, ood)}
    out += ["## 5. Compared with baseline (results/baseline/)", "",
            "| Metric | Baseline | Now | Change |", "|---|---|---|---|"]
    out += [f"| {k} | {before[k]:.2f} | {after[k]:.2f} | {after[k] - before[k]:+.2f} |" for k in before]
    out.append("")

text = "\n".join(out)
print(text)
(RESULTS / "analysis.md").write_text(text + "\n")

# Figure: AI error vs beam width, coloured by whether it was flagged
fig, ax = plt.subplots(figsize=(5.5, 4))
for rows, label, marker in [(test, "in-distribution", "o"), (ood, "out-of-distribution", "^")]:
    w = [r["w"] for r in rows]
    mae = [r["mae"] for r in rows]
    c = ["tab:red" if r["flagged"] else "tab:blue" for r in rows]
    ax.scatter(w, mae, c=c, marker=marker, s=22, label=label)
ax.scatter([], [], c="tab:red", label="flagged → MC")
ax.scatter([], [], c="tab:blue", label="trusted AI")
ax.set(xlabel="Beam width (cm)", ylabel="AI error: MAE (% of max dose)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "error_vs_width.png", dpi=130)
print("saved results/analysis.md and figures/error_vs_width.png")
