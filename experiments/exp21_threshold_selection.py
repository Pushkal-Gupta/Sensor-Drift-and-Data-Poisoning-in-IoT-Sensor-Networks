"""
Experiment 21 -- choosing the confidence threshold from data (second-round review).

Reviewer 1 (round 2): the threshold 0.62 was fixed in the original prototype
and is shown to be a monotone trade-off on real data, which makes it a
deployment decision rather than a validated default.

This experiment states a selection rule in advance and validates it out of
sample.  The 26 held-out Intel Lab motes are split at random (seed 0) into a
calibration half and an evaluation half; the root-cause models are those of
exp. 10, trained on the other 25 motes and never refitted.  On the calibration
motes the rule picks the threshold with the highest macro-F1 among those whose
false-drift rate (poisoning absorbed as drift, the error that defeats the
safety function) is at most 0.01.  The chosen threshold is then compared with
the default 0.62 on the evaluation motes, paired by episode.

Run:  python experiments/exp21_threshold_selection.py
"""

from __future__ import annotations

import json

import numpy as np

from v2_common import ARTIFACTS, banner, bootstrap_ci, pmap, save_json, wilcoxon

GRID = (0.50, 0.62, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MAX_FALSE_DRIFT = 0.01
KEYS = ["macro_f1", "false_drift_rate", "false_poison_rate", "false_alarm_rate",
        "drift_recall", "poison_recall", "process_recall", "harm", "useful_frac"]


def main():
    import exp10_intel_lab as e10
    from exp14_revision import _thr_intel
    banner("EXP 21 - confidence threshold selected on calibration motes")
    e10j = json.load(open(ARTIFACTS / "exp10_intel_lab.json"))
    test_m = np.array(e10j["test_motes"])
    perm = np.random.default_rng(0).permutation(len(test_m))
    cal_m = sorted(int(m) for m in test_m[perm[: len(test_m) // 2]])
    ev_m = sorted(int(m) for m in test_m[perm[len(test_m) // 2:]])
    specs = e10.specs_for(test_m.tolist(), 2)
    cal = [s for s in specs if s.mote in cal_m]
    ev = [s for s in specs if s.mote in ev_m]
    out = {"calibration_motes": cal_m, "evaluation_motes": ev_m, "grid": list(GRID),
           "rule": f"max macro-F1 s.t. false-drift <= {MAX_FALSE_DRIFT}",
           "calibration": {}, "evaluation": {}, "rows": {}}
    for thr in GRID:
        rows = pmap(_thr_intel, [(s, thr) for s in specs], f"thr {thr}", workers=12)
        out["rows"][f"{thr:.2f}"] = rows
        for name, part in (("calibration", cal_m), ("evaluation", ev_m)):
            rr = [r for r in rows if r["seed"] in {s.seed for s in (cal if name == "calibration" else ev)}]
            out[name][f"{thr:.2f}"] = {k: bootstrap_ci([r.get(k, np.nan) for r in rr]) for k in KEYS}
        c, e = out["calibration"][f"{thr:.2f}"], out["evaluation"][f"{thr:.2f}"]
        print(f"  thr {thr:.2f} | cal mF1 {c['macro_f1'][0]:.3f} fD {c['false_drift_rate'][0]:.4f} "
              f"fP {c['false_poison_rate'][0]:.3f} | eval mF1 {e['macro_f1'][0]:.3f} "
              f"fD {e['false_drift_rate'][0]:.4f} fP {e['false_poison_rate'][0]:.3f}", flush=True)
    ok = [t for t in GRID if out["calibration"][f"{t:.2f}"]["false_drift_rate"][0] <= MAX_FALSE_DRIFT]
    chosen = max(ok, key=lambda t: out["calibration"][f"{t:.2f}"]["macro_f1"][0])
    out["chosen"] = chosen
    ev_seeds = {s.seed for s in ev}
    a = {r["seed"]: r for r in out["rows"][f"{chosen:.2f}"] if r["seed"] in ev_seeds}
    b = {r["seed"]: r for r in out["rows"]["0.62"] if r["seed"] in ev_seeds}
    ks = sorted(a)
    out["tests_vs_default"] = {k: wilcoxon([a[q].get(k, np.nan) for q in ks], [b[q].get(k, np.nan) for q in ks])
                               for k in ("macro_f1", "false_poison_rate", "false_drift_rate",
                                         "drift_recall", "harm")}
    print(f"  chosen threshold {chosen:.2f}")
    for k, t in out["tests_vs_default"].items():
        print(f"    eval {k:18s} chosen vs 0.62 median diff {t['median_diff']:+.4f} "
              f"p {t['p']:.2g} r {t['r_rb']:+.2f}")
    save_json("exp21_threshold_selection.json", out)


if __name__ == "__main__":
    main()
