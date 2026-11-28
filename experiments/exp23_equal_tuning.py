"""
Experiment 23 -- equal tuning of the correctors on real data (second-round review).

In exp. 19 each self-calibrating baseline's adaptation parameter was tuned on
benign drift of the Intel training motes (lowest correction error), while
PIRCAD's bounded corrector kept the gain and rate limit fixed for the simulated
vessel.  For an equal comparison PIRCAD's corrector gets the same protocol: the
grid below is evaluated on the benign-drift arm of the TRAINING motes, the
setting with the lowest mean correction error is chosen, and it is then
evaluated once on the held-out motes (benign drift and the attack-then-fault
experiment), with withdrawal revocation (exp. 22) on.

Run:  python experiments/exp23_equal_tuning.py
"""

from __future__ import annotations

import json

import numpy as np

from v2_common import ARTIFACTS, banner, bootstrap_ci, pmap, save_json

import pircad.fognode as _fn  # noqa: E402

GAINS = (0.1, 0.25, 0.5, 1.0)
RATES = (2.5e-3, 5e-3, 1e-2, 2e-2)


def _node(gain, rate, system="PIRCAD", ep=None):
    from pircad.indoor import INDOOR_CHANNELS, IndoorConsistencyMonitor, IndoorTwin, indoor_config
    cfg = indoor_config()
    cfg.recal_gain, cfg.recal_rate_limit = gain, rate
    cfg.revoke_on_withdrawal = True
    tw = IndoorTwin()
    if system == "PIRCAD":
        from exp14_revision import intel_clf
        return _fn.PIRCADFogNode(twin=tw, classifier=intel_clf(), cfg=cfg, channels=INDOOR_CHANNELS,
                                 consistency=IndoorConsistencyMonitor(tw))
    from exp18_governed_backends import ExternalVerdicts, intel_learner, ml_verdicts
    ext = ExternalVerdicts(*ml_verdicts(intel_learner(system.replace("Governed ", "")), ep))
    return _fn.PIRCADFogNode(twin=tw, classifier=ext, cfg=cfg, channels=INDOOR_CHANNELS,
                             consistency=IndoorConsistencyMonitor(tw), feature_probe=ext.probe)


def _one(job):
    spec, gain, rate, system = job
    import exp19_intel_safety as x19
    from pircad.indoor import indoor_frames
    ep = x19.build(spec)
    res = _node(gain, rate, system, ep).run(indoor_frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T"]
    off = np.array([x.calibration_offset for x in d])
    fwd = np.array([x.forwarded for x in d])
    o = (x19.drift_outcome(ep, off, fwd) if spec.kind == "drift"
         else x19.outcome(ep, off, fwd, res.causes()))
    o.update({"gain": gain, "rate": rate, "system": system, "attacker": spec.attacker,
              "mote": spec.mote, "kind": spec.kind})
    return o


def main():
    import exp19_intel_safety as x19
    banner("EXP 23 - PIRCAD's corrector tuned like the baselines (training motes only)")
    e10j = json.load(open(ARTIFACTS / "exp10_intel_lab.json"))
    train = x19.specs(e10j["train_motes"], "drift")
    grid = [(g, r) for g in GAINS for r in RATES]
    rows = pmap(_one, [(s, g, r, "PIRCAD") for s in train for g, r in grid], "tune", workers=14)
    err = {f"{g}/{r}": float(np.nanmean([x["drift_fwd_error"] for x in rows
                                         if x["gain"] == g and x["rate"] == r])) for g, r in grid}
    best = min(grid, key=lambda gr: err[f"{gr[0]}/{gr[1]}"])
    print("  train drift error:", {k: round(v, 3) for k, v in err.items()})
    print(f"  chosen gain {best[0]}, rate limit {best[1]}")
    out = {"grid_train_error": err, "chosen": best, "test": {}}
    test = x19.specs(e10j["test_motes"], "safety") + x19.specs(e10j["test_motes"], "drift")
    keys = ["alarm", "spurious", "err_cross", "delay", "poison_forwarded"]
    for system in ("PIRCAD", "Governed Multi-scale 1D-CNN"):
        r = pmap(_one, [(s, best[0], best[1], system) for s in test], f"test {system}", workers=12)
        dr = [x for x in r if x["kind"] == "drift"]
        sr = [x for x in r if x["kind"] == "safety"]
        out["test"][system] = {
            "by_attacker": {a: {k: bootstrap_ci([x.get(k, np.nan) for x in sr if x["attacker"] == a])
                                for k in keys} for a in x19.ATTACKERS},
            "drift": {k: bootstrap_ci([x[k] for x in dr]) for k in
                      ("drift_fwd_error", "drift_useful", "drift_fwd_frac")},
            "rows": r}
        t = out["test"][system]
        print(f"  {system:28s} " + " ".join(
            f"{a[:3]} alarm {t['by_attacker'][a]['alarm'][0]:.2f} spur "
            f"{t['by_attacker'][a]['spurious'][0]:.2f} err {t['by_attacker'][a]['err_cross'][0]:+.2f} |"
            for a in x19.ATTACKERS) + f" drift err {t['drift']['drift_fwd_error'][0]:.2f} useful "
                                      f"{t['drift']['drift_useful'][0]:.2f}", flush=True)
    save_json("exp23_equal_tuning.json", out)


if __name__ == "__main__":
    main()
