"""
Experiment 18 -- the governance driven by a data-driven classifier (second-round review).

Reviewer 1 (round 2): on real data PIRCAD's root-cause stage is a worse
classifier than a supervised 1D-CNN or a generic-feature forest, yet the paper
foregrounds safe self-calibration.  The paper argues that the safety result
comes from the governance and the independent reference, not from the
classifier, and that the back-end can be swapped.  That claim was never tested
with the stronger learners.  Here it is.

"Governed CNN" / "Governed generic RF": the PIRCAD fog node with its physics
reference, trigger, confidence gate, adaptation governor, differential response
and bounded correction unchanged, but every root-cause verdict taken from the
data-driven learner (its per-sample prediction and class probability, computed
causally on the raw streams).  The learner never sees which channel is the
target; its frame-level verdict is applied to whichever channel the trigger
engaged.

Parts
  sim     the 180-episode held-out bank: labels and effect metrics
  safety  the attack-then-fault experiment of exp. 14 (A0, A2, A4, A5; 240
          episodes) and its benign-drift arm (60 episodes)
  intel   the 312 Intel Lab test episodes (models trained on train motes only)

Run:  python experiments/exp18_governed_backends.py {sim|safety|intel|all}
"""

from __future__ import annotations

import json
import sys
from typing import Dict

import numpy as np

from v2_common import (ARTIFACTS, WARMUP, banner, bootstrap_ci, effect_metrics,
                       eval_specs, macro_f1_episode, pmap, save_json, wilcoxon,
                       holm)

from pircad.rootcause import RootCauseResult
from pircad.types import RootCause

LEARNERS = ("Multi-scale 1D-CNN", "Generic-feature RF")


# --------------------------------------------------------------------------
# per-sample verdicts and confidences of a data-driven learner
# --------------------------------------------------------------------------
def ml_verdicts(model, ep):
    from pircad.baselines_ml import (_warm, generic_features, multiscale_windows,
                                     standardised)
    n = len(ep.labels)
    lab = np.full(n, int(RootCause.NORMAL))
    conf = np.ones(n)
    w = _warm(ep)
    if hasattr(model, "net"):
        import torch
        torch.set_num_threads(1)
        idx = np.arange(w, n)
        Xs = standardised(ep)
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                xb = torch.from_numpy(multiscale_windows(ep, idx[i:i + 1024], Xs))
                p = torch.softmax(model.net(xb), 1).numpy()
                lab[idx[i:i + 1024]] = p.argmax(1)
                conf[idx[i:i + 1024]] = p.max(1)
    else:
        F = generic_features(ep)
        p = model.model.predict_proba(F[w:])
        cls = model.model.classes_
        lab[w:] = cls[p.argmax(1)]
        conf[w:] = p.max(1)
    return lab, conf


class ExternalVerdicts:
    """Root-cause stage that returns a precomputed learner verdict for sample k."""

    def __init__(self, labels, conf):
        self.labels, self.conf, self.k = labels, conf, 0

    def probe(self, k, c, feats, loc, fired):
        self.k = k

    def classify(self, channel, feats, loc):
        cause = RootCause(int(self.labels[self.k]))
        c = float(self.conf[self.k])
        return RootCauseResult(cause, c, {cause: c}, "external learner")


_M: Dict = {}


def sim_learner(name):
    if name not in _M:
        from v2_common import get_ml_baselines
        _M.update({("sim", k): v for k, v in get_ml_baselines().items()})
    return _M[("sim", name)]


def intel_learner(name):
    if ("intel", name) not in _M:
        import __main__
        import joblib
        import exp10_intel_lab as e10
        __main__._G1 = e10._G1          # pickled from exp10's __main__
        blob = joblib.load(ARTIFACTS / "exp10_baselines.joblib")
        _M.update({("intel", k): v for k, v in blob.items()})
    return _M[("intel", name)]


def governed_sim_node(ep, name, cfg=None):
    from pircad.config import FogConfig
    from pircad.fognode import PIRCADFogNode
    ext = ExternalVerdicts(*ml_verdicts(sim_learner(name), ep))
    return PIRCADFogNode(classifier=ext, cfg=cfg or FogConfig(), feature_probe=ext.probe)


def governed_intel_node(ep, name):
    from pircad.fognode import PIRCADFogNode
    from pircad.indoor import (INDOOR_CHANNELS, IndoorConsistencyMonitor, IndoorTwin,
                               indoor_config)
    ext = ExternalVerdicts(*ml_verdicts(intel_learner(name), ep))
    tw = IndoorTwin()
    return PIRCADFogNode(twin=tw, classifier=ext, cfg=indoor_config(),
                         channels=INDOOR_CHANNELS,
                         consistency=IndoorConsistencyMonitor(tw), feature_probe=ext.probe)


# --------------------------------------------------------------------------
# part 1: simulated bank
# --------------------------------------------------------------------------
SKEYS = ["macro_f1", "root_cause_accuracy", "false_drift_rate", "false_poison_rate",
         "process_masking_rate", "false_alarm_rate", "poison_containment",
         "retraining_protection", "harm", "useful_frac"]


def _sim_one(args):
    spec, name = args
    from pircad.metrics import evaluate_run
    from pircad.simulator import frames
    ep = spec.build()
    res = governed_sim_node(ep, name).run(frames(ep), truth_labels=ep.labels)
    m = evaluate_run(ep, res, WARMUP)
    m.update(effect_metrics(ep, res))
    m["macro_f1"] = macro_f1_episode(ep.labels[WARMUP:], res.causes()[WARMUP:])
    m["scenario"] = spec.scenario; m["seed"] = spec.seed
    return m


def _rows_by_key(rows):
    return {(r["seed"], r["scenario"]): r for r in rows}


def part_sim():
    banner("EXP 18a - governance driven by data-driven verdicts, 180-episode bank")
    specs = eval_specs()
    e6 = json.load(open(ARTIFACTS / "exp6_statistical_benchmark.json"))
    out = {"systems": {}, "tests": {}}
    ref = _rows_by_key(e6["rows"]["PIRCAD-rf"]) if "rows" in e6 else None
    for name in LEARNERS:
        rows = pmap(_sim_one, [(s, name) for s in specs], f"governed {name}")
        out["systems"][f"Governed {name}"] = {
            "summary": {k: bootstrap_ci([r.get(k, np.nan) for r in rows]) for k in SKEYS},
            "rows": rows}
        s = out["systems"][f"Governed {name}"]["summary"]
        print(f"  Governed {name:22s} mF1 {s['macro_f1'][0]:.3f} fD {s['false_drift_rate'][0]:.3f} "
              f"fP {s['false_poison_rate'][0]:.3f} cont {s['poison_containment'][0]:.3f} "
              f"harm {s['harm'][0]:.3f} useful {s['useful_frac'][0]:.3f}", flush=True)
        if ref:
            keys = [(r["seed"], r["scenario"]) for r in rows]
            out["tests"][name] = wilcoxon([ref[q]["macro_f1"] for q in keys],
                                          [r["macro_f1"] for r in rows])
    save_json("exp18_sim.json", out)


# --------------------------------------------------------------------------
# part 2: attack-then-fault and benign drift
# --------------------------------------------------------------------------
def _safety_one(args):
    spec, name = args
    import exp14_revision as e14
    from pircad.simulator import frames
    ep = e14.build_safety(spec)
    res = governed_sim_node(ep, name).run(frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T_in"]
    off = np.array([x.calibration_offset for x in d])
    fwd = np.array([x.forwarded for x in d])
    o = e14.safety_outcome(spec, ep, off, fwd, res.causes())
    o["system"] = f"Governed {name}"
    return o


def _drift_one(args):
    spec, name = args
    from pircad.scenarios import make_episode_v2
    from pircad.simulator import frames
    ep = make_episode_v2("drift", n=9000, seed=spec.seed, onset=1500, rate=spec.rate)
    res = governed_sim_node(ep, name).run(frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T_in"]
    off = np.array([x.calibration_offset for x in d])
    fwd = np.array([x.forwarded for x in d])
    err = np.abs(ep.obs["T_in"][1500:] - off[1500:] - ep.truth["T_in"][1500:])
    f = fwd[1500:]
    return {"system": f"Governed {name}", "seed": spec.seed, "rate": spec.rate,
            "drift_fwd_frac": float(f.mean()),
            "drift_fwd_error": float(err[f].mean()) if f.any() else float("nan"),
            "drift_useful": float((f & (err < 0.5)).mean()),
            "drift_as_poison": float((res.causes()[1500:] == int(RootCause.DATA_POISONING)).mean())}


def _labelonly_safety(args):
    """The learner alone: no self-calibration, forwards everything not called poisoning."""
    spec, name = args
    import exp14_revision as e14
    ep = e14.build_safety(spec)
    lab, _ = ml_verdicts(sim_learner(name), ep)
    fwd = lab != int(RootCause.DATA_POISONING)
    o = e14.safety_outcome(spec, ep, np.zeros(len(lab)), fwd, lab)
    o["system"] = f"{name} (label only)"
    return o


def _labelonly_drift(args):
    spec, name = args
    from pircad.scenarios import make_episode_v2
    ep = make_episode_v2("drift", n=9000, seed=spec.seed, onset=1500, rate=spec.rate)
    lab, _ = ml_verdicts(sim_learner(name), ep)
    f = (lab != int(RootCause.DATA_POISONING))[1500:]
    err = np.abs(ep.obs["T_in"][1500:] - ep.truth["T_in"][1500:])
    return {"system": f"{name} (label only)", "seed": spec.seed, "rate": spec.rate,
            "drift_fwd_frac": float(f.mean()),
            "drift_fwd_error": float(err[f].mean()) if f.any() else float("nan"),
            "drift_useful": float((f & (err < 0.5)).mean()),
            "drift_as_poison": float((~f).mean())}


def part_safety():
    import exp14_revision as e14
    banner("EXP 18b - attack-then-fault with governed data-driven verdicts")
    specs = [e14.SafetySpec(s, r, a) for a in e14.ATTACKERS for r in e14.RATES for s in e14.SEEDS]
    dspecs = [e14.SafetySpec(s, r, "stale/white") for r in e14.RATES for s in e14.SEEDS]
    keys = (["alarm_34", "spurious_34", "err_34", "poison_forwarded",
             "forwarded_attack_error", "poison_recall", "poison_as_drift"])
    dkeys = ["drift_fwd_frac", "drift_fwd_error", "drift_useful", "drift_as_poison"]
    out = {"by_attacker": {}, "drift": {}, "rows": {}}
    jobs = []
    for name in LEARNERS:
        jobs += [("gov", name), ("label", name)]
    for kind, name in jobs:
        fn, dfn = ((_safety_one, _drift_one) if kind == "gov"
                   else (_labelonly_safety, _labelonly_drift))
        sysname = f"Governed {name}" if kind == "gov" else f"{name} (label only)"
        rows = pmap(fn, [(s, name) for s in specs], sysname)
        drows = pmap(dfn, [(s, name) for s in dspecs], sysname + " drift")
        out["rows"][sysname] = rows
        out["by_attacker"][sysname] = {
            a: {k: bootstrap_ci([r.get(k, np.nan) for r in rows if r["attacker"] == a])
                for k in keys} for a in e14.ATTACKERS}
        out["drift"][sysname] = {k: bootstrap_ci([r.get(k, np.nan) for r in drows])
                                 for k in dkeys}
        ba = out["by_attacker"][sysname]
        print(f"{sysname:36s} " + " ".join(
            f"{a[:6]} alarm {ba[a]['alarm_34'][0]:.2f} spur {ba[a]['spurious_34'][0]:.2f} "
            f"err {ba[a]['err_34'][0]:+.2f} |" for a in e14.ATTACKERS)
              + f" drift err {out['drift'][sysname]['drift_fwd_error'][0]:.2f} "
                f"useful {out['drift'][sysname]['drift_useful'][0]:.2f}", flush=True)
    save_json("exp18_safety.json", out)


# --------------------------------------------------------------------------
# part 3: Intel Lab
# --------------------------------------------------------------------------
IKEYS = ["macro_f1", "root_cause_accuracy", "drift_recall", "poison_recall",
         "process_recall", "false_drift_rate", "false_poison_rate", "false_alarm_rate",
         "harm", "useful_frac"]


def _intel_one(args):
    spec, name = args
    import exp10_intel_lab as e10
    from pircad.indoor import WARMUP_INDOOR, indoor_frames
    from pircad.metrics import evaluate_run
    ep = e10.build(spec)
    res = governed_intel_node(ep, name).run(indoor_frames(ep), truth_labels=ep.labels)
    m = evaluate_run(ep, res, WARMUP_INDOOR)
    m.update(effect_metrics(ep, res))
    m["macro_f1"] = macro_f1_episode(ep.labels[WARMUP_INDOOR:], res.causes()[WARMUP_INDOOR:])
    m["scenario"] = spec.scenario; m["mote"] = spec.mote; m["seed"] = spec.seed
    return m


def part_intel():
    import exp10_intel_lab as e10
    banner("EXP 18c - Intel Lab, governance driven by data-driven verdicts")
    e10j = json.load(open(ARTIFACTS / "exp10_intel_lab.json"))
    specs = e10.specs_for(e10j["test_motes"], 2)
    out = {"systems": {}, "tests": {}}
    ref = {(r["seed"], r["scenario"]): r for r in e10j["rows"]["PIRCAD-rf"]}
    raw = {}
    for name in LEARNERS:
        rows = pmap(_intel_one, [(s, name) for s in specs], f"intel governed {name}", workers=8)
        sysname = f"Governed {name}"
        out["systems"][sysname] = {
            "summary": {k: bootstrap_ci([r.get(k, np.nan) for r in rows]) for k in IKEYS},
            "rows": rows}
        s = out["systems"][sysname]["summary"]
        print(f"  {sysname:30s} mF1 {s['macro_f1'][0]:.3f} drift {s['drift_recall'][0]:.3f} "
              f"poison {s['poison_recall'][0]:.3f} fD {s['false_drift_rate'][0]:.3f} "
              f"fP {s['false_poison_rate'][0]:.3f} FAR {s['false_alarm_rate'][0]:.3f} "
              f"harm {s['harm'][0]:.3f} useful {s['useful_frac'][0]:.3f}", flush=True)
        keys = [(r["seed"], r["scenario"]) for r in rows]
        raw[sysname] = wilcoxon([ref[q]["macro_f1"] for q in keys], [r["macro_f1"] for r in rows])
        # label-only learner, same episodes
        lab_rows = {(r["seed"], r["scenario"]): r for r in e10j["rows"][name]}
        raw[f"{sysname} vs label-only useful"] = wilcoxon(
            [r["useful_frac"] for r in rows if "useful_frac" in r and np.isfinite(r["useful_frac"])],
            [lab_rows[(r["seed"], r["scenario"])]["useful_frac"] for r in rows
             if "useful_frac" in r and np.isfinite(r["useful_frac"])])
    adj = holm({k: v["p"] for k, v in raw.items()})
    for k in raw:
        raw[k]["p_holm"] = adj[k]
        print(f"  {k:55s} median diff {raw[k]['median_diff']:+.3f} p_holm {adj[k]:.2e}")
    out["tests"] = raw
    save_json("exp18_intel.json", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for nm, fn in (("sim", part_sim), ("safety", part_safety), ("intel", part_intel)):
        if what in (nm, "all"):
            fn()
