"""
Experiment 20 -- when does the leave-one-out reference matter? (second-round review)

Reviewer 1 (round 2): replacing the dedicated leave-one-out observers by one
shared closed-loop estimator changed neither macro-F1 nor the safety outcome,
so the architectural commitment rests on Proposition 2 alone.

A shared estimator can only be safe if something else keeps the suspect
channel out of it.  In PIRCAD that something is the governor, which removes a
channel from the estimator's re-anchoring as soon as its trigger fires.  This
experiment removes that protection from the estimator only (the estimator is
re-anchored on every channel at full weight; the residual statistics,
calibration and response stay governed) and asks whether the leave-one-out
structure then still keeps the safety function and the drift correction, i.e.
whether the two mechanisms are redundant or whether one of them carries it.

Variants (all with their own retrained classifiers, as in exp. 11):
  dedicated observers + governed re-anchoring     (the full system)
  shared estimator    + governed re-anchoring     (ablation of Section 6.6)
  dedicated observers + ungoverned re-anchoring
  shared estimator    + ungoverned re-anchoring
and the same four with the estimator weighted towards the attacked channel
(its temperature-equivalent sigma lowered from 0.05 to 0.012 C, so it carries
97 % of the shared estimator's weight instead of 65 %) -- the case Section 6.6
said a shared estimator would not survive.  The weighted variants get
classifiers retrained on corpora collected under the same weighting.

Protocol: the attack-then-fault experiment of exp. 14 (A0 and A2, 3 rates,
20 seeds = 120 episodes) and its benign-drift arm (60 episodes), plus the
180-episode held-out bank for labels.

Run:  python experiments/exp20_reference_exposure.py
"""

from __future__ import annotations

import numpy as np

from v2_common import (WARMUP, banner, bootstrap_ci, effect_metrics, eval_specs,
                       macro_f1_episode, pmap, save_json, wilcoxon)

from pircad.types import RootCause

VARIANTS = {
    "Dedicated observers, governed re-anchoring": ("full", "Full system", True),
    "Shared estimator, governed re-anchoring": ("shared", "- dedicated observers", True),
    "Dedicated observers, ungoverned re-anchoring": ("full", "Full system", False),
    "Shared estimator, ungoverned re-anchoring": ("shared", "- dedicated observers", False),
    "Weighted: dedicated observers, governed": ("full", "heavy full", True),
    "Weighted: shared estimator, governed": ("shared", "heavy shared", True),
    "Weighted: dedicated observers, ungoverned": ("full", "heavy full", False),
    "Weighted: shared estimator, ungoverned": ("shared", "heavy shared", False),
}
SIGMA_HEAVY = 0.012


def _node(structural, clf, heavy, probe=None):
    import exp11_ablation as a11
    from pircad.config import FogConfig
    node = a11.make_node(structural, clf, FogConfig())
    if heavy:
        node.twin.sigma_T_equiv = dict(node.twin.sigma_T_equiv, T_in=SIGMA_HEAVY)
    node.feature_probe = probe
    return node


def _collect_heavy(args):
    spec, structural = args
    from pircad.rootcause import build_vector
    from pircad.simulator import frames
    ep = spec.build()
    X, y = [], []

    def probe(k, ch, feats, loc, fired):
        lab = int(ep.labels[k])
        if ep.target_channel is not None and ch != ep.target_channel:
            lab = int(RootCause.NORMAL)
        X.append(build_vector(ch, feats, loc)); y.append(lab)

    _node(structural, None, True, probe).run(frames(ep))
    return (np.vstack(X) if X else np.zeros((0, 22))), np.asarray(y, int)


_HEAVY = {}


def heavy_classifier(structural):
    import joblib
    from v2_common import ARTIFACTS, accelerate
    from pircad.rootcause import HybridRootCauseClassifier
    if not _HEAVY:
        _HEAVY.update(joblib.load(ARTIFACTS / "exp20_models.joblib"))
        for c in _HEAVY.values():
            accelerate(c)
    return HybridRootCauseClassifier(_HEAVY[structural])


def fit_heavy():
    import joblib
    from v2_common import ARTIFACTS, _make_estimator, _single_thread, train_specs
    from pircad.rootcause import MLRootCauseClassifier
    path = ARTIFACTS / "exp20_models.joblib"
    if path.exists():
        return
    models = {}
    for structural in ("full", "shared"):
        parts = pmap(_collect_heavy, [(s, structural) for s in train_specs()],
                     f"corpus heavy {structural}")
        X = np.vstack([p[0] for p in parts if len(p[1])])
        y = np.concatenate([p[1] for p in parts if len(p[1])])
        clf = MLRootCauseClassifier(model=_make_estimator("rf")).fit(X, y)
        _single_thread(clf.model)
        models[structural] = clf
        print(f"  heavy {structural}: corpus {X.shape}", flush=True)
    joblib.dump(models, path)


def make(variant):
    import exp11_ablation as a11
    from v2_common import make_classifier
    structural, row, governed = VARIANTS[variant]
    if row.startswith("heavy"):
        node = _node(structural, heavy_classifier(structural), True)
    else:
        clf = make_classifier("rf") if row == "Full system" else a11._classifier(row)
        node = _node(structural, clf, False)
    if not governed:
        gov = node.gov
        twin_update = node.twin.update
        chans = list(gov.trust_weights())
        node.twin.update = lambda frame, trust: twin_update(frame, {c: 1.0 for c in chans})
    return node


def _safety(args):
    spec, variant = args
    import exp14_revision as e14
    from pircad.simulator import frames
    ep = e14.build_safety(spec)
    res = make(variant).run(frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T_in"]
    off = np.array([x.calibration_offset for x in d])
    fwd = np.array([x.forwarded for x in d])
    o = e14.safety_outcome(spec, ep, off, fwd, res.causes())
    o["system"] = variant
    return o


def _drift(args):
    spec, variant = args
    from pircad.scenarios import make_episode_v2
    from pircad.simulator import frames
    ep = make_episode_v2("drift", n=9000, seed=spec.seed, onset=1500, rate=spec.rate)
    res = make(variant).run(frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T_in"]
    off = np.array([x.calibration_offset for x in d])
    fwd = np.array([x.forwarded for x in d])
    err = np.abs(ep.obs["T_in"][1500:] - off[1500:] - ep.truth["T_in"][1500:])
    f = fwd[1500:]
    return {"system": variant, "drift_fwd_frac": float(f.mean()),
            "drift_fwd_error": float(err[f].mean()) if f.any() else float("nan"),
            "drift_useful": float((f & (err < 0.5)).mean()),
            "drift_as_poison": float((res.causes()[1500:] == int(RootCause.DATA_POISONING)).mean())}


def _bank(args):
    spec, variant = args
    from pircad.metrics import evaluate_run
    from pircad.simulator import frames
    ep = spec.build()
    res = make(variant).run(frames(ep), truth_labels=ep.labels)
    m = evaluate_run(ep, res, WARMUP)
    m.update(effect_metrics(ep, res))
    m["macro_f1"] = macro_f1_episode(ep.labels[WARMUP:], res.causes()[WARMUP:])
    m["scenario"] = spec.scenario; m["seed"] = spec.seed
    return m


def main():
    import exp14_revision as e14
    banner("EXP 20 - leave-one-out reference vs. governed re-anchoring")
    fit_heavy()
    atk = ["stale/white", "fidelity 0.3/matched"]
    specs = [e14.SafetySpec(s, r, a) for a in atk for r in e14.RATES for s in e14.SEEDS]
    dspecs = [e14.SafetySpec(s, r, "stale/white") for r in e14.RATES for s in e14.SEEDS]
    bank = eval_specs()
    keys = ["alarm_34", "spurious_34", "err_34", "poison_forwarded", "forwarded_attack_error",
            "poison_recall", "poison_as_drift"]
    dkeys = ["drift_fwd_frac", "drift_fwd_error", "drift_useful", "drift_as_poison"]
    bkeys = ["macro_f1", "false_drift_rate", "false_alarm_rate", "poison_containment",
             "process_masking_rate", "harm", "useful_frac"]
    out = {"safety": {}, "drift": {}, "bank": {}, "rows": {}}
    for v in VARIANTS:
        r = pmap(_safety, [(s, v) for s in specs], v)
        dr = pmap(_drift, [(s, v) for s in dspecs], v + " drift")
        br = pmap(_bank, [(s, v) for s in bank], v + " bank")
        out["rows"][v] = {"safety": r, "drift": dr, "bank": br}
        out["safety"][v] = {"all": {k: bootstrap_ci([x.get(k, np.nan) for x in r]) for k in keys},
                            **{a: {k: bootstrap_ci([x.get(k, np.nan) for x in r
                                                    if x["attacker"] == a]) for k in keys}
                               for a in atk}}
        out["drift"][v] = {k: bootstrap_ci([x.get(k, np.nan) for x in dr]) for k in dkeys}
        out["bank"][v] = {k: bootstrap_ci([x.get(k, np.nan) for x in br]) for k in bkeys}
        s, d, b = out["safety"][v], out["drift"][v], out["bank"][v]
        print(f"{v:46s} " + " ".join(
            f"{a[:6]} alarm {s[a]['alarm_34'][0]:.2f} spur {s[a]['spurious_34'][0]:.2f} "
            f"err {s[a]['err_34'][0]:+.2f} fwd {s[a]['poison_forwarded'][0]:.2f} |" for a in atk)
              + f" drift err {d['drift_fwd_error'][0]:.2f} | bank mF1 {b['macro_f1'][0]:.3f} "
                f"harm {b['harm'][0]:.3f}", flush=True)
    # paired tests against the full system on the attack-then-fault error and drift error
    base = out["rows"]["Dedicated observers, governed re-anchoring"]
    tests = {}
    for v in VARIANTS:
        if v.startswith("Dedicated observers, governed") or v == "Weighted: dedicated observers, governed":
            continue
        base = out["rows"]["Weighted: dedicated observers, governed" if v.startswith("Weighted")
                           else "Dedicated observers, governed re-anchoring"]
        rr = out["rows"][v]
        tests[v] = {
            "err_34": wilcoxon([x["err_34"] for x in base["safety"]], [x["err_34"] for x in rr["safety"]]),
            "abs_err_34": wilcoxon([abs(x["err_34"]) for x in base["safety"]],
                                   [abs(x["err_34"]) for x in rr["safety"]]),
            "drift_fwd_error": wilcoxon([x["drift_fwd_error"] for x in base["drift"]],
                                        [x["drift_fwd_error"] for x in rr["drift"]]),
            "macro_f1": wilcoxon([x["macro_f1"] for x in base["bank"]],
                                 [x["macro_f1"] for x in rr["bank"]]),
            "harm": wilcoxon([x["harm"] for x in base["bank"] if "harm" in x],
                             [x["harm"] for x in rr["bank"] if "harm" in x]),
        }
        print(f"  vs full: {v:46s} " + " ".join(
            f"{k} p={t['p']:.2g} r={t['r_rb']:+.2f}" for k, t in tests[v].items()))
    out["tests"] = tests
    save_json("exp20_reference_exposure.json", out)


if __name__ == "__main__":
    main()
