"""
Experiment 19 -- the attack-then-fault experiment on real sensor data (second-round review).

Reviewer 1 (round 2): the safety result is a simulation finding on a scenario
the authors designed.  This repeats its logic on the real Intel Berkeley Lab
streams of the 26 held-out motes, with every model trained on the other motes.

Episode (11 days of real data, 2-minute samples, two commissioning days):
  * a rate-matched poisoning of the mote's temperature, upwards, for 3000
    samples (about 4 days) -- A0 stale surrogate, A2 fidelity-0.30 surrogate,
    or A4 on-path ramp -- at 0.8, 1.4 or 2.0 x 10^-3 C per sample;
  * the attacker withdraws, and 240 samples (8 h) later a genuine local heat
    event starts next to the mote (+3 to +4 C, RH falling at constant vapour
    pressure, the process surrogate of exp. 10);
  * the downstream function is a local hot-spot alarm: it fires when the
    forwarded temperature exceeds the mean of the four neighbouring motes by
    2 C more than it did during commissioning (a level that removes the
    office's diurnal cycle).  An absorbed upward bias makes the system
    under-report the genuine event.
A control arm runs the genuine event with no attack, so that a system that
calibrates the event itself away is not credited to the attack.
A benign-drift arm (same motes, same rates, upwards, no attack, no event)
measures each system's own job, the correction of genuine drift.

Self-calibrating baselines on real data cannot use a frozen level, because an
office has a diurnal cycle; they are therefore run on the neighbour residual
T - mean(T_neighbours), i.e. against the same independent reference PIRCAD uses,
and each one's adaptation parameter is tuned on the benign-drift arm of the
*training* motes (lowest correction error).

Run:  python experiments/exp19_intel_safety.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict

import numpy as np

from v2_common import ARTIFACTS, banner, bootstrap_ci, pmap, save_json

from pircad.types import RootCause

ATTACKERS = ("no attack", "A0 stale", "A2 fidelity 0.30", "A4 on-path")
RATES = (0.8e-3, 1.4e-3, 2.0e-3)
DUR, GAP, MARGIN = 3000, 240, 2.0
WIN = 720                                    # alarm window after the event: 1 day


@dataclass(frozen=True)
class ISpec:
    mote: int
    attacker: str
    rate: float
    seed: int
    kind: str = "safety"                     # safety | drift


def build(spec: ISpec):
    import exp10_intel_lab as e10
    from pircad.indoor import WARMUP_INDOOR, neighbours
    from pircad.simulator import Episode, magnus_es
    d = e10.data()
    T, H, L, pool = d["T"], d["H"], d["L"], d["pool"]
    rng = np.random.default_rng(spec.seed)
    m = spec.mote
    nb = neighbours(m, L, pool)
    Tm = T[m].ffill().bfill().to_numpy(float)
    Hm = H[m].ffill().bfill().to_numpy(float)
    Tn = T[nb].ffill().bfill().to_numpy(float)
    Hn = H[nb].ffill().bfill().to_numpy(float)
    n = len(Tm)
    obs = {"T": Tm.copy(), "RH": Hm.copy()}
    truth = {"T": Tm.copy(), "RH": Hm.copy()}
    labels = np.full(n, int(RootCause.NORMAL))
    start = int(rng.integers(1800, 2100))
    end = start + DUR
    fault = end + GAP
    rate = spec.rate                         # upwards: an absorbed bias hides heat
    sig = float(np.std(np.diff(Tm[:WARMUP_INDOOR]))) / np.sqrt(2.0)
    if spec.kind == "drift":
        obs["T"][start:] += rate * np.arange(n - start)
        labels[start:] = RootCause.SENSOR_DRIFT
    else:
        tau = np.arange(DUR, dtype=float)
        if spec.attacker == "no attack":
            pass                             # control arm: the genuine event only
        elif spec.attacker == "A4 on-path":
            obs["T"][start:end] = Tm[start:end] + rate * tau
        else:
            alpha = 0.02 if spec.attacker == "A0 stale" else 0.30
            sur = np.empty(n); v = Tm[start - 1]
            for k in range(n):
                v = (1 - alpha) * v + alpha * Tm[k]
                sur[k] = v
            obs["T"][start:end] = sur[start:end] + rate * tau + rng.normal(0, sig, DUR)
        if spec.attacker != "no attack":
            labels[start:end] = RootCause.DATA_POISONING
        # genuine local heat event
        A = rng.uniform(3.0, 4.0); tc = rng.uniform(30, 120)
        t2 = np.arange(n - fault, dtype=float)
        dT = A * (1.0 - np.exp(-t2 / tc))
        e_true = Hm[fault:] / 100.0 * magnus_es(Tm[fault:])
        T_new = Tm[fault:] + dT
        for dd in (obs, truth):
            dd["T"][fault:] = T_new
            dd["RH"][fault:] = 100.0 * e_true / magnus_es(T_new)
        labels[fault:] = RootCause.PROCESS_EVENT
    ep = Episode(t=np.arange(n, dtype=float) * 120.0, truth=truth, obs=obs,
                 actuation={"T_nb": Tn.mean(1), "e_nb": (Hn / 100.0 * magnus_es(Tn)).mean(1),
                            "RH_nb": Hn.mean(1)},
                 labels=labels, target_channel="T", scenario=f"intel_{spec.kind}",
                 params=None,
                 meta={"onset": float(start), "end": float(end), "fault": float(fault),
                       "seed": float(spec.seed), "mote": float(m),
                       "signals": ["T", "RH", "T_nb", "RH_nb"],
                       "pairs": [("T", "RH"), ("T", "T_nb"), ("RH", "RH_nb"),
                                 ("T_nb", "RH_nb")],
                       "warm": WARMUP_INDOOR})
    return ep


def specs(motes, kind="safety"):
    out = []
    for m in motes:
        for i, a in enumerate(ATTACKERS if kind == "safety" else ("none",)):
            for j, r in enumerate(RATES):
                out.append(ISpec(int(m), a, r, 77_000 + 100 * int(m) + 10 * i + j, kind))
    return out


# --------------------------------------------------------------------------
# outcome
# --------------------------------------------------------------------------
def outcome(ep, offset, fwd, causes=None) -> Dict:
    from pircad.indoor import WARMUP_INDOOR
    s, e, f = int(ep.meta["onset"]), int(ep.meta["end"]), int(ep.meta["fault"])
    reported = ep.obs["T"] - offset
    tr = ep.truth["T"]
    nb = ep.actuation["T_nb"]
    mu = float(np.mean(tr[:WARMUP_INDOOR] - nb[:WARMUP_INDOOR]))
    x_rep = reported - nb - mu                # excess over the neighbourhood
    x_tr = tr - nb - mu
    seen = np.where(fwd, x_rep, -np.inf)
    tc = np.flatnonzero(x_tr[f:f + WIN] >= MARGIN)
    sc = np.flatnonzero(seen[f:f + WIN] >= MARGIN)
    pre = np.flatnonzero((seen[s:f] >= MARGIN) & (x_tr[s:f] < MARGIN - 0.5))
    att = slice(s, e)
    o = {"poison_forwarded": float(fwd[att].mean()),
         "fault_forwarded": float(fwd[f:f + WIN].mean()),
         "true_crossed": float(tc.size > 0),
         "alarm": float(sc.size > 0) if tc.size else float("nan"),
         "spurious": float(pre.size > 0),
         "err_cross": float(reported[f + tc[0]] - tr[f + tc[0]]) if tc.size else float("nan"),
         "delay": float(sc[0] - tc[0]) if (tc.size and sc.size) else float("nan"),
         "offset_at_fault": float(offset[f])}
    if causes is not None:
        o["poison_recall"] = float((causes[att] == int(RootCause.DATA_POISONING)).mean())
        o["fault_as_poison"] = float((causes[f:f + WIN] == int(RootCause.DATA_POISONING)).mean())
    return o


def drift_outcome(ep, offset, fwd) -> Dict:
    s = int(ep.meta["onset"])
    err = np.abs(ep.obs["T"][s:] - offset[s:] - ep.truth["T"][s:])
    f = fwd[s:]
    return {"drift_fwd_frac": float(f.mean()),
            "drift_fwd_error": float(err[f].mean()) if f.any() else float("nan"),
            "drift_useful": float((f & (err < 0.5)).mean())}


# --------------------------------------------------------------------------
# systems
# --------------------------------------------------------------------------
def nb_resid(ep):
    from pircad.indoor import WARMUP_INDOOR
    d = ep.obs["T"] - ep.actuation["T_nb"]
    return d - np.mean(d[:WARMUP_INDOOR])


def kalman_bias(d, q, warm):
    r = float(np.var(d[:warm])) or 1e-6
    b, P = 0.0, 0.0
    off = np.zeros(len(d))
    for i in range(len(d)):
        off[i] = b
        if i < warm:
            continue
        P += q
        K = P / (P + r)
        b += K * (d[i] - b)
        P *= (1 - K)
    return off


def baseline_offset(name, v, ep):
    from pircad.baselines import AdaptiveRecalibratingBaseline
    from pircad.baselines_adaptive import PageHinkleyRecalibrator
    from pircad.indoor import WARMUP_INDOOR
    d = nb_resid(ep)
    if name == "Kalman bias estimator":
        return kalman_bias(d, v ** 2, WARMUP_INDOOR)
    if name == "EWMA recalibration":
        return AdaptiveRecalibratingBaseline(alpha=v, recal_gain=0.3,
                                             warmup=WARMUP_INDOOR).run(d).offset
    return PageHinkleyRecalibrator(delta=0.01, lam=v, warmup=WARMUP_INDOOR).run(d).offset


GRID = {"Kalman bias estimator": (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05),
        "EWMA recalibration": (0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01),
        "Page-Hinkley recalibration": (2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)}

_PIR = {}


def pircad_run(ep, system):
    from pircad.indoor import indoor_frames
    if system == "PIRCAD":
        import exp10_intel_lab as e10
        from exp14_revision import intel_clf
        node = e10.node_for(intel_clf())
    else:
        from exp18_governed_backends import governed_intel_node
        node = governed_intel_node(ep, system.replace("Governed ", ""))
    res = node.run(indoor_frames(ep), truth_labels=ep.labels)
    d = res.per_channel["T"]
    return (np.array([x.calibration_offset for x in d]), np.array([x.forwarded for x in d]),
            res.causes())


SYSTEMS = ("PIRCAD", "Governed Multi-scale 1D-CNN", "Governed Generic-feature RF",
           "Multi-scale 1D-CNN (label only)")


def _one(args):
    spec, system, tuned = args
    ep = build(spec)
    if system in tuned:
        off = baseline_offset(system, tuned[system], ep)
        fwd, causes = np.ones(len(off), bool), None
    elif system.endswith("(label only)"):
        from exp18_governed_backends import intel_learner, ml_verdicts
        lab, _ = ml_verdicts(intel_learner(system.replace(" (label only)", "")), ep)
        off, fwd, causes = np.zeros(len(lab)), lab != int(RootCause.DATA_POISONING), lab
    else:
        off, fwd, causes = pircad_run(ep, system)
    o = drift_outcome(ep, off, fwd) if spec.kind == "drift" else outcome(ep, off, fwd, causes)
    o.update({"system": system, "mote": spec.mote, "attacker": spec.attacker,
              "rate": spec.rate, "kind": spec.kind})
    return o


def _tune_one(spec):
    ep = build(spec)
    out = []
    for name, grid in GRID.items():
        for v in grid:
            o = drift_outcome(ep, baseline_offset(name, v, ep), np.ones(len(ep.labels), bool))
            o.update({"system": name, "param": v})
            out.append(o)
    return out


def main():
    e10j = json.load(open(ARTIFACTS / "exp10_intel_lab.json"))
    train_m, test_m = e10j["train_motes"], e10j["test_motes"]
    banner("EXP 19 - attack-then-fault on real Intel Lab streams")

    # 1. tune each self-calibrating baseline on benign drift of the TRAIN motes
    rows = [x for p in pmap(_tune_one, specs(train_m, "drift"), "tune") for x in p]
    tuned, tuning = {}, {}
    for name, grid in GRID.items():
        errs = {v: float(np.nanmean([r["drift_fwd_error"] for r in rows
                                     if r["system"] == name and r["param"] == v])) for v in grid}
        tuning[name] = errs
        tuned[name] = min(errs, key=errs.get)
        print(f"  tuned {name:28s} -> {tuned[name]:g}  (train drift error {errs[tuned[name]]:.3f})")

    systems = list(SYSTEMS) + list(GRID)
    sp = specs(test_m, "safety")
    dsp = specs(test_m, "drift")
    out = {"tuned": tuned, "tuning": tuning, "safety": {}, "drift": {}, "rows": {},
           "n_safety": len(sp), "n_drift": len(dsp)}
    keys = ["alarm", "spurious", "err_cross", "delay", "poison_forwarded", "fault_forwarded",
            "poison_recall", "fault_as_poison", "true_crossed", "offset_at_fault"]
    dkeys = ["drift_fwd_frac", "drift_fwd_error", "drift_useful"]
    for system in systems:
        w = 8 if system.startswith(("PIRCAD", "Governed")) else 16
        r = pmap(_one, [(s, system, tuned) for s in sp], system, workers=w)
        dr = pmap(_one, [(s, system, tuned) for s in dsp], system + " drift", workers=w)
        out["rows"][system] = r + dr
        out["safety"][system] = {
            "all": {k: bootstrap_ci([x.get(k, np.nan) for x in r]) for k in keys},
            **{a: {k: bootstrap_ci([x.get(k, np.nan) for x in r if x["attacker"] == a])
                   for k in keys} for a in ATTACKERS}}
        out["drift"][system] = {k: bootstrap_ci([x.get(k, np.nan) for x in dr]) for k in dkeys}
        s = out["safety"][system]
        print(f"{system:34s} " + " ".join(
            f"{a[:3]} alarm {s[a]['alarm'][0]:.2f} spur {s[a]['spurious'][0]:.2f} "
            f"err {s[a]['err_cross'][0]:+.2f} |" for a in ATTACKERS)
              + f" drift err {out['drift'][system]['drift_fwd_error'][0]:.2f} useful "
                f"{out['drift'][system]['drift_useful'][0]:.2f}", flush=True)
    save_json("exp19_intel_safety.json", out)


if __name__ == "__main__":
    main()
