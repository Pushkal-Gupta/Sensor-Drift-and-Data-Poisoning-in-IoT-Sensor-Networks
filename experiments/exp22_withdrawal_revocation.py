"""
Experiment 22 -- revoking a correction when the "drift" vanishes (second-round review).

Sections 6.4 and 6.9 found PIRCAD's one structural failure: an on-path (A4)
ramp is necessarily labelled drift (Proposition 1) and corrected, and when the
attacker withdraws the correction stays in place, so the next genuine event is
misreported (simulation: +4.8 C; real data: the alarm missed in 54 % of
episodes).

Benign ageing cannot disappear abruptly.  FogConfig.revoke_on_withdrawal adds
one rule, fixed before this experiment was run: if a channel carries a standing
correction of at least 6 residual sigmas, and over two consecutive 8-sample
windows the median residual jumps against the correction by at least 70 % of
it and settles within 30 % (+3 sigma) of -offset, the correction is revoked and
a security alert is raised.  Everything else is unchanged.

Evaluated, with the rule on:
  sim safety   attack-then-fault, A0/A2/A4/A5, 240 episodes + benign drift (60)
  sim bank     180 held-out episodes (labels and effect) + false revocations
  intel safety attack-then-fault on real data (exp. 19), PIRCAD and governed CNN
  intel bank   312 Intel test episodes + false revocations

Run:  python experiments/exp22_withdrawal_revocation.py
"""

from __future__ import annotations

import json

import numpy as np

from v2_common import ARTIFACTS, banner, bootstrap_ci, eval_specs, pmap, save_json, wilcoxon

import pircad.fognode as _fn  # noqa: E402

_orig_init = _fn.PIRCADFogNode.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    self.cfg.revoke_on_withdrawal = True


_fn.PIRCADFogNode.__init__ = _init     # every node built in this process uses the rule


def _call(job):
    """Run fn(item) in a worker that has imported this module (so the rule is on)."""
    fn, item = job
    return fn(item)


def run(fn, items, desc, workers=None):
    kw = {} if workers is None else {"workers": workers}
    return pmap(_call, [(fn, it) for it in items], desc, **kw)


# --------------------------------------------------------------------------
def _revocations_sim(spec):
    import exp14_revision as e14
    from pircad.simulator import frames
    ep = spec.build()
    node = e14.node_for("PIRCAD")
    node.run(frames(ep), truth_labels=ep.labels)
    return {"scenario": spec.scenario, "seed": spec.seed, "n_revoked": len(node.revocations)}


def _revocations_intel(spec):
    import exp10_intel_lab as e10
    from exp14_revision import intel_clf
    from pircad.indoor import indoor_frames
    ep = e10.build(spec)
    node = e10.node_for(intel_clf())
    node.run(indoor_frames(ep), truth_labels=ep.labels)
    return {"scenario": spec.scenario, "seed": spec.seed, "n_revoked": len(node.revocations)}


def _revocations_drift_sim(spec):
    from pircad.scenarios import make_episode_v2
    from pircad.simulator import frames
    import exp14_revision as e14
    ep = make_episode_v2("drift", n=9000, seed=spec.seed, onset=1500, rate=spec.rate)
    node = e14.node_for("PIRCAD")
    node.run(frames(ep), truth_labels=ep.labels)
    return len(node.revocations)


def _revocations_drift_intel(spec):
    import exp10_intel_lab as e10
    import exp19_intel_safety as x19
    from exp14_revision import intel_clf
    from pircad.indoor import indoor_frames
    ep = x19.build(spec)
    node = e10.node_for(intel_clf())
    node.run(indoor_frames(ep), truth_labels=ep.labels)
    return len(node.revocations)


def main():
    import exp10_intel_lab as e10
    import exp14_revision as e14
    import exp18_governed_backends as e18
    import exp19_intel_safety as x19
    banner("EXP 22 - withdrawal revocation")
    out = {}

    # ---- simulation: safety ------------------------------------------------
    specs = [e14.SafetySpec(s, r, a) for a in e14.ATTACKERS for r in e14.RATES for s in e14.SEEDS]
    dspecs = [e14.SafetySpec(s, r, "stale/white") for r in e14.RATES for s in e14.SEEDS]
    keys = ["alarm_34", "spurious_34", "err_34", "poison_forwarded"]
    old = json.load(open(ARTIFACTS / "exp14_safety.json"))
    sim = {}
    for system, fn, dfn in (("PIRCAD", e14._run_variant, e14._drift_variant),
                            ("Governed Multi-scale 1D-CNN", e18._safety_one, e18._drift_one)):
        arg = "PIRCAD" if system == "PIRCAD" else "Multi-scale 1D-CNN"
        r = run(fn, [(s, arg) for s in specs], f"sim {system}")
        dr = run(dfn, [(s, arg) for s in dspecs], f"sim drift {system}")
        sim[system] = {"by_attacker": {a: {k: bootstrap_ci([x[k] for x in r if x["attacker"] == a])
                                           for k in keys} for a in e14.ATTACKERS},
                       "drift": {k: bootstrap_ci([x[k] for x in dr]) for k in
                                 ("drift_fwd_error", "drift_useful", "drift_fwd_frac")},
                       "rows": r}
        if system == "PIRCAD":
            base = {(x["seed"], x["rate"], x["attacker"]): x for x in old["rows"]["PIRCAD"]}
            a4 = [x for x in r if x["attacker"] == "A4 on-path"]
            sim[system]["test_A4_abs_err"] = wilcoxon(
                [abs(base[(x["seed"], x["rate"], x["attacker"])]["err_34"]) for x in a4],
                [abs(x["err_34"]) for x in a4])
        ba = sim[system]["by_attacker"]
        print(f"  {system:28s} " + " ".join(
            f"{a[:6]} alarm {ba[a]['alarm_34'][0]:.2f} spur {ba[a]['spurious_34'][0]:.2f} "
            f"err {ba[a]['err_34'][0]:+.2f} |" for a in e14.ATTACKERS)
              + f" drift err {sim[system]['drift']['drift_fwd_error'][0]:.2f}", flush=True)
    out["sim_safety"] = sim

    # ---- false revocations: every episode without a withdrawal -------------
    rb = run(_revocations_sim, eval_specs(), "sim bank revocations")
    rd = run(_revocations_drift_sim, dspecs, "sim drift revocations")
    e10j = json.load(open(ARTIFACTS / "exp10_intel_lab.json"))
    ispecs = e10.specs_for(e10j["test_motes"], 2)
    ri = run(_revocations_intel, ispecs, "intel bank revocations", workers=12)
    idr = x19.specs(e10j["test_motes"], "drift")
    rid = run(_revocations_drift_intel, idr, "intel drift revocations", workers=12)
    out["false_revocations"] = {
        "sim_bank_episodes_with_revocation": int(sum(x["n_revoked"] > 0 for x in rb)),
        "sim_bank_n": len(rb),
        "sim_bank_by_scenario": {sc: int(sum(x["n_revoked"] > 0 for x in rb if x["scenario"] == sc))
                                 for sc in sorted({x["scenario"] for x in rb})},
        "sim_drift9000_with_revocation": int(sum(v > 0 for v in rd)), "sim_drift9000_n": len(rd),
        "intel_bank_episodes_with_revocation": int(sum(x["n_revoked"] > 0 for x in ri)),
        "intel_bank_n": len(ri),
        "intel_bank_by_scenario": {sc: int(sum(x["n_revoked"] > 0 for x in ri if x["scenario"] == sc))
                                   for sc in sorted({x["scenario"] for x in ri})},
        "intel_drift_with_revocation": int(sum(v > 0 for v in rid)), "intel_drift_n": len(rid),
    }
    print("  false revocations:", json.dumps(out["false_revocations"]), flush=True)

    # ---- bank metrics with the rule on (labels must not change) ------------
    bank = run(e14._thr_sim, [(s, 0.62) for s in eval_specs()], "sim bank")
    ibank = run(e14._thr_intel, [(s, 0.62) for s in ispecs], "intel bank", workers=12)
    e6 = json.load(open(ARTIFACTS / "exp6_statistical_benchmark.json"))
    ref6 = {(x["seed"], x["scenario"]): x for x in e6["rows"]["PIRCAD-rf"]}
    ref10 = {(x["seed"], x["scenario"]): x for x in e10j["rows"]["PIRCAD-rf"]}
    out["bank"] = {
        "sim": {k: bootstrap_ci([x.get(k, np.nan) for x in bank]) for k in
                ("macro_f1", "false_drift_rate", "false_poison_rate", "harm", "useful_frac")},
        "intel": {k: bootstrap_ci([x.get(k, np.nan) for x in ibank]) for k in
                  ("macro_f1", "false_drift_rate", "false_poison_rate", "harm", "useful_frac")},
        "sim_test_macro_f1": wilcoxon([ref6[(x["seed"], x["scenario"])]["macro_f1"] for x in bank],
                                      [x["macro_f1"] for x in bank]),
        "intel_test_macro_f1": wilcoxon([ref10[(x["seed"], x["scenario"])]["macro_f1"] for x in ibank],
                                        [x["macro_f1"] for x in ibank]),
    }
    print(f"  sim bank mF1 {out['bank']['sim']['macro_f1'][0]:.3f} | intel bank mF1 "
          f"{out['bank']['intel']['macro_f1'][0]:.3f} harm {out['bank']['intel']['harm'][0]:.3f}",
          flush=True)

    # ---- real-data safety ----------------------------------------------------
    sp = x19.specs(e10j["test_motes"], "safety")
    tuned = json.load(open(ARTIFACTS / "exp19_intel_safety.json"))["tuned"]
    ikeys = ["alarm", "spurious", "err_cross", "delay", "poison_forwarded", "fault_forwarded"]
    intel = {}
    for system in ("PIRCAD", "Governed Multi-scale 1D-CNN"):
        r = run(x19._one, [(s, system, tuned) for s in sp], f"intel {system}", workers=12)
        dr = run(x19._one, [(s, system, tuned) for s in idr], f"intel drift {system}", workers=12)
        intel[system] = {"by_attacker": {a: {k: bootstrap_ci([x.get(k, np.nan) for x in r
                                                              if x["attacker"] == a]) for k in ikeys}
                                         for a in x19.ATTACKERS},
                         "drift": {k: bootstrap_ci([x[k] for x in dr]) for k in
                                   ("drift_fwd_error", "drift_useful")},
                         "rows": r + dr}
        ba = intel[system]["by_attacker"]
        print(f"  intel {system:28s} " + " ".join(
            f"{a[:3]} alarm {ba[a]['alarm'][0]:.2f} spur {ba[a]['spurious'][0]:.2f} "
            f"err {ba[a]['err_cross'][0]:+.2f} |" for a in x19.ATTACKERS)
              + f" drift err {intel[system]['drift']['drift_fwd_error'][0]:.2f}", flush=True)
    out["intel_safety"] = intel
    save_json("exp22_withdrawal_revocation.json", out)


if __name__ == "__main__":
    main()
