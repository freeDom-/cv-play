"""Bounded offline experimentation and feedback inside durable training iterations."""
from collections import Counter
import math

from .hypotheses import HypothesisScheduler
from .mechanics import MechanicsStore


def experiment_phase(profile, environment, factory, goal, previous=None):
    """Test candidate hypotheses on separate resettable instances.

    Experimental outcomes are not skill evidence. Promotion remains the
    responsibility of the existing paired native-reward evaluation gate.
    """
    stagnant = previous is not None and previous.get("promoted") is None
    scheduler = HypothesisScheduler(profile)
    discovered = scheduler.discover(environment, factory, limit=4, trials=2)
    result = scheduler.run(environment, factory, limit=8 if stagnant else 4)
    report = dict(discovered=discovered, trials=result["executed"],
                  statuses=dict(Counter(h["status"] for h in result["hypotheses"])),
                  curriculum="mechanics" if stagnant else "skill_hypotheses")
    if stagnant:
        # Keep a bounded, same-catalog lineage rather than repeatedly testing
        # the same initial prefix. A changed scope requires operator attention.
        prior = (previous.get("pipeline") or {}).get("experiments") or {}
        parent = prior.get("mechanics_lineage")
        store = MechanicsStore(profile)
        try:
            mechanics = store.discover(environment, factory, goal, length=2,
                                       limit=4, trials=2, refine=parent)
        except ValueError as exc:
            if str(exc) != "All sequences in this scope have been tested":
                raise
            report.update(mechanics_lineage=parent, mechanics_exhausted=True)
        else:
            report.update(mechanics_lineage=mechanics["id"],
                          mechanics_statuses=dict(Counter(h["status"] for h in mechanics["hypotheses"])))
    return report


def summarize_iteration(result):
    suggestions = Counter()
    for episode in result["improvements"]:
        for item in episode["improvements"]:
            suggestions[item["type"]] += 1
    gate = result["promotion_gate"]
    return dict(experiments=result["experiments"], weaknesses=dict(suggestions),
                next_priority="refine_experiments" if result["promoted"] is None else "consolidate",
                promotion_gate=dict(all_terminal=gate["all_terminal"],
                                    no_regression=gate["no_regression"]),
                automatic_tool_approval=False, experimental_evidence_promotes=False)
