"""Bounded offline experimentation and feedback inside durable training iterations."""
from collections import Counter

from .hypotheses import HypothesisScheduler
from .mechanics import MechanicsStore


def experiment_phase(profile, environment, factory, goal, previous=None):
    """Test candidate hypotheses on separate resettable instances.

    Experimental outcomes are not skill evidence. Promotion remains the
    responsibility of the existing paired native-reward evaluation gate.
    """
    stagnant = previous is not None and previous.get("promoted") is None
    prior_pipeline = (previous or {}).get("pipeline") or {}
    prior = prior_pipeline.get("experiments") or {}
    weaknesses = prior_pipeline.get("weaknesses") or {}
    # Repeated no-change or incomplete sessions merit extra controlled trials.
    needs_diagnostics = bool(weaknesses.get("investigate_no_visual_change") or
                             weaknesses.get("investigate_incomplete_objective"))
    trial_limit = 8 if stagnant or needs_diagnostics else 4
    scheduler = HypothesisScheduler(profile)
    discovered = scheduler.discover(environment, factory, limit=4, trials=2)
    result = scheduler.run(environment, factory, limit=trial_limit)
    report = dict(discovered=discovered, trials=result["executed"], trial_budget=trial_limit,
                  statuses=dict(Counter(h["status"] for h in result["hypotheses"])),
                  curriculum="mechanics" if stagnant else "skill_hypotheses")
    parent = prior.get("mechanics_lineage")
    if parent is not None:
        report["mechanics_lineage"] = parent
    if prior.get("mechanics_exhausted"):
        report["mechanics_exhausted"] = True
    if stagnant and not report.get("mechanics_exhausted"):
        # Keep a bounded, same-catalog lineage even after intervening promotions.
        # A changed scope requires operator attention.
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
