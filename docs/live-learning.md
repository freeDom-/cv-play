# Persistent offline Live Play learning

This opt-in workflow is limited to registered resettable offline pointer fixtures. It does not learn from native Windows captures, visual changes alone, unknown rewards, or remote model hypotheses. The original exploration and catalog modes remain unchanged.

## Dashboard

Create a registered pointer profile (Moving Puzzle is the initial benchmark). In Live gameplay select **Learn offline**, choose duration, episode and action budgets, and start the session; the mode-specific start button explicitly authorizes persistent learning from completed offline reward evidence; no separate checkbox is needed. Other API clients and CLI still require the separate learning authorization flag. Every run reserves new training seeds. The learner observes visual regions, compares relative action hypotheses by recorded reward, and reuses positive nonconflicting hypotheses. A bounded completed episode is committed atomically only after paired recorded frames and native outcomes match. Cancelled or incomplete episodes are not committed. Cancellation before the atomic evidence transaction leaves raw recordings only; already committed episodes remain durable. No champion or reviewed catalog changes.

Select **Evaluate frozen offline learning** separately, choose paired episodes and a per-arm action budget, and start the evaluation; the mode-specific start button explicitly authorizes the evaluation. The original novelty explorer and frozen relative policy receive the same held-out initial states; each arm has a ten-second and action cap. Reports show actual actions, rewards, terminal coverage, abstentions, per-family success and paired deltas. Knowledge & replay shows the separate ledger and raw logs; candidate counts are not promoted skills. The bounded hypothesis inspector shows the region context, rule, reward counts and distinct positive seeds; there is no automatic conversion to a reviewed catalog because that would discard the context guard.

## CLI

```bash
cv-play --profile data/moving-live learn-live-offline --game moving --authorize --authorize-learning --seconds 60 --episodes 6 --max-actions 96
cv-play --profile data/moving-live evaluate-live-offline --game moving --authorize --episodes 8 --steps 24
```

Training seeds start at 300000000 and advance durably within the workflow; held-out seeds are 700000000–700000007. Other independently controlled workflows may use their own seed allocations. Do not select or tune a policy against this holdout and then present repeated evaluation as independent evidence. The snapshot is frozen and evidence changes during evaluation invalidate the report. Exact training-frame overlap is reported separately from seed disjointness; the moving acceptance gate also requires successful click and drag actions on unseen frame hashes.

The learner uses quantized visual-region colors and relative locations, not the fixture's hidden game state, reward labels or fixed coordinates. Ambiguous regions cause abstention. Positive outcomes on at least two distinct training seeds without a nonpositive outcome qualify a rule for frozen testing, not automatic promotion. Unknown reward stops learning. Native reward in this document means a registered fixture's explicit numeric outcome, not verified delivery to arbitrary Windows games. Raw recordings, staged/committed evidence, qualified hypotheses and reviewed champion skills are separate.

Moving fixture provisional targets: positive actions >=90%, click >=95%, drag >=90%, mean reward >=0.80 and terminal rate >=90%. A historical dashboard archive achieved 10.67% positive actions but was not a paired benchmark. Measured result from [#153 Ubuntu Python 3.13 CI](https://github.com/freeDom-/cv-play/actions/runs/48914357874/job/150437469080): six training episodes, 17 actions, 12 positive and five nonpositive outcomes, seven hypotheses and two qualified rules. Eight matched held-out seeds produced:

| Metric | Original exploration | Frozen relative learner |
|---|---:|---:|
| Positive actions | 12/134 (8.96%) | 16/16 (100%) |
| Clicks | 8/105 (7.62%) | 8/8 (100%) |
| Drags | 4/29 (13.79%) | 8/8 (100%) |
| Terminal episodes | 4/8 | 8/8 |
| Mean reward | -0.8209 | +1.00 |
| Total reward | -110 | +16 |

All fixture thresholds passed. Paired reward deltas: 24, 4, 6, 24, 24, 2, 18, 24. Zero exact initial or action-frame overlap with training in either arm. No evidence mutation or promotion. This is measured on MovingPuzzle only, not a qualification of arbitrary games.


## Phase 6 independent replication

```bash
python -m cvplay.live_learning_replication --workspace NEW_DIRECTORY --authorize-learning --authorize-evaluation
```

Six fresh profiles cover two fixed public seed bands for each of MovingPuzzle, AnchorPuzzle and MarkerPuzzle. Each run has at most six training episodes, 96 actions and 30 seconds; each paired evaluation uses four unseen public seed allocations, up to 24 actions and ten seconds per arm. All training is complete and verified before any holdout access. No policy selection or changes follow holdout, and no existing profile is reused. Training and evaluation seed ranges are separate from the Phase 4 evaluation and distinct between repetitions. Exact frame overlap is still measured: disjoint seeds alone do not ensure different pixels.

Report actual training actions, committed episodes and elapsed time, paired per-arm terminal and positive action metrics, unseen frame metrics and per-kind results, including unsuccessful or absent evidence. MarkerPuzzle is a mixed pointer/hold stress fixture: the relative learner deliberately supports only click/drag, so it may fail or abstain on required holds. No threshold is retroactively selected and no cross-game reward aggregation or automatic promotion is performed. CI emits the full fixed comparison report in the Ubuntu Python 3.13 job. This is independent public-seed replication, not a secret benchmark or real-game qualification. Do not tune against these holdouts and relabel repeated tests as independent.


## Phase 7 proposal diagnostics

The existing relative-reward-v1 policy now reports an additive `abstention_code` and bounded `proposal_diagnostics` for its most recent proposal attempt. Counts describe visible regions, ambiguous color groups, invalid representatives, unique valid anchors and resolvable candidates; frozen attempts also report the number of positive nonconflicting and qualified candidates. Codes distinguish region-limit refusal, no visible region, ambiguous regions, invalid samples, insufficient distinct drag anchors, unsupported action family, no resolvable relative action, no qualified rule and unknown reward. Unsupported capability kinds are reported separately: their presence alone does not establish that the game needed one. No region coordinates or new screenshot data are included. Legacy stop strings, candidate enumeration, ledger scope, ranking and action authorization are unchanged. Training reports and frozen paired evaluation rows expose the diagnostics; independent replication retains per-episode summaries. These are diagnostic categories, not proof of game mechanics or causality. Do not tune against the prior holdouts; use new seed bands for future policy comparisons.
