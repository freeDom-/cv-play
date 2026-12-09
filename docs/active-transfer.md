# Reserved adapter and visual variation probe

Evaluate the final frozen active-learning checkpoint against its source
adapter and one registered target adapter absent from **all** training
and development games in the source artifact. Source and target must have
identical discrete key capabilities. There is no target fine-tuning, reward
inference or control remapping. The currently compatible distinct pair
is stages/platformer, in either direction.

```sh
cv-play --profile NEW_SOURCE active-learning-train --games stages --horizons 8 16 --episodes 8 --updates 8
cv-play --profile NEW_SOURCE active-transfer-evaluate ARTIFACT_ID --source stages --target platformer --authorize
```

All source training and development must reconstruct before any target
or variant evaluation. Use a new public four-seed evaluation range;
compare guided, uniform, initial and random policies on identity,
RGB channel cycling, and nearest-neighbor shrink/inset variants. The
wrapper changes only screenshots and delegates authorized actions and
native outcomes to the original adapter. Seeded random controls must
have identical native outcomes across variants. Report per-game,
per-variant native returns, positive terminals, action counts and source
initial-frame overlap. No cross-game reward aggregation or holdout winner
selection.

Reserved means absent from this particular experiment, not absent from
the repository or all previous development. Synthetic appearance changes
are not commercial-game generalization. Negative transfer and zero
success remain valid measured outcomes. No promotion or live control.

Review: compare the full ordered native key/reward/terminal trace digest
of the random control across appearance variants, not merely aggregate
reward and action count. Source experiment artifacts retain their existing
format; trace digests are opt-in for this probe. Equal control traces
verify the observed renderer-only intervention for the tested seeds,
not the independence of all possible game trajectories.
