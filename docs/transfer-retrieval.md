# Persistent transfer retrieval

The read-only retrieval API combines up to four explicitly selected persistent
visual memory stores created with the existing native-training ingestion path.
It checks each snapshot, excludes the target game, requires exact capability
equality, deduplicates identical source trajectories within each game, and
ranks exact, spatial and relational matches by distinct trajectory support.
Source game outcomes are never pooled across games or treated as target reward.
Reports include bounded session/step and snapshot provenance, conflicting
reward/terminal outcomes and exact-input alias counts. Weaker matches are not
counted as support for stronger matches. A matching exported declarative skill
is a separate hypothesis; a link between it and the matching experience has
not been established.

```python
from cvplay.transfer_retrieval import retrieve
from pathlib import Path
report = retrieve(Path("frame.png").read_bytes(), "platformer",
                  ["stages-memory"], library="skill-library")
```

All inputs are explicitly selected local files; the API does not expose paths
to a model, dispatch actions, alter profiles, infer shared key semantics or
grant promotion authority. Even exact matching pixels and identical key
vocabularies can represent different game mechanics. Every report abstains
from choosing a target action. Storage integrity is checksum-based, not an
authentication guarantee. No new database or optional dependency is needed.
