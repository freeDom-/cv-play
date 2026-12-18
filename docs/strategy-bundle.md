# Immutable guarded strategy bundle (v1)

The first strategy artifact is a bounded, canonical JSON snapshot of an
existing declarative guarded skill catalog. It contains no executable code,
model references, URLs, external paths, or implicit fallback. Its SHA-256
covers the entire file: catalog order, schema/encoder, game, profile, backend,
image size, capture region, and exact action capability contract.

To build and read a candidate artifact:

```python
from cvplay.actions import ActionCapabilities
from cvplay.strategy_bundle import StrategyScope, compile_bundle, read_bundle

# Supply these independently from the intended runtime/profile configuration.
scope = StrategyScope("demo-menu", "local-demo", "windows", (640, 480),
                      ActionCapabilities(("enter",)))
candidate = compile_bundle(scope, reviewed_skills)
path.write_bytes(candidate.data)  # Caller explicitly chooses the export path.

# Obtain approved_digest independently from the approved artifact selection.
loaded = read_bundle(path, expected_digest=approved_digest, expected_scope=scope)
```

The loader reads only a local regular file within a 128 KiB limit, verifies
the pinned identity before parsing, and reparses every skill using the
existing catalog guard and action allowlist. It does not write profile
state. It rejects unknown versions, duplicate JSON fields, scope changes,
non-canonical bytes, and prohibited skills. A digest identifies bytes; it is
not an approval, signature, or evidence that a strategy succeeds.

This is the artifact format only. It does not mine or automatically approve
skills, promote a policy, grant input authority, or add a new live-play
entry point. A future integration must use the existing capability and
freshness broker, supply independently checked runtime geometry, and retain
unknown/ambiguous abstention. Graph compilation and end-to-end release
qualification are separate work.
