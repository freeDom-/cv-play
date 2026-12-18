# Test-only route and hybrid scheduler proof

Run `python -m pytest -q tests/test_discovery_route_hybrid_fixture.py`.
This regression probe uses a deterministic two-hop **offline fixture**,
synthetic indexed evidence, and a private one-shot test permission. It does
not add an endpoint, operator approval, a native lane, or a runnable policy
to the public product.

The test deliberately substitutes only the accepted `VisualExplorer` policy
type with its private RouteGuard adapter. It also checks that the unchanged
production gate rejects that type. Actual `run_hybrid` capture, freshness,
recapture, cancellation, dispatch and post-capture paths remain unmodified.
The fixture reports exactly which actions it accepted; that is not a native
receipt or proof of game delivery. The guard constructs history from actual
fixture observations and accepted actions, not the artifact's expected states.

A fixture-controlled monotonic clock keeps freshness and deadline tests independent
of wall-clock scheduling. Staleness must stop before visual equality is checked;
a fresh changed recapture must reach and fail the production visual comparison.

The positive path compiles and verifies the pinned candidate then verifies
two expected postconditions. Negative cases exercise identical pixels with
different actual history, stale or changed recapture, cancellation after the
request was recorded, wrong postcondition, and reuse of fixture permission.
No model requests, fallback, learning, policy promotion or OS input are used.

Native strategy execution still requires authenticated operator approval
separate from artifact verification, an exact current profile/game/target and
capture scope, and independently qualified dispatch/postcondition semantics.
