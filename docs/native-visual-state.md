# Native visual state recognition

Adaptive native exploration and native menu repeat detection use a session-local pooled RGB representation (160 × 120). A cell changes substantially when any channel differs by at least 24; fewer than eight changed cells match a fixed reference. Only observed action pairs commit representatives, bounded to 65, with FIFO eviction. Exact input freshness, geometry, target identity and authorization remain independent.

This detects localized movement that was missed by the 48-point legacy fingerprint. Offline novelty and reward-learning fingerprints remain unchanged, including persisted state identifiers. Approximate state equality is a heuristic, not semantic equality, causal reward, or game-delivery verification. Small changes below the threshold can still be missed, and animated UI can appear as new states. ROI capture and coordinate mapping are separate work.

Private test replay (not checked into the repository): two Dec 13 v0.21.0 Roguelike Simulator traces, each containing W/A/S/D/Space. A standalone replay of the matching algorithm recognized all eight movement transitions, classified both Space actions unchanged and recovered four distinct states per trace. Synthetic regressions reproduce this class without exposing user screenshots. A real Windows retest is still required.
