# Native live performance and diagnostics

Native model-only sessions reduce monitoring captures while a reasoning request is outstanding: 500 ms between stable menu observations, 250 ms in ordinary model play, and at most 150 ms when captured pixels change. The scheduler checks cancellation and worker readiness at most every 50 ms during these waits. A ready result triggers a fresh observation, then the existing mandatory pre-dispatch recapture and authorization checks. Local catalog and exploration schedules are unchanged. Cadence limits do not bound OS capture duration or make the endpoint faster.

Session configuration distinguishes the hybrid scheduler from the requested workflow mode. Terminal reports include actual capture and recapture counts, deferred reasoning captures, effective model configuration, and bounded request telemetry: started/completed HTTP attempts, recent attempt IDs, statuses, durations, response-header latency, recent logical completion durations and attempt ranges, and existing completion-token metadata. Completion parsing is not action authorization. No raw provider text, reasoning content, credentials, or endpoint URL is added to request telemetry. A detached worker may still be completing a blocked transport; the completed/started counters are a snapshot, not proof of network cancellation.

Build revision is taken from a validated `CV_PLAY_BUILD_REVISION` override or ordinary checkout HEAD/loose/packed ref metadata, without invoking Git or logging paths. Installed builds and worktrees without suitable metadata may still report null. A revision identifies source HEAD, not whether the checkout is clean.

Native game delivery, causal effect and reward verification remain separate from OS input acceptance and observed pixel changes.
