# Temporal observation analysis

`cv-play --profile PROFILE temporal-analyze SESSION` reads an existing local recording, verifies frame hashes and image limits, and describes action-associated changes. It never writes evidence, contacts a model or promotes policies. Legacy sessions containing immediate action results work unchanged. The bounded analysis supports up to 256 transitions, 8192 events, 16 MiB event log and 128 MiB unique frame bytes.

Opt-in `live --temporal-samples N` (0–4) records additional passive observations at approximately 50 ms intervals after the immediate action result, before the next decision. Default is zero. These observations do not revise the immediate reward or terminal status and do not authorize actions; the next decision uses the latest observation and the existing exact-frame guard still applies. Passive sampling increases latency and recording size. A terminal result ends the episode without additional samples.

A unique confident color/label descriptor can be compared across frames for normalized displacement. Duplicates, missing detections and large area changes are uncertain. A change that vanishes within the sampling window is transient, not proven animation; delayed or persistent changes are associations, not causal evidence. No semantic identity, native reward discovery or live animation-safe dispatch is claimed.
