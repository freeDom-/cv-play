# Integration validation

Use an existing, idle profile. `cv-play --profile PROFILE profile-health --quota-mib 1024` reports logical bytes, a read-only SQLite quick check and whether the selected limit is exceeded. It skips links/reparse points, treats skipped entries as a failed check, bounds enumeration and never deletes recordings or database evidence. It is a point-in-time diagnostic, not a hard aggregate write quota or retention policy; do not run against an actively modified or untrusted directory. SQLite may create WAL sidecars. Keep backups before maintenance.

Run `cv-play --profile PROFILE model-check --endpoint URL --model MODEL --authorize` against your actual multimodal endpoint. The built-in red/blue probes use synthetic images only; the CI loopback test exercises real HTTP transport but is not a model-quality test.

On native Windows, use an offline test window in a reversible state:

1. Run `cv-play windows` and note its handle.
2. Run `cv-play windows-check --hwnd HANDLE --authorize`, then focus the test window within five seconds. This checks capture without transmitting or retaining frames.
3. Optionally add `--test-key a` to send exactly one authorized tap. Frame change is descriptive, not proof of correct input delivery; verify the result yourself. Press F12 to stop.
4. For supervised live sessions, optionally add `--stop-file ABSOLUTE_PATH` pointing to an absent file inside an existing private directory. From a separate PowerShell process create that file with `New-Item -ItemType File -Path ABSOLUTE_PATH`. The adapter latches the request at polling and dispatch checks. Do not remove the sentinel until the session has ended. This is cooperative process-external cancellation, not a watchdog that can release inputs after a hard crash or terminate a blocked request.

Do not expose credentials, screenshots or private profile data in reports. Native Windows and real endpoint tests require an operator; green CI does not establish their success.
