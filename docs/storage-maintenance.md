# Workspace storage maintenance

The dashboard storage inventory is read-only and available when no managed job is active. Stop all external CLI writers before maintenance; the advisory workspace lease is shared by the server and offline maintenance commands, not arbitrary tools.

- Logical file bytes count every file path. Unique file bytes count an internal linked inode once. Neither is allocated filesystem usage or free space. Profile detail is capped at 100 directories; totals include the complete bounded scan. Inventory file and byte limits are inspection limits, not automatic quotas on new recordings.
- Deduplication is opt-in. The plan verifies exact PNG bytes against recorded hashes, preserves original recording paths, and only links identical referenced frames inside one managed profile. Unsupported or incomplete recordings are skipped. Only matching owner/mode metadata is accepted; new Windows links additionally require the conservative [Windows security descriptor and data-stream guard](windows-storage-metadata.md). Unverifiable metadata makes a session ineligible. Linked files share source metadata. The plan is rebuilt under the lease before applying.
- Backups are checksum-verified independent copies, including consistent SQLite snapshots. Backup or restore does not preserve hardlink savings; deduplication can be reapplied after restore.
- Retention review groups complete recordings by profile, protects the newest requested number and those within the age window, and marks older complete recordings for review only. Incomplete or unverified recordings remain protected as well. Review logical bytes are not a reclaim estimate.
- No raw session deletion is authorized. Evidence, replay, experiment and research artifacts can reference sessions; a complete dependency graph is not available. Existing backup retention also returns a review plan rather than deleting files.

## Commands

```bash
cv-play workspace-storage usage --workspace .cv-play-app
cv-play workspace-storage backup --workspace .cv-play-app --backup ./backups
cv-play workspace-storage frame-dedup-plan --workspace .cv-play-app
cv-play workspace-storage frame-dedup --workspace .cv-play-app --confirm-plan TOKEN
# Only if an interrupted operation left a verified temporary alias:
cv-play workspace-storage frame-dedup-recover --workspace .cv-play-app
cv-play workspace-storage recording-retention-plan --workspace .cv-play-app --keep 10 --older-than-days 30
```

For one explicit frozen discovery route, add
`--route-pins PROFILE_ID CANDIDATE CANDIDATE_SHA256 SCOPE_SHA256` to the
recording retention plan. Use a stable, trusted workspace and candidate file.
The plan checks that candidate's exact original source and held-out session
IDs against the selected managed profile index. It labels those exact
recording directories and reports pins even when absent from the age review
or hidden by its display limit. It does not open a separate raw recording
tree or prove the raw files are complete. Identical PNGs in another directory
do not replace a pinned path. Other references, including external candidate
files not selected here, are not checked.

Review sizes count logical paths, not reclaimable bytes. The separate
`workspace-storage usage` report measures inode-distinct file sizes, not
allocated disk space. Live quota counts all logical recording paths; verified
backups and restores keep independent copies and this review does not
estimate external backup usage. All recordings remain protected.

Keep a verified independent backup before maintenance. Frame files are immutable; do not edit linked files in place. If an apply fails or is interrupted, already completed replacements still preserve all bytes and paths; inspect and rebuild the plan before retrying. Explicit recovery removes only a temporary alias with a verified intact original target and at least one same-profile canonical source; unknown or external links fail closed. Do not remove any session file solely because it is old or a duplicate.

Historical dashboard archive: 330 PNG files, 117 distinct hashes and 213 redundant copies across all profiles. The actual savings from the profile-local eligibility rules must be measured by the plan, not inferred from that global count.


## Managed Live Play admission

By default, the local service checks free space for the maximum possible recording bytes (64 MiB per recording) plus a 256 MiB reserve, before scheduling and again on the worker before capture. Native focus countdown is followed by another check. Continuous and learning modes count the requested episodes; frozen paired evaluation counts two recordings per episode. Configure the service with `--live-min-free-mib` and optional `--live-recording-quota-mib` (0 disables the profile quota; default). The optional quota counts all logical file bytes beneath that profile's sessions directory, including duplicates and incomplete recordings. The dashboard shows the effective policy. Example:

```bash
cv-play serve --workspace .cv-play-app --enable-native --live-recording-quota-mib 4096 --live-min-free-mib 512
```

These are conservative admission checks, not preallocated disk reservations or global quotas. External writers, filesystem overhead, SQLite ledger growth and other training/CLI workflows are not covered. The existing per-session recording cap and terminal reserve still apply. No automatic deletion; reduce the episode count, free space safely or change the service configuration.

Quota accounting scans only the selected profile's sessions, with a 20,000-entry inspection limit and explicit refusal for unsupported members. It counts every file path from metadata, including linked frame paths, without hashing their contents or verifying link topology. This is logical accounting only; strict workspace inventory, deduplication and backup still verify link integrity separately. Unrelated profiles do not consume this inspection budget.

Managed continuous play and learning recheck the full remaining recording budget before each episode. Paired evaluation rechecks before each arm, including an odd remaining arm count. A refusal fails the job before creating another recording or resetting the environment; the diagnostic lists completed session IDs, completed actions and, for evaluation, completed pairs. An unpaired recorded arm is retained but cannot qualify a holdout. Cancellation or an expired episode deadline takes precedence at the boundary. Already committed learning remains intact. These checks do not reserve disk space, cover unmanaged CLI batches, or guarantee that writes within an admitted episode will succeed.

### Recording write failures

A failed filesystem write latches the recording as unusable. New PNGs are published only after a complete temporary-file write and close; failed staging files are removed where possible. Failed JSONL appends attempt to truncate back to the prior offset, without removing earlier records. The failed session cannot append a success or error terminal record through the damaged writer. Managed jobs return sanitized recording operation and disk-full diagnostics even if the terminal error cannot be recorded on disk. A request may have already caused an action before its result could be recorded; never replay or infer success from that incomplete trajectory. An unsuccessful learning evidence transaction stops the batch and preserves its complete raw log separately. No automatic retry, deletion of completed evidence, filesystem reservation, power-loss durability guarantee, or recovery of arbitrary filesystem corruption is provided. If rollback or temporary cleanup itself fails, inspect the incomplete files offline rather than treating them as qualified evidence.

### Check the discovery state index

```bash
cv-play --profile .cv-play-app/profiles/PROFILE discovery-state-audit
```

Add `--check-rebuild-order` to check whether *some* first-writer session order
could produce the current representative owners from the indexed receipt
contexts. A precedence cycle rules out such an order even when each owner is
valid for its own key. The report does not output a rebuild order. If the
structural audit has issues or no indexed receipts, feasibility is unavailable.
A feasible result does not verify original chronology, record origin, raw
files, or whether the index can be restored. Unindexed imports are not part
of the check. It does not change index data, repair it or authorize deletion.


This offline command reads one bounded SQLite snapshot of the existing profile.
It compares saved index keys and their representative session/ordinal with
the current pinned imports. A missing, extra or malformed index row isn't a
newly discovered or unknown game state. Unindexed imports are reported
separately and do not count as corruption. Multiple sources for a key do not
prove independent support.

`structurally_consistent` means the checked keys, ownership candidates and
feature field shapes and lookup index definitions agree; it does not verify
PNGs, recompute fingerprints,
validate action delivery or prove which of multiple sources was indexed
first. The first occurrence within any representative session must still
match. `not_indexed` means there is no checked index coverage, not that any
game states are missing. `inconsistent` identifies structural differences.
Oversized profiles fail instead of returning partial coverage.

The audit does not read raw recordings, change the index, reassign a
representative, delete evidence or promote any policy. SQLite may initialize
or update its usual WAL coordination sidecars even for a read-only
connection; the audit does not commit any changes. In particular,
rebuilding a shared key from sorted sessions could silently change its
representative. Keep the profile and a verified independent backup; do not
drop/recreate these tables to clear a diagnostic.

### Keep frozen route evidence together

If retaining a frozen route, keep its exact candidate bytes and pins together
with the profile, the source recordings and the replay trial. A verified
workspace backup includes the candidate file when it is stored inside that
workspace; keep any separately stored artifact and its pins separately.
Stop external writers before backup and restore only to a new destination.

The route verifier rederives the candidate from pinned, indexed SQLite
evidence. `offline_evidence_matches` does not prove that the original
recording files are still present or intact. Backup verification checks the
files captured by that backup, not whether the workspace already lacked a
referenced PNG before backup. The recording importer validates actual frame
files and refuses a missing or changed frame. Do not remove older recordings
just because the retention review lists them or a route still verifies.
Restoring evidence does not select, approve, or promote a strategy.
