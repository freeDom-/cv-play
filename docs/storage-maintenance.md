# Workspace storage maintenance

The dashboard storage inventory is read-only and available when no managed job is active. Stop all external CLI writers before maintenance; the advisory workspace lease is shared by the server and offline maintenance commands, not arbitrary tools.

- Logical file bytes count every file path. Unique file bytes count an internal linked inode once. Neither is allocated filesystem usage or free space. Profile detail is capped at 100 directories; totals include the complete bounded scan. Inventory file and byte limits are inspection limits, not automatic quotas on new recordings.
- Deduplication is opt-in. The plan verifies exact PNG bytes against recorded hashes, preserves original recording paths, and only links identical referenced frames inside one managed profile. Unsupported or incomplete recordings are skipped. Only matching owner/mode metadata is accepted; platform-specific ACL equivalence is not independently checked. Linked files share source metadata. The plan is rebuilt under the lease before applying.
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

Keep a verified independent backup before maintenance. Frame files are immutable; do not edit linked files in place. If an apply fails or is interrupted, already completed replacements still preserve all bytes and paths; inspect and rebuild the plan before retrying. Explicit recovery removes only a temporary alias with a verified intact original target and at least one same-profile canonical source; unknown or external links fail closed. Do not remove any session file solely because it is old or a duplicate.

Historical dashboard archive: 330 PNG files, 117 distinct hashes and 213 redundant copies across all profiles. The actual savings from the profile-local eligibility rules must be measured by the plan, not inferred from that global count.
