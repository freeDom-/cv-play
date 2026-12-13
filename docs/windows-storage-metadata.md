# Phase 6 Windows storage qualification

New frame hardlinks on Windows require a bounded, byte-identical full security descriptor (owner, group, DACL and SACL), matching ordinary file attributes, and exactly the unnamed data stream. A missing privilege, unsupported metadata, named stream or failed query makes the session ineligible. The application never enables privileges or modifies ACLs. In particular, ordinary Windows accounts commonly cannot read SACLs; do not elevate simply to obtain deduplication savings. The plan reports `metadata_unverified_sessions` and `metadata_mismatch_groups`. A zero-replacement plan is a valid conservative result.

Metadata fingerprints are bound into version 2 confirmation tokens and rechecked before replacement. Old plan tokens must be refreshed. The policy does not promise preservation of creation/access timestamps, physical allocation, all NTFS metadata, or backup of alternate streams; no claim of full NTFS backup semantics is made. Existing aliases remain subject to the existing strict content/link verification. Recovery still only removes verified temporary aliases and never replaces an original frame.

## Operator qualification on a disposable copy

Stop the service and external CLI writers; use a **separate copied workspace**, not live evidence. Record Windows version, filesystem type, free bytes, profile/session/frame counts, and whether metadata queries were available.

1. Run `cv-play workspace-storage usage --workspace COPY` and `cv-play workspace-storage frame-dedup-plan --workspace COPY`. Record logical/unique bytes, metadata refusals, estimated savings and elapsed seconds.
2. Only if the plan has eligible replacements, inspect its exact token and run `cv-play workspace-storage frame-dedup --workspace COPY --confirm-plan TOKEN`. Record planning, replacement and verification seconds, then repeat usage and compare actual unique-file bytes. No automatic apply or deletion.
3. Time a verified backup and restore to new, separate locations using PowerShell `Measure-Command` around the existing commands. Check restored recording hashes and SQLite integrity. A backup may expand hardlinks.
4. Test recovery of an interrupted temporary alias on a dedicated fixture copy. Use the existing explicit recovery command; do not delete ambiguous files manually. Preserve all original paths.

These measurements require an actual representative NTFS workspace. CI tests exercise link mechanics with controlled metadata and the Windows API refusal boundary; they do not establish savings, ACL availability, or native storage throughput on the user's machine.

API references: [GetFileSecurityW](https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-getfilesecurityw), [FindFirstStreamW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findfirststreamw), [FindNextStreamW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-findnextstreamw).
