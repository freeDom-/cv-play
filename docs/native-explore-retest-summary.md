# Compare native Explore retest summaries offline

For the [Roguelike #184 retest](native-stabilization-retest.md#3-roguelike-184),
use **Session report → Download retest summary** in the dashboard tab that
started each run. Give each download a distinct name and keep them in test
order. Use the same build, exact original game window, keyboard-only profile,
capture scope and budgets throughout. Do not run any other opt-in Explore
sessions using that profile between arms. Keep your own record of the
dashboard process restart, profile/geometry, in-game outcomes, and the
inspector's per-key evidence. Those details are intentionally absent from
the summary JSON.

| Argument | Download after this run |
| --- | --- |
| `--first` | Complete an Explore run with **Remember observed controls** on. |
| `--resumed` | Restart the dashboard, reauthorize the same target, re-enable opt-in, then complete a second Explore run. |
| `--opt-out` | Run a nonempty Explore session with **Remember observed controls** off. |
| `--after-opt-out` | Re-enable opt-in and complete another Explore run. This gives the first available pre-commit counts after opt-out. |
| `--interrupted` | Optional: start another opted-in Explore run. Stop after observing at least one key tap, but before session completion. |
| `--after-interrupted` | Optional: opt in again and collect the first available pre-commit counts after interruption. |

On a computer with the checkout or updated package, compare your local
downloads (the command works in PowerShell and POSIX shells):

```text
python -m cvplay.native_explore_retest --first first.json --resumed resumed.json --opt-out opt-out.json --after-opt-out after-opt-out.json
```

Append `--interrupted interrupted.json --after-interrupted after-interrupted.json`
to compare the optional interruption. You can start with just `--first`;
missing arms appear as `not_measured`. Model Play, raw recordings and mixed
app versions or backends are not comparable here. Inputs must be schema 1
Explore exports, at most 16 KiB per file.

Each opted-in export reports prior counts as read **before** its own
commit. The comparator tests for one new matching session and one new
profile session between each pair of reads, representing the earlier
opted-in run's commit. The opt-out export does **not** contain its own
ledger counts. An after-opt-out export is needed to check the resulting
totals. The interruption comparison starts from the after-opt-out export
and requires that run to report a fresh commit. A cancellation before the
first reported action, or a cancelled export without an action count, is
inconclusive: the export does not show that the test interrupted active
exploration.

- `consistent` means the supplied exports report the expected counter
  change under the operator's ordering and same-scope assumptions.
- `inconsistent` flags unexpected counter changes or an intervening
  reported commit. Check the original profile, capture scope, run order
  and concurrent runs before treating this as a bug.
- `inconclusive` means an essential status or counter is unavailable or
  the required preceding run did not report a fresh commit. A `null`
  counter is not zero. Separate from persistence, the report displays
  counts of eligible keys and prior-supported taps when available.

The script only reads the named files and prints JSON. It never opens a
profile, sends input or contacts a game/model. The export does not attest
to the exact build, run identity/order, same profile or crop, a genuine
dashboard restart, unchanged per-key ledger contents, or delivery to
Roguelike. The command keeps these claims unverified even if all reported
counter changes are consistent. Compare locally; sharing raw recordings
or screenshots is not needed for this step.
