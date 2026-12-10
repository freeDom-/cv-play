# Extended reference dashboard

The existing local Training page includes a bounded extended public reference
evaluation. Choose registered genres, training episodes, horizon, repetitions
and evaluation episodes. The local API validates the same scope as the CLI,
with a smaller 48000-action total bound including reconstruction.

Create a managed run, explicitly train and evaluate development, then authorize
frozen holdout. The application uses its existing single worker and local HTTP
authorization. Whole-phase jobs are deliberately not cancellable; an interrupted
or failed phase is not automatically retried. Create a new experiment instead.
A compact checksummed report and artifact ID survive service restarts.
The detailed training artifact is stored under the managed run's artifact
directory; CLI evaluation uses the same content-addressed ID and requires
explicit authorization. Do not retry a failed dashboard holdout through the CLI
as if it were the same independent run.

The dashboard reports candidate selection, native outcomes, optimizer and
collection costs, and exports a compact JSON report. No raw screenshot or
checkpoint payload is sent on polling. Existing local-only service limits apply.
No arbitrary paths, GPU claim, or live control authority.

Review: account for the cooperative lock file when enumerating managed runs,
verify persisted summary phase and artifact identity, display development
returns as well as holdout, and explicitly report absent selected candidates.
Interrupted holdout cannot be reauthorized on the same managed run.
