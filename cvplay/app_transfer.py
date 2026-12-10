"""Managed transfer validation using the existing whole-phase job boundary."""
from .app_reference import DashboardReference
from .app_research import available

FIELDS={"games","episodes","steps","updates","repetitions"}


class DashboardTransfer(DashboardReference):
    directory_name="transfer-validation"
    db_name="transfer.sqlite3"
    job_name="transfer"
    run_key="transfer_run"
    fields=FIELDS
    require_complete_holdout=True

    @staticmethod
    def _available():
        return available()

    @staticmethod
    def _implementation():
        if not available():
            raise ValueError("Install cv-play[neural] for transfer experiments")
        try:
            from . import transfer_validation
        except (ImportError,OSError) as exc:
            raise ValueError("Optional neural runtime unavailable") from exc
        return transfer_validation

    @staticmethod
    def _scope(body):
        if type(body) is not dict or set(body)!=FIELDS:
            raise ValueError("Invalid transfer configuration")
        return DashboardTransfer._implementation().scope(**body)

    @staticmethod
    def _training_summary(result):
        return DashboardTransfer._implementation().training_summary(result)
