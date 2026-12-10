"""Managed learning validation with the existing local whole-phase queue."""
from .app_reference import DashboardReference
from .app_research import available

FIELDS={"games","episodes","steps","updates","repetitions"}


class DashboardLearningValidation(DashboardReference):
    directory_name="learning-validation"
    db_name="learning-validation.sqlite3"
    job_name="learning-validation"
    run_key="learning_validation_run"
    fields=FIELDS
    require_complete_holdout=True

    @staticmethod
    def _available():
        return available()

    @staticmethod
    def _implementation():
        if not available():
            raise ValueError("Install cv-play[neural] for learning validation")
        try:
            from . import learning_validation
        except (ImportError,OSError) as exc:
            raise ValueError("Optional neural runtime unavailable") from exc
        return learning_validation

    @staticmethod
    def _scope(body):
        if type(body) is not dict or set(body)!=FIELDS:
            raise ValueError("Invalid learning validation configuration")
        return DashboardLearningValidation._implementation().scope(**body)

    @staticmethod
    def _training_summary(result):
        return DashboardLearningValidation._implementation().training_summary(result)
