"""Managed success conversion experiments in the existing local phase queue."""
from .app_reference import DashboardReference
from .app_research import available

FIELDS={"games","episodes","steps","updates","repetitions"}


class DashboardConversionValidation(DashboardReference):
    directory_name="conversion-validation"
    db_name="conversion-validation.sqlite3"
    job_name="conversion-validation"
    run_key="conversion_validation_run"
    fields=FIELDS
    require_complete_holdout=True

    @staticmethod
    def _available():
        return available()

    @staticmethod
    def _implementation():
        if not available():
            raise ValueError("Install cv-play[neural] for conversion validation")
        try:
            from . import conversion_validation
        except (ImportError,OSError) as exc:
            raise ValueError("Optional neural runtime unavailable") from exc
        return conversion_validation

    @staticmethod
    def _scope(body):
        if type(body) is not dict or set(body)!=FIELDS:
            raise ValueError("Invalid conversion validation configuration")
        return DashboardConversionValidation._implementation().scope(**body)

    @staticmethod
    def _training_summary(result):
        return DashboardConversionValidation._implementation().training_summary(result)
