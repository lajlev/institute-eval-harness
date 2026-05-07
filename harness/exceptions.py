# harness/exceptions.py -- Apache-2.0


class HarnessError(Exception):
    """Raised for transient or infrastructure-level failures (exit code 2).

    Examples: model API timeout, import error, config validation failure.
    These are NOT recorded as SampleResult.error — they abort the run.
    """


class HarnessValidationError(HarnessError):
    """Raised when config or dataset validation fails before the run starts."""
