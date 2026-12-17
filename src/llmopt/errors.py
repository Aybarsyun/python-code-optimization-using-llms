class LLMOptError(Exception):
    """An expected, user-actionable failure."""


class ConfigurationError(LLMOptError):
    pass


class PatchError(LLMOptError):
    pass


class ExecutionError(LLMOptError):
    """A worker or harness failure. Worker failures carry a structured ``kind``
    (``llmopt.behavior_io.FailureKind``: "timeout", "limit" or "crash"), the timeout in seconds
    when the worker ran out of time, and the signal that killed it; None for other errors (a
    malformed result, a refused request), which consumers treat as "crash"."""

    def __init__(
        self, message: str, *, kind: str | None = None, timeout: float | None = None, signal: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind, self.timeout, self.signal = kind, timeout, signal


class ProviderError(LLMOptError):
    pass


class BudgetExceeded(LLMOptError):
    pass
