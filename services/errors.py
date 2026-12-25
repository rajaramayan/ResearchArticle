"""Error types that tell the runtime whether a retry can help."""


class ResearchAgentError(Exception):
    category = "internal"
    recoverable = False


class RecoverableError(ResearchAgentError):
    category = "temporary"
    recoverable = True


class ServiceUnavailable(RecoverableError):
    category = "external_service"


class InvalidModelOutput(RecoverableError):
    category = "model_output"


class FatalError(ResearchAgentError):
    category = "fatal"


class ConfigurationError(FatalError):
    category = "configuration"


class ModelRefusal(FatalError):
    category = "model_refusal"


class BudgetExceeded(FatalError):
    category = "budget"


class JobCancelled(Exception):
    """The researcher cancelled the job."""


class WorkerStopping(Exception):
    """The worker is shutting down; the job goes back to the queue."""
