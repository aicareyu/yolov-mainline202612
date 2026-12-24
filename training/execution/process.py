"""Process boundary for a future trainer. Launching is refused in this phase."""

from training.base import TrainingError

DISABLED = "Real training execution is disabled."


class DisabledProcessLauncher:
    """Refuse every process operation. This class does not start a child process."""

    available = False

    def launch(self, **_details):
        raise TrainingError(DISABLED, 409)

    def terminate(self, **_details):
        raise TrainingError(DISABLED, 409)

    def force_terminate(self, **_details):
        raise TrainingError(DISABLED, 409)

    def cleanup(self, **_details):
        raise TrainingError(DISABLED, 409)

    def describe(self):
        return {
            "available": False,
            "launch_available": False,
            "message": DISABLED,
        }
