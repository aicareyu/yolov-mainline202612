"""Florence-2 specific errors — never raised into the production inspection path."""


class Florence2Error(Exception):
    """Base Florence-2 error."""


class Florence2Unavailable(Florence2Error):
    """Model, dependencies, or CUDA memory not available."""


class FlorenceImageError(Florence2Error):
    """Invalid, corrupt, or unsupported image."""


class FlorenceInferenceError(Florence2Error):
    """Inference or unexpected model output."""
