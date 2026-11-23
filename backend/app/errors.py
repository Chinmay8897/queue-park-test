"""Typed application error hierarchy."""


class AppError(Exception):
    """Base application exception with error code and HTTP status code."""

    def __init__(self, code: str, message: str, status_code: int = 500):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found"):
        super().__init__(code="NOT_FOUND", message=message, status_code=404)


class ValidationError(AppError):
    def __init__(self, message: str = "Validation failed"):
        super().__init__(code="VALIDATION_ERROR", message=message, status_code=422)


class VideoNormalizationError(AppError):
    def __init__(self, message: str = "Video normalization failed"):
        super().__init__(
            code="VIDEO_NORMALIZATION_ERROR", message=message, status_code=422
        )


class InferenceExecutionError(AppError):
    def __init__(self, message: str = "Inference execution failed"):
        super().__init__(
            code="INFERENCE_EXECUTION_ERROR", message=message, status_code=500
        )

