"""Trainer description used by configuration and preflight. There is no training loop."""


class TrainingError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


class Trainer:
    """A future trainer that can describe and validate configuration only."""

    trainer_id = ""
    display_name = ""
    architectures = ()
    dataset_formats = ("YOLO detection",)
    optimizers = ()
    schedulers = ()
    dependency = ""
    supported_fields = (
        "name",
        "architecture",
        "dataset_version_id",
        "class_mapping",
        "image_width",
        "image_height",
        "batch_size",
        "epochs",
        "learning_rate",
        "optimizer",
        "weight_decay",
        "scheduler",
        "warmup_epochs",
        "seed",
        "mixed_precision",
        "device",
        "workers",
        "checkpoint_interval",
        "validation_interval",
        "early_stopping",
    )

    def describe(self):
        return {
            "trainer_id": self.trainer_id,
            "display_name": self.display_name,
            "architectures": list(self.architectures),
            "dataset_formats": list(self.dataset_formats),
            "optimizers": list(self.optimizers),
            "schedulers": list(self.schedulers),
            "supported_fields": list(self.supported_fields),
            "dependency": self.dependency,
            "execution_available": False,
            "message": "Training execution is not available in this development phase.",
        }

    def supports(self, document):
        errors = []
        architecture = document.get("architecture")
        if architecture not in self.architectures:
            errors.append(f"Architecture {architecture} is not supported by {self.display_name}.")
        if document.get("optimizer") not in self.optimizers:
            errors.append(f"Optimizer {document.get('optimizer')} is not supported by {self.display_name}.")
        if document.get("scheduler") not in self.schedulers:
            errors.append(f"Scheduler {document.get('scheduler')} is not supported by {self.display_name}.")
        if document.get("dataset_format") not in self.dataset_formats:
            errors.append(f"Dataset format {document.get('dataset_format')} is not supported by {self.display_name}.")
        return errors
