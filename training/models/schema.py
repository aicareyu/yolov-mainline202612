"""Model package schema 1.0. Unknown versions and capabilities are rejected."""

SCHEMA_VERSION = "1.0"
SCHEMA_NAME = "industrial-model-package"

# ONNX files come from outside. Checkpoints come only from this application, because loading one can run code.
ARTIFACTS = ("model.onnx", "model.pth", "model.pt")

CAPABILITIES = frozenset({
    "classification",
    "bounding_boxes",
    "segmentation_masks",
    "rotated_boxes",
    "angles",
    "keypoints",
    "anomaly_regions",
    "anomaly_scores",
})

REQUIRED_FIELDS = (
    "schema_version",
    "model_id",
    "model_name",
    "model_version",
    "model_family",
    "model_task",
    "capabilities",
    "classes",
    "input",
    "created_at",
)

OPTIONAL_FIELDS = (
    "artifact",
    "outputs",
    "preprocessing",
    "dataset",
    "training",
    "source",
)

FUTURE_FIELDS = ("future",)

KNOWN_FIELDS = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS + FUTURE_FIELDS)

FIELD_STATUS = {
    "required": list(REQUIRED_FIELDS),
    "optional": list(OPTIONAL_FIELDS),
    "future": list(FUTURE_FIELDS),
}
