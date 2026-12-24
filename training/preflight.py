"""Read-only readiness check. It does not train, download, or create output folders."""

from training.base import TrainingError
from training.configuration import check_document, get_configuration
from training.environment import inspect_environment
from training.registry import get_trainer

PLANNED_OUTPUT = "tools/tool_001/training_runs"


def preflight(folder, project_id, configuration_id):
    configuration = get_configuration(folder, project_id, configuration_id)
    document = configuration["document"]
    errors = []
    warnings = []
    if configuration["status"] == "archived":
        errors.append("Archived configurations cannot be selected for a future training job.")
    try:
        trainer = get_trainer(document["trainer_id"])
    except TrainingError as exc:
        trainer = None
        errors.append(exc.message)
    field_errors, field_warnings = ([], [])
    if trainer is not None:
        field_errors, field_warnings = check_document(folder, project_id, document)
    errors.extend(field_errors)
    warnings.extend(field_warnings)
    environment = inspect_environment(folder)
    errors.extend(_environment_errors(document, environment, trainer))
    warnings.extend(_environment_warnings(document, environment))
    if not (folder / "tools" / "tool_001").is_dir():
        errors.append("The project tool folder is not available for a future training output.")
    planned = f"{PLANNED_OUTPUT}/{configuration_id}"
    level = "blocked" if errors else "warning" if warnings else "ready"
    return {
        "level": level,
        "ready": level == "ready",
        "blocked": level == "blocked",
        "warnings": warnings,
        "errors": errors,
        "configuration_id": configuration_id,
        "configuration_status": configuration["status"],
        "dataset_version_id": document.get("dataset_version_id"),
        "trainer_id": document.get("trainer_id"),
        "environment": _public_environment(environment),
        "planned_output": planned,
        "output_created": False,
        "execution_available": False,
        "gpu_memory_allocated": False,
        "message": "Training execution is not available in this development phase.",
    }


def _environment_errors(document, environment, trainer):
    errors = []
    if not environment.get("readable", True):
        errors.append("The compute environment could not be inspected.")
        return errors
    pytorch = environment.get("pytorch") or {}
    if not pytorch.get("available"):
        errors.append("PyTorch is not available.")
    if trainer is not None:
        frameworks = environment.get("frameworks") or {}
        if not frameworks.get(trainer.dependency):
            errors.append(f"{trainer.display_name} training dependencies are not installed.")
    if document.get("device") == "cuda" and not (environment.get("cuda") or {}).get("available"):
        errors.append("CUDA was requested and is not available.")
    if document.get("mixed_precision") == "fp16" and not (environment.get("cuda") or {}).get("available"):
        errors.append("Mixed precision fp16 requires CUDA.")
    disk = (environment.get("disk") or {}).get("available_bytes")
    if isinstance(disk, int) and disk < 512 * 1024 * 1024:
        errors.append("Less than 512 MB of disk space is free.")
    return errors


def _environment_warnings(document, environment):
    warnings = []
    gpu = environment.get("gpu") or {}
    if gpu.get("error"):
        warnings.append("GPU information could not be read.")
    cuda = (environment.get("cuda") or {}).get("available")
    if document.get("device") == "auto" and not cuda:
        warnings.append("CUDA is not available. Device preference auto would use the CPU.")
    if document.get("device") == "cpu":
        warnings.append("The configuration prefers CPU.")
    width = document.get("image_width")
    height = document.get("image_height")
    if isinstance(width, int) and width % 32:
        warnings.append("Image width is not a multiple of 32.")
    if isinstance(height, int) and height % 32:
        warnings.append("Image height is not a multiple of 32.")
    workers = document.get("workers")
    cpu_count = ((environment.get("cpu") or {}).get("count")) or 0
    if isinstance(workers, int) and cpu_count and workers > cpu_count:
        warnings.append("Worker count is higher than the detected CPU count.")
    disk = (environment.get("disk") or {}).get("available_bytes")
    if isinstance(disk, int) and 512 * 1024 * 1024 <= disk < 2 * 1024 * 1024 * 1024:
        warnings.append("Less than 2 GB of disk space is free.")
    return warnings


def _public_environment(environment):
    gpu = environment.get("gpu") or {}
    devices = []
    for item in gpu.get("devices") or []:
        devices.append({"index": item.get("index"), "name": item.get("name"), "memory_bytes": item.get("memory_bytes")})
    return {
        "python": environment.get("python"),
        "operating_system": environment.get("operating_system"),
        "cpu": environment.get("cpu"),
        "memory": environment.get("memory"),
        "disk": environment.get("disk"),
        "pytorch": {"available": (environment.get("pytorch") or {}).get("available"), "version": (environment.get("pytorch") or {}).get("version")},
        "cuda": environment.get("cuda"),
        "gpu": {"available": gpu.get("available"), "count": gpu.get("count"), "devices": devices, "error": gpu.get("error")},
        "frameworks": environment.get("frameworks"),
    }
