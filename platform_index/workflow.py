"""How far one dataset is on its way from uploaded photos to a model that inspects."""

from annotation.autolabel import jobs as autolabel
from annotation.datasets import stats
from annotation.datasets.manage import reading
from training import runs
from training.models import registry

TOOL = "tool_001"


def workflow(folder, project_id, dataset_id=None):
    datasets = [item for item in stats.list_summaries(folder, project_id) if item["status"] == "active"]
    chosen = next((item for item in datasets if item["dataset_id"] == dataset_id), None)
    if chosen is None:  # The dataset someone worked on last.
        chosen = max((item for item in datasets if item["images"]), key=lambda item: item["updated_at"], default=None)
    return {
        "datasets": [{key: item[key] for key in ("dataset_id", "name", "view", "images")} for item in datasets],
        "dataset": chosen and {key: chosen[key] for key in ("dataset_id", "name", "view", "images")},
        "steps": _steps(folder, project_id, chosen) if chosen else [],
    }


def _steps(folder, project_id, dataset):
    dataset_id = dataset["dataset_id"]
    auto = autolabel.overview(folder, project_id, dataset_id)
    with reading(folder) as connection:
        accepted = connection.execute(
            "SELECT COUNT(DISTINCT image_id) FROM annotations JOIN images USING (image_id) WHERE dataset_id = ? AND status = 'accepted'",
            (dataset_id,)).fetchone()[0]
        exports = connection.execute(
            "SELECT COUNT(*) FROM export_jobs WHERE dataset_id = ? AND status IN ('completed', 'removed')", (dataset_id,)).fetchone()[0]
    trainings = [item for item in runs.list_runs(folder, project_id) if item["dataset_id"] == dataset_id]
    active = registry.active_manifest(folder, project_id, TOOL)
    images, running = dataset["images"], (auto["job"] or {}).get("status") in ("queued", "running")
    waiting = dataset["pending_annotations"] + dataset["correction_images"]
    enough = bool(images) and (auto["samples"] >= auto["goal"] or not auto["remaining"])
    return [
        {"id": "upload", "done": bool(images), "images": images},
        {"id": "annotate", "done": enough, "samples": auto["samples"], "goal": auto["goal"], "next_sample": auto["next_sample"]},
        {"id": "auto", "done": bool(images) and not auto["remaining"] and not running, "remaining": auto["remaining"], "running": running,
         "ready": auto["samples"] >= auto["minimum"], "minimum": auto["minimum"], "images": auto["automatic"]},
        {"id": "review", "done": bool(accepted) and not waiting, "to_review": dataset["pending_annotations"],
         "corrections": dataset["correction_images"], "accepted": accepted},
        {"id": "download", "done": bool(exports), "exports": exports},
        {"id": "train", "done": any(item["status"] == "completed" for item in trainings), "trainings": len(trainings),
         "running": sum(item["status"] in ("queued", "running") for item in trainings)},
        {"id": "use", "done": active is not None, "model": active["model_name"] if active else None},
    ]
