"""HTTP API of real training runs, and the signal that lets the station go first."""

from flask import g, request, send_file

from app_config import logger
from training import packages, runs
from training.process import gpu

# Requests that use the GPU for the station or for a person who waits for the answer.
STATION_PATHS = {
    "/analyze", "/analyze_dfine", "/detect", "/detect_dfine", "/detect_video", "/inspect_video", "/capture_image",
    "/camera-hub/cycles", "/camera-simulator/trigger", "/florence2/load", "/florence2/run", "/florence2/batch",
    "/dino/load", "/dino/part/preview", "/annotation/sam2/load",
}


def _uses_gpu(path):
    return path in STATION_PATHS or (path.startswith("/annotation/images/") and path.endswith("/predict"))


def register_run_routes(app, call, project, editor, confirmed):
    base = "/training/runs"

    def edit():
        user, target = editor("Only maintenance or admin can train models.")
        return target["folder"], target["projectId"], user.get("username")

    def read():
        _user, target = project()
        return target["folder"], target["projectId"]

    def change(action, job_id):
        def run():
            folder, project_id, user = edit()
            confirmed(request.get_json(silent=True), "Confirm this change.")
            return {"run": action(folder, project_id, job_id, user)}

        return call(run)

    @app.route(base, methods=["GET"])
    def training_runs():
        return call(lambda: {"runs": runs.list_runs(*read()), "station": gpu.station_busy(gpu.area()), "other": gpu.other_training(gpu.area())})

    @app.route(f"{base}/options", methods=["GET"])
    def training_run_options():
        return call(lambda: runs.options(*read()))

    @app.route(base, methods=["POST"])
    def training_run_start():
        def run():
            folder, project_id, user = edit()
            body = request.get_json(silent=True)
            confirmed(body, "Confirm the start of the training.")
            return {"run": runs.start(folder, project_id, user, body)}

        return call(run)

    @app.route(f"{base}/<job_id>", methods=["GET"])
    def training_run(job_id):
        return call(lambda: {"run": runs.get(*read(), job_id), "model": packages.model_of_run(*read(), job_id)})

    @app.route(f"{base}/<job_id>/log", methods=["GET"])
    def training_run_log(job_id):
        return call(lambda: {"log": runs.log_tail(*read(), job_id)})

    @app.route(f"{base}/<job_id>/pause", methods=["POST"])
    def training_run_pause(job_id):
        return change(runs.pause, job_id)

    @app.route(f"{base}/<job_id>/resume", methods=["POST"])
    def training_run_resume(job_id):
        return change(runs.resume, job_id)

    @app.route(f"{base}/<job_id>/stop", methods=["POST"])
    def training_run_stop(job_id):
        return change(runs.stop, job_id)

    @app.route(f"{base}/<job_id>/model", methods=["GET"])
    def training_run_model(job_id):
        found = {}

        def run():
            folder, project_id, _user = edit()
            found["path"], found["name"] = runs.best_file(folder, project_id, job_id)
            return {}

        answer = call(run)
        return send_file(found["path"], as_attachment=True, download_name=found["name"]) if found else answer

    # The signal must never disturb an inspection, so every error ends here.
    @app.before_request
    def training_station_begins():
        try:
            if request.method == "POST" and _uses_gpu(request.path):
                gpu.station.begin()
                g.station_signal = True
        except Exception:
            logger.exception("The station signal for training could not be written")

    @app.teardown_request
    def training_station_ends(_error=None):
        try:
            if g.pop("station_signal", False):
                gpu.station.end()
            if request.path in ("/camera-hub/arm", "/camera-hub/disarm"):
                from camera_hub.arm import snapshot

                gpu.station.armed(snapshot()["armed"])
        except Exception:
            logger.exception("The station signal for training could not be written")
