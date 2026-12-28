"""HTTP API of registered models and their evaluations."""

import io

from flask import request, send_file

from runtime import project_model
from training import backends, evaluation, packages, runs
from training.base import TrainingError
from training.models import expected, registry
from training.process import gpu

LONGEST_SIDE = 1600


def register_evaluation_routes(app, call, project, editor, confirmed):
    models, base, parts = "/training/models", "/training/evaluations", "/training/expected-parts"

    def edit():
        user, target = editor("Only maintenance or admin can manage models.")
        return target["folder"], target["projectId"], user.get("username")

    def read():
        _user, target = project()
        return target["folder"], target["projectId"]

    def change(work, message="Confirm this change."):
        def run():
            place = edit()
            body = request.get_json(silent=True)
            confirmed(body, message)
            return work(*place, body)

        return call(run)

    def file(find, **options):
        found = {}

        def run():
            found["path"], found["name"] = find()
            return {}

        answer = call(run)
        return send_file(found["path"], download_name=found["name"], **options) if found else answer

    def shown(folder, project_id, model):
        source = model["source"] or {}
        reason = project_model.unsuitable(model)
        return {**model, "inspection": {"usable": reason is None, "reason": reason, "refused": project_model.refusal(folder, project_id, model)}, "model": backends.label(source["architecture"]) if source else model["model_family"],
                "active": packages.TOOL in model["active_for"], "can_evaluate": bool(source and model["weights_present"])}

    # Models -----------------------------------------------------------------
    @app.route(f"{models}/overview", methods=["GET"])
    def training_model_overview():
        def run():
            from runtime import dfine_torch as station

            folder, project_id = read()
            found = [shown(folder, project_id, item) for item in registry.list_models(folder, project_id)["models"]]
            found.sort(key=lambda item: item["registered_at"], reverse=True)
            earlier = registry.earlier_model(folder, project_id, packages.TOOL)
            return {"models": found, "evaluations": evaluation.list_evaluations(folder, project_id), "earlier": earlier and shown(folder, project_id, earlier),
                    "station_model": station.weights_ready() and packages.station_model(folder, project_id) is None,
                    "expected": expected.saved(folder, project_id)}

        return call(run)

    @app.route(f"{models}/from-run", methods=["POST"])
    def training_model_from_run():
        return change(lambda folder, project_id, user, body: packages.add_run(folder, project_id, user, body.get("job_id"), body.get("name")))

    @app.route(f"{models}/from-station", methods=["POST"])
    def training_model_from_station():
        return change(lambda folder, project_id, user, _body: packages.add_station(folder, project_id, user))

    @app.route(f"{models}/deactivate", methods=["POST"])
    def training_model_deactivate():
        return change(lambda folder, project_id, user, body: registry.deactivate_model(folder, project_id, user, packages.TOOL, body.get("reason")))

    @app.route(f"{models}/rollback", methods=["POST"])
    def training_model_rollback():
        def back(folder, project_id, user, body):
            earlier, seen = registry.earlier_model(folder, project_id, packages.TOOL), body.get("model_id")
            if earlier and seen in (None, earlier["model_id"]):
                seen = earlier["model_id"]
                project_model.prepare(folder, project_id, seen)
            return registry.roll_back(folder, project_id, user, packages.TOOL, body.get("reason"), seen)

        return change(back)

    @app.route(f"{models}/compare", methods=["GET"])
    def training_model_compare():
        return call(lambda: {"evaluations": evaluation.compare(*read(), request.args.get("version_id"), request.args.get("split"))})

    @app.route(f"{models}/<model_id>/weights", methods=["GET"])
    def training_model_weights(model_id):
        def find():
            folder, project_id, _user = edit()
            return packages.weights_file(folder, project_id, model_id)

        return file(find, as_attachment=True)

    @app.route(f"{models}/<model_id>/page", methods=["GET"])
    def training_model_page(model_id):
        def run():
            folder, project_id = read()
            model = shown(folder, project_id, registry.get_model(folder, project_id, model_id)["model"])
            version = runs._version(folder, project_id, (model["dataset"] or {}).get("version_id") or "")
            names = runs._dataset_names(folder, project_id)
            return {"model": {**model, "trained_on": {"dataset": names.get(version["dataset_id"], ""), "version": version["version_name"]} if version else None},
                    "evaluations": evaluation.list_evaluations(folder, project_id, model_id)}

        return call(run)

    # Expected parts of each camera view -----------------------------------------
    @app.route(f"{parts}/photo/<image_id>", methods=["GET"])
    def training_expected_photo(image_id):
        return call(lambda: expected.places_of(*read(), image_id))

    @app.route(f"{parts}/<view>/<frame>", methods=["POST"])
    def training_expected_save(view, frame):
        return change(lambda folder, project_id, user, body: {"expected": expected.save(folder, project_id, user, view, frame, body.get("image_id"), body.get("reach", expected.REACH))})

    @app.route(f"{parts}/<view>/<frame>/remove", methods=["POST"])
    def training_expected_remove(view, frame):
        return change(lambda folder, project_id, _user, _body: {"expected": expected.remove(folder, project_id, view, frame)})

    # Evaluations -------------------------------------------------------------
    @app.route(base, methods=["POST"])
    def training_evaluation_start():
        return change(lambda folder, project_id, user, body: {"evaluation": evaluation.start(folder, project_id, user, body)}, "Confirm the start.")

    @app.route(base, methods=["GET"])
    def training_evaluations():
        return call(lambda: {"evaluations": evaluation.list_evaluations(*read()), "station": gpu.station_busy(gpu.area())})

    @app.route(f"{base}/<evaluation_id>", methods=["GET"])
    def training_evaluation(evaluation_id):
        def run():
            place = read()
            try:
                confidence, offset = float(request.args.get("confidence", evaluation.CONFIDENCE)), int(request.args.get("offset", 0))
            except ValueError:
                raise TrainingError("These settings are not valid.", 400)
            if not evaluation.LOWEST <= confidence <= 1 or offset < 0:
                raise TrainingError("These settings are not valid.", 400)
            return {"evaluation": evaluation.get(*place, evaluation_id, confidence, offset, request.args.get("mistakes") == "1", request.args.get("beside"))}

        return call(run)

    @app.route(f"{base}/<evaluation_id>/stop", methods=["POST"])
    def training_evaluation_stop(evaluation_id):
        return change(lambda folder, project_id, _user, _body: {"evaluation": evaluation.stop(folder, project_id, evaluation_id)})

    @app.route(f"{base}/<evaluation_id>/photos/<int:number>", methods=["GET"])
    def training_evaluation_photo(evaluation_id, number):
        def find():
            return _picture(evaluation.photo_file(*read(), evaluation_id, number)), "photo.jpg"

        return file(find, mimetype="image/jpeg", max_age=3600)


def _picture(path):
    """The stored pixels without following a rotation tag, small enough for the page."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.draft("RGB", (LONGEST_SIDE, LONGEST_SIDE))
            picture = image.convert("RGB")
    except OSError:
        raise TrainingError("The photo cannot be read.", 409)
    picture.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
    target = io.BytesIO()
    picture.save(target, "JPEG", quality=88)
    target.seek(0)
    return target
