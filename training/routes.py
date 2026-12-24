"""Training configuration HTTP API. Only the routes in run_routes.py start training."""

from flask import jsonify, request

from annotation.training_dataset_versions import list_managed_versions, version_details
from new_part.auth import current_user
from project_mgmt.context import inspection_target
from project_mgmt.storage import ProjectError
from runtime import project_model
from training.base import TrainingError
from training.configuration import (
    archive_configuration,
    copy_revision,
    create_configuration,
    get_configuration,
    list_configurations,
    list_revisions,
    update_configuration,
    validate_configuration,
)
from training.environment import inspect_environment
from training.execution.engine import (
    assess_recovery,
    claim_job,
    create_worker,
    decide_recovery,
    execution_status,
    get_execution,
    heartbeat,
    list_events,
    release_job,
    requeue_execution,
    simulation_enabled,
)
from training.execution.simulator import simulate
from training.models.registry import (
    activate_model,
    families_payload,
    get_model,
    inspect_manifest,
    list_models,
    list_versions,
    output_contract,
    register_model,
)
from training.jobs import (
    cancel_job,
    create_job,
    get_job,
    list_history,
    list_jobs,
    list_queue,
    queue_job,
    set_priority,
    validate_job,
)
from training.preflight import preflight
from training.registry import list_trainers

READ_ROLES = {"admin", "maintenance", "operator"}
EDIT_ROLES = {"admin", "maintenance"}


def _json_error(message, status):
    return jsonify({"success": False, "error": message}), status


def _user():
    user = current_user()
    if not user:
        raise TrainingError("Please sign in.", 401)
    if user.get("role") not in READ_ROLES:
        raise TrainingError("You do not have permission for training configuration.", 403)
    return user


def _project():
    user = _user()
    target = inspection_target(None)
    if target is None:
        raise TrainingError("Open a project before preparing training. Station storage is not used.", 409)
    return user, target


def _editor(message="Only maintenance or admin can change training configuration."):
    user, target = _project()
    if user.get("role") not in EDIT_ROLES:
        raise TrainingError(message, 403)
    return user, target


def _confirmed(body, message):
    if not isinstance(body, dict) or body.get("confirm") is not True:
        raise TrainingError(message, 400)


def _call(fn):
    try:
        return jsonify({"success": True, **fn()})
    except TrainingError as exc:
        return _json_error(exc.message, exc.status)
    except ProjectError as exc:
        return _json_error(exc.message, exc.status)
    except Exception:
        return _json_error("Training configuration action failed.", 500)


def register_training_routes(app):
    from training.evaluation_routes import register_evaluation_routes
    from training.run_routes import register_run_routes

    register_run_routes(app, _call, _project, _editor, _confirmed)
    register_evaluation_routes(app, _call, _project, _editor, _confirmed)

    @app.route("/training/trainers", methods=["GET"])
    def training_trainers():
        def run():
            _user()
            return {"trainers": list_trainers(), "execution_available": False}

        return _call(run)

    @app.route("/training/environment", methods=["GET"])
    def training_environment():
        def run():
            _user()
            return {"environment": inspect_environment()}

        return _call(run)

    @app.route("/training/overview", methods=["GET"])
    def training_overview():
        def run():
            _user, target = _project()
            managed = list_managed_versions(target["folder"], target["projectId"])
            verified = []
            for item in managed["versions"]:
                if item.get("lifecycle") != "verified" or item.get("last_verification_result") != "passed":
                    continue
                details = version_details(target["folder"], target["projectId"], item["version_id"])
                verified.append({
                    "version_id": item["version_id"],
                    "dataset_name": item.get("dataset_name"),
                    "lifecycle": item.get("lifecycle"),
                    "selected": item.get("selected"),
                    "image_count": item.get("image_count"),
                    "annotation_count": item.get("annotation_count"),
                    "split_counts": details.get("split_counts"),
                    "classes": details.get("classes"),
                })
            configurations = list_configurations(target["folder"], target["projectId"])
            message = "Select a verified dataset version before creating a training configuration." if not verified else ""
            return {
                "project_id": target["projectId"],
                "project_name": target["name"],
                "dataset_versions": verified,
                "dataset_message": managed["message"] or message,
                "trainers": list_trainers(),
                "configuration_count": len(configurations),
                "execution_available": False,
                "message": "Training execution is not available in this development phase.",
            }

        return _call(run)

    @app.route("/training/configurations", methods=["GET"])
    def training_configurations():
        def run():
            _user, target = _project()
            configurations = list_configurations(target["folder"], target["projectId"])
            return {
                "configurations": configurations,
                "message": "" if configurations else "No training configurations have been saved.",
            }

        return _call(run)

    @app.route("/training/configurations", methods=["POST"])
    def training_configuration_create():
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor()
            _confirmed(body, "Confirm the training configuration before saving it.")
            return {"configuration": create_configuration(target["folder"], target["projectId"], user.get("username"), body)}

        return _call(run)

    @app.route("/training/configurations/<configuration_id>", methods=["GET"])
    def training_configuration_detail(configuration_id):
        def run():
            _user, target = _project()
            return {"configuration": get_configuration(target["folder"], target["projectId"], configuration_id)}

        return _call(run)

    @app.route("/training/configurations/<configuration_id>", methods=["PUT"])
    def training_configuration_update(configuration_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor()
            _confirmed(body, "Confirm the training configuration before saving it.")
            return {
                "configuration": update_configuration(
                    target["folder"], target["projectId"], configuration_id, user.get("username"), body
                )
            }

        return _call(run)

    @app.route("/training/configurations/<configuration_id>/revisions", methods=["GET"])
    def training_configuration_revisions(configuration_id):
        def run():
            _user, target = _project()
            return {"revisions": list_revisions(target["folder"], target["projectId"], configuration_id)}

        return _call(run)

    @app.route("/training/configurations/<configuration_id>/revisions/<int:revision>/draft", methods=["POST"])
    def training_configuration_copy(configuration_id, revision):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor()
            _confirmed(body, "Confirm the new draft before saving it.")
            return {
                "configuration": copy_revision(
                    target["folder"], target["projectId"], configuration_id, revision, user.get("username"), body.get("name")
                )
            }

        return _call(run)

    @app.route("/training/configurations/<configuration_id>/validate", methods=["POST"])
    def training_configuration_validate(configuration_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor()
            _confirmed(body, "Confirm validation before marking the configuration validated.")
            return {
                "configuration": validate_configuration(
                    target["folder"], target["projectId"], configuration_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/training/configurations/<configuration_id>/archive", methods=["POST"])
    def training_configuration_archive(configuration_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor()
            _confirmed(body, "Confirm the archive before updating the configuration.")
            return {
                "configuration": archive_configuration(
                    target["folder"], target["projectId"], configuration_id, user.get("username"), body.get("reason")
                )
            }

        return _call(run)

    @app.route("/training/preflight", methods=["POST"])
    def training_preflight():
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _project()
            configuration_id = (body.get("configuration_id") or "").strip()
            if not configuration_id:
                raise TrainingError("Select a training configuration.", 400)
            return {"preflight": preflight(target["folder"], target["projectId"], configuration_id)}

        return _call(run)

    @app.route("/training/jobs", methods=["GET"])
    def training_jobs():
        def run():
            _user, target = _project()
            return list_jobs(target["folder"], target["projectId"])

        return _call(run)

    @app.route("/training/jobs", methods=["POST"])
    def training_job_create():
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training jobs.")
            _confirmed(body, "Confirm the training job before creating it.")
            return {"job": create_job(target["folder"], target["projectId"], user.get("username"), body)}

        return _call(run)

    @app.route("/training/jobs/<job_id>", methods=["GET"])
    def training_job_detail(job_id):
        def run():
            _user, target = _project()
            return {"job": get_job(target["folder"], target["projectId"], job_id)}

        return _call(run)

    @app.route("/training/jobs/<job_id>/validate", methods=["POST"])
    def training_job_validate(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training jobs.")
            _confirmed(body, "Confirm validation before checking this job.")
            return {"job": validate_job(target["folder"], target["projectId"], job_id, user.get("username"))}

        return _call(run)

    @app.route("/training/jobs/<job_id>/queue", methods=["POST"])
    def training_job_queue(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training jobs.")
            _confirmed(body, "Confirm before adding this job to the queue.")
            return {"job": queue_job(target["folder"], target["projectId"], job_id, user.get("username"))}

        return _call(run)

    @app.route("/training/jobs/<job_id>/priority", methods=["POST"])
    def training_job_priority(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training jobs.")
            _confirmed(body, "Confirm the priority change before saving it.")
            return {
                "job": set_priority(
                    target["folder"], target["projectId"], job_id, user.get("username"), body.get("priority")
                )
            }

        return _call(run)

    @app.route("/training/jobs/<job_id>/cancel", methods=["POST"])
    def training_job_cancel(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training jobs.")
            _confirmed(body, "Confirm cancellation before updating this job.")
            return {
                "job": cancel_job(
                    target["folder"], target["projectId"], job_id, user.get("username"), body.get("reason")
                )
            }

        return _call(run)

    @app.route("/training/jobs/<job_id>/history", methods=["GET"])
    def training_job_history(job_id):
        def run():
            _user, target = _project()
            return {
                "history": list_history(target["folder"], target["projectId"], job_id),
                "execution_available": False,
            }

        return _call(run)

    @app.route("/training/queue", methods=["GET"])
    def training_queue():
        def run():
            _user, target = _project()
            return list_queue(target["folder"], target["projectId"])

        return _call(run)

    @app.route("/training/execution/status", methods=["GET"])
    def training_execution_status():
        def run():
            _user, target = _project()
            return {"execution": execution_status(target["folder"], target["projectId"])}

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>", methods=["GET"])
    def training_execution_job(job_id):
        def run():
            _user, target = _project()
            return {"execution": get_execution(target["folder"], target["projectId"], job_id)}

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/events", methods=["GET"])
    def training_execution_events(job_id):
        def run():
            _user, target = _project()
            return {
                "events": list_events(target["folder"], target["projectId"], job_id),
                "execution_available": False,
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/claim", methods=["POST"])
    def training_execution_claim(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm the execution claim before taking ownership.")
            return {
                "execution": claim_job(
                    target["folder"], target["projectId"], job_id, body.get("worker_id"),
                    user.get("username"), simulation=bool(body.get("simulation")) and simulation_enabled(),
                )
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/heartbeat", methods=["POST"])
    def training_execution_heartbeat(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm the heartbeat before extending the lease.")
            _ = user
            return {
                "execution": heartbeat(
                    target["folder"], target["projectId"], job_id, body.get("worker_id")
                )
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/release", methods=["POST"])
    def training_execution_release(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm the release before dropping ownership.")
            return {
                "execution": release_job(
                    target["folder"], target["projectId"], job_id, body.get("worker_id"),
                    user.get("username"), body.get("reason"),
                )
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/recovery-assessment", methods=["POST"])
    def training_execution_recovery(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm the recovery assessment before recording it.")
            return {
                "execution": assess_recovery(
                    target["folder"], target["projectId"], job_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/training/execution/workers", methods=["POST"])
    def training_execution_worker():
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm worker registration before creating an identity.")
            return {"worker": create_worker(target["folder"], target["projectId"], body.get("metadata"))}

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/recovery-decision", methods=["POST"])
    def training_execution_decision(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm this recovery decision before changing the lease.")
            return {
                "execution": decide_recovery(
                    target["folder"], target["projectId"], job_id, user.get("username"),
                    body.get("decision"), body.get("reason"),
                )
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/requeue", methods=["POST"])
    def training_execution_requeue(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can manage training execution.")
            _confirmed(body, "Confirm explicit requeue before the job can be claimed again.")
            return {
                "execution": requeue_execution(
                    target["folder"], target["projectId"], job_id, user.get("username"), body.get("reason")
                )
            }

        return _call(run)

    @app.route("/training/execution/jobs/<job_id>/simulate", methods=["POST"])
    def training_execution_simulate(job_id):
        body = request.get_json(silent=True) or {}

        def run():
            if not simulation_enabled():
                raise TrainingError("Simulation controls are not available.", 404)
            user, target = _project()
            if user.get("role") != "admin":
                raise TrainingError("Simulation controls are limited to an administrator.", 403)
            _confirmed(body, "Confirm this simulated execution step.")
            return {
                "execution": simulate(
                    target["folder"], target["projectId"], job_id, body.get("worker_id"),
                    body.get("action"), user.get("username"),
                )
            }

        return _call(run)

    @app.route("/training/models", methods=["GET"])
    def training_models():
        def run():
            _user, target = _project()
            return list_models(target["folder"], target["projectId"])

        return _call(run)

    @app.route("/training/models/families", methods=["GET"])
    def training_model_families():
        def run():
            _user()
            return families_payload()

        return _call(run)

    @app.route("/training/models/contract/<trainer_id>", methods=["GET"])
    def training_model_contract(trainer_id):
        def run():
            _user()
            return {"contract": output_contract(trainer_id)}

        return _call(run)

    @app.route("/training/models/versions", methods=["GET"])
    def training_model_versions():
        def run():
            _user, target = _project()
            return list_versions(target["folder"], target["projectId"], request.args.get("name"))

        return _call(run)

    @app.route("/training/models/validate", methods=["POST"])
    def training_model_validate():
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _project()
            return {"validation": inspect_manifest(target["folder"], body.get("manifest"), body.get("required_capabilities"))}

        return _call(run)

    @app.route("/training/models/register", methods=["POST"])
    def training_model_register():
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can register model packages.")
            _confirmed(body, "Confirm model registration. This does not train a model or run inference.")
            return register_model(target["folder"], target["projectId"], user.get("username"), body.get("manifest"))

        return _call(run)

    @app.route("/training/models/<model_id>", methods=["GET"])
    def training_model_detail(model_id):
        def run():
            _user, target = _project()
            return get_model(target["folder"], target["projectId"], model_id)

        return _call(run)

    @app.route("/training/models/<model_id>/capabilities", methods=["GET"])
    def training_model_capabilities(model_id):
        def run():
            _user, target = _project()
            model = get_model(target["folder"], target["projectId"], model_id)["model"]
            return {
                "model_id": model["model_id"],
                "capabilities": model["capabilities"],
                "model_family": model["model_family"],
                "inference_available": False,
                "execution_available": False,
            }

        return _call(run)

    @app.route("/training/models/<model_id>/activate", methods=["POST"])
    def training_model_activate(model_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _editor("Only maintenance or admin can select the active model.")
            _confirmed(body, "Confirm the active model version.")
            project_model.prepare(target["folder"], target["projectId"], model_id)
            return activate_model(
                target["folder"], target["projectId"], user.get("username"), model_id,
                body.get("tool_id"), body.get("reason"),
            )

        return _call(run)
