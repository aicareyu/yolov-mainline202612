"""Annotation HTTP API. SAM2 is used only by the annotation segmentation routes."""

from flask import jsonify, request, send_file

from annotation.coco_export import export_coco, preview_coco
from annotation.coco_master import (
    get_master,
    list_masters,
    prepare_trainer,
    publish_master,
    reject_edit,
    validate_master,
    verify_master,
)
from annotation.quality_review import preview_quality, write_quality_report
from annotation.review_flags import preview_review_flags
from annotation.training_dataset_builder import (
    build_dataset,
    get_version,
    preview_dataset,
    verify_version,
)
from annotation.training_dataset_versions import (
    archive_version,
    audit_events,
    compare_versions,
    list_managed_versions,
    mark_verified,
    record_verification,
    restore_version,
    select_version,
    verification_history,
    version_details,
)
from annotation.training_readiness import preview_training_readiness, write_training_readiness
from annotation.roboflow_import import existing_import, import_source, preview_source
from annotation.sam2_engine.lifecycle import engine, validate_prompts
from annotation.store import AnnotationError
from annotation import assist, store
from new_part.auth import current_user
from project_mgmt.context import inspection_target
from project_mgmt.storage import ProjectError

READ_ROLES = {"admin", "maintenance", "operator"}
EDIT_ROLES = {"admin", "maintenance"}


def _json_error(message, status):
    return jsonify({"success": False, "error": message}), status


def _project():
    user = current_user()
    if not user:
        raise AnnotationError("Please sign in.", 401)
    if user.get("role") not in READ_ROLES:
        raise AnnotationError("You do not have permission for this annotation.", 403)
    target = inspection_target(None)
    if target is None:
        raise AnnotationError("Open a project before annotating. Station storage is not used.", 409)
    return user, target


def _editor():
    user, target = _project()
    if user.get("role") not in EDIT_ROLES:
        raise AnnotationError("Only maintenance or admin can change annotations.", 403)
    return target


def _actor():
    return current_user()["username"]


def _manager():
    user, target = _project()
    if user.get("role") not in EDIT_ROLES:
        raise AnnotationError("Only maintenance or admin can manage training dataset versions.", 403)
    return user, target


def _confirmed(body, message):
    if body.get("confirm") is not True:
        raise AnnotationError(message, 400)


def _call(fn):
    try:
        return jsonify({"success": True, **fn()})
    except AnnotationError as exc:
        payload = {"success": False, "error": exc.message}
        preview = getattr(exc, "preview", None)
        if preview is not None:
            payload["preview"] = preview
        return jsonify(payload), exc.status
    except ProjectError as exc:
        return _json_error(exc.message, exc.status)
    except Exception:
        return _json_error("Annotation action failed.", 500)


def register_annotation_routes(app):
    # Imported here because these routes use the helpers above.
    from annotation.datasets.routes import register_dataset_routes
    from annotation.importing.routes import register_import_routes
    from annotation.autolabel.routes import register_autolabel_routes
    from annotation.export_routes import register_export_routes
    from annotation.studio_routes import register_studio_routes

    register_import_routes(app)
    register_dataset_routes(app)
    register_studio_routes(app)
    register_export_routes(app)
    register_autolabel_routes(app)

    @app.route("/annotation/datasets", methods=["GET"])
    def annotation_datasets():
        def run():
            _user, target = _project()
            return {"datasets": store.list_datasets(target["folder"], target["projectId"])}

        return _call(run)

    @app.route("/annotation/datasets", methods=["POST"])
    def annotation_dataset_create():
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            dataset = store.create_dataset(
                target["folder"], target["projectId"], body.get("name"), body.get("view")
            )
            return {"dataset": dataset}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>", methods=["GET"])
    def annotation_dataset_open(dataset_id):
        def run():
            _user, target = _project()
            return {"dataset": store.get_dataset(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/images", methods=["GET"])
    def annotation_images(dataset_id):
        def run():
            _user, target = _project()
            return {"images": store.list_images(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/images", methods=["POST"])
    def annotation_image_register(dataset_id):
        upload = request.files.get("file")
        split = request.form.get("split") or "capture"

        def run():
            target = _editor()
            if upload is None:
                raise AnnotationError("Image file is not valid.", 400)
            image = store.register_image(
                target["folder"],
                target["projectId"],
                dataset_id,
                upload.filename,
                upload.read(),
                split,
            )
            return {"image": image}

        return _call(run)

    @app.route("/annotation/images/<image_id>", methods=["GET"])
    def annotation_image(image_id):
        def run():
            _user, target = _project()
            return {"image": store.get_image(target["folder"], target["projectId"], image_id)}

        return _call(run)

    @app.route("/annotation/images/<image_id>/file", methods=["GET"])
    def annotation_image_file(image_id):
        try:
            _user, target = _project()
            path = store.image_file(target["folder"], target["projectId"], image_id)
            return send_file(path)
        except AnnotationError as exc:
            return _json_error(exc.message, exc.status)
        except ProjectError as exc:
            return _json_error(exc.message, exc.status)
        except Exception:
            return _json_error("Image file could not be read.", 500)

    @app.route("/annotation/images/<image_id>/annotations", methods=["GET"])
    def annotation_list(image_id):
        def run():
            _user, target = _project()
            return {"annotations": store.list_annotations(target["folder"], target["projectId"], image_id)}

        return _call(run)

    @app.route("/annotation/annotations/<annotation_id>/revisions", methods=["GET"])
    def annotation_revisions(annotation_id):
        def run():
            _user, target = _project()
            return {"revisions": store.list_revisions(target["folder"], target["projectId"], annotation_id)}

        return _call(run)

    @app.route("/annotation/images/<image_id>/annotations", methods=["POST"])
    def annotation_create(image_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            return {
                "annotation": store.create_annotation(
                    target["folder"], target["projectId"], image_id, body, actor=_actor()
                )
            }

        return _call(run)

    @app.route("/annotation/annotations/<annotation_id>", methods=["PUT"])
    def annotation_update(annotation_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            return {
                "annotation": store.update_annotation(
                    target["folder"], target["projectId"], annotation_id, body, actor=_actor()
                )
            }

        return _call(run)

    @app.route("/annotation/annotations/<annotation_id>/accept", methods=["POST"])
    def annotation_accept(annotation_id):
        def run():
            target = _editor()
            return {"annotation": store.accept_annotation(target["folder"], target["projectId"], annotation_id, actor=_actor())}

        return _call(run)

    @app.route("/annotation/annotations/<annotation_id>/reject", methods=["POST"])
    def annotation_reject(annotation_id):
        def run():
            target = _editor()
            return {"annotation": store.reject_annotation(target["folder"], target["projectId"], annotation_id, actor=_actor())}

        return _call(run)

    @app.route("/annotation/annotations/<annotation_id>", methods=["DELETE"])
    def annotation_delete(annotation_id):
        def run():
            target = _editor()
            return store.delete_annotation(target["folder"], target["projectId"], annotation_id, actor=_actor())

        return _call(run)

    @app.route("/annotation/imports/rhs", methods=["GET"])
    def annotation_import_preview():
        def run():
            _user, target = _project()
            preview = preview_source()
            dataset_id = existing_import(target["folder"], target["projectId"])
            if dataset_id:
                preview["already_imported"] = True
                preview["dataset_id"] = dataset_id
                preview["message"] = (
                    "RHS Roboflow is already imported into RHS_Roboflow_Import. "
                    "Existing annotations were left unchanged."
                )
            return {"preview": preview}

        return _call(run)

    @app.route("/annotation/imports/rhs", methods=["POST"])
    def annotation_import_run():
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            if body.get("confirm") is not True:
                raise AnnotationError("Confirm the import before copying the dataset.", 400)
            return {"report": import_source(target["folder"], target["projectId"], body.get("mode") or "create")}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/coco/preview", methods=["GET"])
    def annotation_coco_preview(dataset_id):
        def run():
            _user, target = _project()
            return {"preview": preview_coco(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/coco", methods=["POST"])
    def annotation_coco_export(dataset_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            if body.get("confirm") is not True:
                raise AnnotationError("Confirm the export before writing COCO files.", 400)
            return {"report": export_coco(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/quality", methods=["GET"])
    def annotation_quality_preview(dataset_id):
        def run():
            _user, target = _project()
            return {"review": preview_quality(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/review-flags", methods=["GET"])
    def annotation_review_flags(dataset_id):
        def run():
            _user, target = _project()
            return {"review": preview_review_flags(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/datasets/<dataset_id>/quality", methods=["POST"])
    def annotation_quality_save(dataset_id):
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _project()
            if body.get("confirm") is not True:
                raise AnnotationError("Confirm the quality report before writing files.", 400)
            return {"report": write_quality_report(target["folder"], target["projectId"], dataset_id)}

        return _call(run)

    @app.route("/annotation/training-readiness", methods=["GET"])
    def annotation_training_readiness():
        def run():
            _user, target = _project()
            return {"assessment": preview_training_readiness(target["folder"], target["projectId"])}

        return _call(run)

    @app.route("/annotation/training-readiness", methods=["POST"])
    def annotation_training_readiness_save():
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _project()
            if body.get("confirm") is not True:
                raise AnnotationError("Confirm the training readiness report before writing files.", 400)
            return {"report": write_training_readiness(target["folder"], target["projectId"])}

        return _call(run)

    @app.route("/annotation/training-dataset/preview", methods=["GET"])
    def annotation_training_dataset_preview():
        dataset_id = (request.args.get("dataset_id") or "").strip() or None

        def run():
            _user, target = _project()
            return {
                "preview": preview_dataset(
                    target["folder"], target["projectId"], target["name"], dataset_id
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/build", methods=["POST"])
    def annotation_training_dataset_build():
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _project()
            if user.get("role") not in EDIT_ROLES:
                raise AnnotationError("Only maintenance or admin can build a training dataset.", 403)
            if body.get("confirm") is not True:
                raise AnnotationError("Confirm the dataset build before writing files.", 400)
            return {
                "report": build_dataset(
                    target["folder"],
                    target["projectId"],
                    target["name"],
                    (body.get("dataset_id") or "").strip() or None,
                    user.get("username"),
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/versions", methods=["GET"])
    def annotation_training_dataset_versions():
        dataset_id = (request.args.get("dataset_id") or "").strip() or None

        def run():
            _user, target = _project()
            return list_managed_versions(target["folder"], target["projectId"], dataset_id)

        return _call(run)

    @app.route("/annotation/training-dataset/versions/compare", methods=["GET"])
    def annotation_training_dataset_compare():
        version_a = (request.args.get("version_a") or "").strip()
        version_b = (request.args.get("version_b") or "").strip()

        def run():
            _user, target = _project()
            return {"comparison": compare_versions(target["folder"], target["projectId"], version_a, version_b)}

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>", methods=["GET"])
    def annotation_training_dataset_version(version_id):
        def run():
            _user, target = _project()
            loaded = get_version(target["folder"], target["projectId"], version_id)
            loaded["details"] = version_details(target["folder"], target["projectId"], version_id)
            return loaded

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/verify", methods=["GET"])
    def annotation_training_dataset_verify(version_id):
        def run():
            _user, target = _project()
            return {"verification": verify_version(target["folder"], target["projectId"], version_id)}

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/verify", methods=["POST"])
    def annotation_training_dataset_verify_record(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm the verification before recording it.")
            return {
                "verification": record_verification(
                    target["folder"], target["projectId"], version_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/verification-history", methods=["GET"])
    def annotation_training_dataset_verification_history(version_id):
        def run():
            _user, target = _project()
            return {"history": verification_history(target["folder"], target["projectId"], version_id)}

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/audit", methods=["GET"])
    def annotation_training_dataset_audit(version_id):
        def run():
            _user, target = _project()
            get_version(target["folder"], target["projectId"], version_id)
            return {"events": audit_events(target["folder"], target["projectId"], version_id)}

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/status", methods=["POST"])
    def annotation_training_dataset_status(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm the status change before updating the version.")
            if body.get("status") != "verified":
                raise AnnotationError("Status must be verified. Archive and restore use their own actions.", 400)
            return {
                "version": mark_verified(
                    target["folder"], target["projectId"], version_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/select", methods=["POST"])
    def annotation_training_dataset_select(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm the selection before choosing a dataset version.")
            return {
                "version": select_version(
                    target["folder"], target["projectId"], version_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/archive", methods=["POST"])
    def annotation_training_dataset_archive(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm the archive before updating the version.")
            return {
                "version": archive_version(
                    target["folder"], target["projectId"], version_id, user.get("username"), body.get("reason")
                )
            }

        return _call(run)

    @app.route("/annotation/training-dataset/versions/<version_id>/restore", methods=["POST"])
    def annotation_training_dataset_restore(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm the restore before updating the version.")
            return {
                "version": restore_version(
                    target["folder"], target["projectId"], version_id, user.get("username")
                )
            }

        return _call(run)

    @app.route("/annotation/coco-master/validate", methods=["POST"])
    def annotation_coco_master_validate():
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _manager()
            return {"report": validate_master(
                target["folder"], target["projectId"], (body.get("dataset_id") or "").strip(),
                body.get("split_mode") or "preserve", body.get("ratios"), body.get("seed"),
            )}

        return _call(run)

    @app.route("/annotation/coco-master/publish", methods=["POST"])
    def annotation_coco_master_publish():
        body = request.get_json(silent=True) or {}

        def run():
            user, target = _manager()
            _confirmed(body, "Confirm before publishing an immutable dataset version.")
            return {"version": publish_master(
                target["folder"], target["projectId"], (body.get("dataset_id") or "").strip(),
                user.get("username") or "", body.get("version_name"),
                body.get("split_mode") or "preserve", body.get("ratios"), body.get("seed"),
            )}

        return _call(run)

    @app.route("/annotation/coco-master/versions", methods=["GET"])
    def annotation_coco_master_versions():
        dataset_id = (request.args.get("dataset_id") or "").strip() or None

        def run():
            _user, target = _project()
            return list_masters(target["folder"], target["projectId"], dataset_id)

        return _call(run)

    @app.route("/annotation/coco-master/versions/<version_id>", methods=["GET"])
    def annotation_coco_master_version(version_id):
        def run():
            _user, target = _project()
            return {"version": get_master(target["folder"], target["projectId"], version_id)}

        return _call(run)

    @app.route("/annotation/coco-master/versions/<version_id>/verify", methods=["GET"])
    def annotation_coco_master_verify(version_id):
        def run():
            _user, target = _project()
            return {"verification": verify_master(target["folder"], target["projectId"], version_id)}

        return _call(run)

    @app.route("/annotation/coco-master/versions/<version_id>/prepare", methods=["POST"])
    def annotation_coco_master_prepare(version_id):
        body = request.get_json(silent=True) or {}

        def run():
            _user, target = _project()
            return {"preparation": prepare_trainer(
                target["folder"], target["projectId"], version_id, (body.get("trainer_id") or "").strip(),
            )}

        return _call(run)

    @app.route("/annotation/coco-master/versions/<version_id>/edit", methods=["POST"])
    def annotation_coco_master_edit(version_id):
        def run():
            _user, target = _manager()
            reject_edit(target["folder"], target["projectId"], version_id)
            return {}

        return _call(run)

    @app.route("/annotation/sam2/status", methods=["GET"])
    def annotation_sam2_status():
        def run():
            _project()
            return {"sam2": engine.status()}

        return _call(run)

    @app.route("/annotation/sam2/load", methods=["POST"])
    def annotation_sam2_load():
        def run():
            _editor()
            return {"sam2": engine.load()}

        return _call(run)

    @app.route("/annotation/sam2/unload", methods=["POST"])
    def annotation_sam2_unload():
        def run():
            _editor()
            return {"sam2": engine.unload()}

        return _call(run)

    @app.route("/annotation/images/<image_id>/sam2/predict", methods=["POST"])
    def annotation_sam2_predict(image_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            image = store.get_image(target["folder"], target["projectId"], image_id)
            prompts = validate_prompts(body, image["width"], image["height"])
            path = store.image_file(target["folder"], target["projectId"], image_id)
            return engine.predict(
                path, prompts, target["projectId"], image_id, image["width"], image["height"]
            )

        return _call(run)

    @app.route("/annotation/images/<image_id>/sam2/accept", methods=["POST"])
    def annotation_sam2_accept(image_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            return {"annotation": assist.save_candidate(
                target["folder"], target["projectId"], image_id, "sam2", body, "draft", actor=_actor())}

        return _call(run)

    @app.route("/annotation/images/<image_id>/sam2/reject", methods=["POST"])
    def annotation_sam2_reject(image_id):
        body = request.get_json(silent=True) or {}

        def run():
            target = _editor()
            return {"annotation": assist.save_candidate(
                target["folder"], target["projectId"], image_id, "sam2", body, "rejected", actor=_actor())}

        return _call(run)

