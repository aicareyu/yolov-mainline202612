"""HTTP API for dataset management. Operators can read; maintenance and admin can change."""

from flask import request, send_file

from annotation.datasets import copying, manage, splits, stats
from annotation.datasets.thumbnails import thumbnail
from annotation.routes import _call, _confirmed, _json_error, _manager, _project
from annotation.store import AnnotationError
from project_mgmt.storage import ProjectError

BASE = "/annotation/datasets/<dataset_id>"


def read(function):
    def run():
        _user, target = _project()
        return function(target["folder"], target["projectId"])

    return _call(run)


def change(function, admin=False):
    def run():
        user, target = _manager()
        if admin and user.get("role") != "admin":
            raise AnnotationError("Only admin can archive a dataset.", 403)
        return function(target["folder"], target["projectId"], user["username"])

    return _call(run)


def image_filters():
    query = request.args
    return {"search": query.get("search", "").strip()[:200], "split": query.get("split", ""),
            "state": query.get("state", ""), "category": query.get("category", type=int)}


def register_dataset_routes(app):
    @app.route("/annotation/datasets/summary", methods=["GET"])
    def dataset_summaries():
        return read(lambda folder, project: {"datasets": stats.list_summaries(folder, project)})

    @app.route(BASE, methods=["PATCH"])
    def dataset_update(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: {
            "dataset": manage.update_dataset(folder, project, dataset_id, actor, body)})

    @app.route(BASE, methods=["DELETE"])
    def dataset_archive(dataset_id):
        """Archives only. Rows and files stay in the project."""
        return change(lambda folder, project, actor: {
            "dataset": manage.archive_dataset(folder, project, dataset_id, actor)}, admin=True)

    @app.route(f"{BASE}/restore", methods=["POST"])
    def dataset_restore(dataset_id):
        return change(lambda folder, project, actor: {
            "dataset": manage.restore_dataset(folder, project, dataset_id, actor)})

    @app.route(f"{BASE}/duplicate", methods=["POST"])
    def dataset_duplicate(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: {
            "dataset": copying.duplicate_dataset(folder, project, dataset_id, actor, body.get("name"))})

    @app.route(f"{BASE}/resume-copy", methods=["POST"])
    def dataset_resume_copy(dataset_id):
        return change(lambda folder, project, actor: {
            "dataset": copying.resume_copy(folder, project, dataset_id, actor)})

    @app.route(f"{BASE}/statistics", methods=["GET"])
    def dataset_statistics(dataset_id):
        return read(lambda folder, project: {"statistics": stats.statistics(folder, project, dataset_id)})

    @app.route(f"{BASE}/splits", methods=["POST"])
    def dataset_split(dataset_id):
        body = _body()

        def run(folder, project, actor):
            _confirmed(body, "Confirm before changing the split.")
            return {"split": splits.apply_split(
                folder, project, dataset_id, actor, body.get("ratios"), body.get("seed"), body.get("scope"))}

        return change(run)

    @app.route(f"{BASE}/browse", methods=["GET"])
    def dataset_browse(dataset_id):
        query, filters = request.args, image_filters()
        return read(lambda folder, project: manage.browse_images(
            folder, project, dataset_id, offset=query.get("offset", 0, type=int), limit=query.get("limit", 60, type=int), **filters))

    @app.route(f"{BASE}/images/split", methods=["POST"])
    def dataset_images_split(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: manage.set_split(
            folder, project, dataset_id, actor, body.get("image_ids"), body.get("split")))

    @app.route(f"{BASE}/images/remove", methods=["POST"])
    def dataset_images_remove(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: manage.remove_images(
            folder, project, dataset_id, actor, body.get("image_ids")))

    @app.route(f"{BASE}/images/restore", methods=["POST"])
    def dataset_images_restore(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: manage.restore_images(
            folder, project, dataset_id, actor, body.get("image_ids")))

    @app.route(f"{BASE}/images/removed", methods=["GET"])
    def dataset_images_removed(dataset_id):
        query = request.args
        return read(lambda folder, project: manage.list_removed(
            folder, project, dataset_id, query.get("offset", 0, type=int), query.get("limit", 60, type=int)))

    @app.route("/annotation/images/<image_id>/thumbnail", methods=["GET"])
    def dataset_thumbnail(image_id):
        try:
            _user, target = _project()
            path = thumbnail(target["folder"], target["projectId"], image_id)
        except (AnnotationError, ProjectError) as exc:
            return _json_error(exc.message, exc.status)
        response = send_file(path, mimetype="image/jpeg")
        response.headers["Cache-Control"] = "private, max-age=86400"
        return response

    @app.route(f"{BASE}/categories", methods=["GET"])
    def dataset_categories(dataset_id):
        return read(lambda folder, project: {"categories": manage.list_categories(folder, project, dataset_id)})

    @app.route(f"{BASE}/categories", methods=["POST"])
    def dataset_category_add(dataset_id):
        body = _body()
        return change(lambda folder, project, actor: {
            "categories": manage.add_category(folder, project, dataset_id, actor, body.get("name"))})

    @app.route(f"{BASE}/categories/<int:class_id>", methods=["PATCH"])
    def dataset_category_rename(dataset_id, class_id):
        body = _body()
        return change(lambda folder, project, actor: {
            "categories": manage.rename_category(folder, project, dataset_id, actor, class_id, body.get("name"))})

    @app.route(f"{BASE}/categories/<int:class_id>", methods=["DELETE"])
    def dataset_category_delete(dataset_id, class_id):
        return change(lambda folder, project, actor: {
            "categories": manage.delete_category(folder, project, dataset_id, actor, class_id)})


def _body():
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}
