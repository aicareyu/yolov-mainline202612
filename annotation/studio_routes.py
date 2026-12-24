"""HTTP API for the Annotation Studio and for review. Operators can read; maintenance and admin can change."""

from flask import request, send_file

from annotation import assist, reviews, studio
from annotation.datasets.routes import _body, change, image_filters, read
from annotation.datasets.thumbnails import close_ups
from annotation.importing.routes import _csv_line
from annotation.routes import _call, _confirmed, _json_error, _project
from annotation.store import AnnotationError
from project_mgmt.storage import ProjectError

IMAGE = "/annotation/images/<image_id>"
DATASET = "/annotation/datasets/<dataset_id>"


def register_studio_routes(app):
    @app.route(f"{IMAGE}/studio", methods=["GET"])
    def studio_open(image_id):
        filters = image_filters()
        return read(lambda folder, project: studio.open_image(folder, project, image_id, **filters))

    @app.route(f"{IMAGE}/changes", methods=["POST"])
    def studio_changes(image_id):
        body = _body()
        return change(lambda folder, project, actor: {
            "annotations": studio.apply_changes(folder, project, image_id, actor, body.get("changes"))})

    @app.route("/annotation/annotations/<annotation_id>/mask", methods=["GET"])
    def studio_mask(annotation_id):
        found = {}

        def run():
            _user, target = _project()
            found["path"] = studio.mask_file(target["folder"], target["projectId"], annotation_id)
            return {}

        answer = _call(run)
        return send_file(found["path"], mimetype="image/png") if "path" in found else answer

    @app.route("/annotation/annotations/<annotation_id>/outline", methods=["GET"])
    def studio_outline(annotation_id):
        return read(lambda folder, project: studio.mask_outline(folder, project, annotation_id))

    @app.route("/annotation/assist", methods=["GET"])
    def assist_list():
        return read(lambda _folder, _project_id: {"assistants": assist.list_assistants()})

    @app.route(f"{IMAGE}/assist/<name>/predict", methods=["POST"])
    def assist_predict(image_id, name):
        body = _body()
        return change(lambda folder, project, _actor: assist.predict(folder, project, image_id, name, body))

    @app.route(f"{IMAGE}/assist/<name>/keep", methods=["POST"])
    def assist_keep(image_id, name):
        body = _body()
        return change(lambda folder, project, actor: assist.keep(folder, project, image_id, name, body, actor))

    @app.route(f"{IMAGE}/review", methods=["GET"])
    def review_image(image_id):
        return read(lambda folder, project: reviews.image_review(folder, project, image_id))

    @app.route(f"{IMAGE}/comments", methods=["POST"])
    def review_comment(image_id):
        body = _body()
        return change(lambda folder, project, actor: reviews.add_comment(
            folder, project, image_id, actor, body.get("text"), body.get("annotation_id")))

    @app.route(f"{IMAGE}/correction", methods=["POST"])
    def review_image_correction(image_id):
        body = _body()
        return change(lambda folder, project, actor: reviews.set_image_correction(
            folder, project, image_id, actor, body.get("needed") is True, body.get("text")))

    @app.route(f"{DATASET}/review", methods=["GET"])
    def review_queue(dataset_id):
        query, filters = request.args, image_filters()
        return read(lambda folder, project: reviews.queue(
            folder, project, dataset_id, offset=query.get("offset", 0, type=int), limit=query.get("limit", 24, type=int), **filters))

    @app.route(f"{IMAGE}/close-ups", methods=["GET"])
    def review_close_ups(image_id):
        try:
            _user, target = _project()
            sheet = close_ups(target["folder"], target["projectId"], image_id, request.args.get("ids", "")[:2000].split(","))
        except (AnnotationError, ProjectError) as exc:
            return _json_error(exc.message, exc.status)
        response = send_file(sheet, mimetype="image/jpeg")
        response.headers["Cache-Control"] = "private, max-age=3600"  # The page adds the newest revision to the address.
        return response

    @app.route(f"{DATASET}/review/accept", methods=["POST"])
    def review_accept(dataset_id):
        body = _body()

        def run(folder, project, actor):
            _confirmed(body, "Confirm before accepting annotations.")
            return reviews.accept_images(folder, project, dataset_id, actor, body.get("image_ids"), body.get("seen"),
                                         include_model=body.get("include_model") is True)

        return change(run)

    @app.route(f"{DATASET}/audit.csv", methods=["GET"])
    def review_audit(dataset_id):
        try:
            _user, target = _project()
            report = reviews.audit_csv(target["folder"], target["projectId"], dataset_id, _csv_line)
        except (AnnotationError, ProjectError) as exc:
            return _json_error(exc.message, exc.status)
        return send_file(report, mimetype="text/csv", as_attachment=True, download_name=f"audit-trail-{dataset_id[:8]}.csv")
