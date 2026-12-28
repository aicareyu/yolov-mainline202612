"""HTTP API for dataset imports and the platform page."""

import csv
import io
import json

from flask import Response, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from annotation.importing import jobs
from annotation.importing.limits import load_limits
from annotation.routes import EDIT_ROLES, _call, _json_error, _project
from annotation.store import AnnotationError
from new_part.auth import load_users
from project_mgmt.storage import ProjectError


def register_import_routes(app):
    @app.route("/platform", methods=["GET"])
    def platform_page():
        return render_template("platform.html", accounts=sorted(load_users()))

    @app.route("/annotation/imports", methods=["GET"])
    def annotation_imports():
        def run():
            _user, target = _project()
            return {
                "project": {"projectId": target["projectId"], "name": target["name"]},
                "imports": jobs.list_imports(target["folder"], target["projectId"]),
            }

        return _call(run)

    @app.route("/annotation/imports", methods=["POST"])
    def annotation_import_create():
        def run():
            user, target = _importer()
            body = _body()
            return {"import": jobs.create_import(
                target["folder"], target["projectId"], user["username"], body.get("name"), body.get("source_type"))}

        return _call(run)

    @app.route("/annotation/imports/<import_id>", methods=["GET"])
    def annotation_import(import_id):
        def run():
            _user, target = _project()
            return {"import": jobs.get_import(target["folder"], target["projectId"], import_id)}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/archive", methods=["PUT"])
    def annotation_import_archive(import_id):
        def run():
            # Permission is checked before the body is read.
            _user, target = _importer()
            limits = load_limits()
            if (request.content_length or 0) > limits.upload_bytes:
                raise AnnotationError("The upload is larger than the import limit.", 413)
            request.max_content_length = limits.upload_bytes
            return {"import": jobs.store_archive(target["folder"], target["projectId"], import_id, request.stream)}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/files", methods=["POST"])
    def annotation_import_files(import_id):
        def run():
            _user, target = _importer()
            request.max_content_length = load_limits().upload_bytes
            try:
                uploads = request.files.getlist("files")
            except RequestEntityTooLarge as exc:
                raise AnnotationError("The upload is larger than the import limit.", 413) from exc
            try:
                paths = json.loads(request.form.get("paths") or "null")
            except ValueError:
                paths = None
            if paths is None:
                paths = [upload.filename for upload in uploads]
            if not uploads or not isinstance(paths, list) or len(paths) != len(uploads):
                raise AnnotationError("Send at least one file and one path for each file.", 400)
            return {"import": jobs.store_files(
                target["folder"], target["projectId"], import_id,
                [(path, upload.stream) for path, upload in zip(paths, uploads)])}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/scan", methods=["POST"])
    def annotation_import_scan(import_id):
        def run():
            _user, target = _importer()
            return {"import": jobs.start_scan(target["folder"], target["projectId"], import_id)}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/confirm", methods=["POST"])
    def annotation_import_confirm(import_id):
        def run():
            user, target = _importer()
            return {"import": jobs.confirm_import(target["folder"], target["projectId"], import_id, user["username"], _body())}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/cancel", methods=["POST"])
    def annotation_import_cancel(import_id):
        def run():
            _user, target = _importer()
            return {"import": jobs.cancel_import(target["folder"], target["projectId"], import_id)}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/resume", methods=["POST"])
    def annotation_import_resume(import_id):
        def run():
            _user, target = _importer()
            return {"import": jobs.resume_import(target["folder"], target["projectId"], import_id)}

        return _call(run)

    @app.route("/annotation/imports/<import_id>/issues", methods=["GET"])
    def annotation_import_issues(import_id):
        def run():
            _user, target = _project()
            return jobs.list_issues(
                target["folder"], target["projectId"], import_id, request.args.get("severity"),
                max(0, request.args.get("offset", 0, type=int)), min(500, max(1, request.args.get("limit", 100, type=int))))

        return _call(run)

    @app.route("/annotation/imports/<import_id>/issues.csv", methods=["GET"])
    def annotation_import_report(import_id):
        try:
            _user, target = _project()
            folder, project_id = target["folder"], target["projectId"]
            jobs.list_issues(folder, project_id, import_id, limit=1)
        except (AnnotationError, ProjectError) as exc:
            return _json_error(exc.message, exc.status)

        def rows():
            yield _csv_line(("severity", "problem", "file", "detail", "annotations_not_imported"))
            offset = 0
            while True:
                page = jobs.list_issues(folder, project_id, import_id, offset=offset, limit=1000)["issues"]
                for item in page:
                    yield _csv_line((item["severity"], item["code"], item["file"], item["detail"], item["affected_annotations"]))
                if len(page) < 1000:
                    return
                offset += len(page)

        return Response(rows(), mimetype="text/csv", headers={
            "Content-Disposition": f'attachment; filename="import-report-{import_id[:8]}.csv"'})


def _importer():
    user, target = _project()
    if user.get("role") not in EDIT_ROLES:
        raise AnnotationError("Only maintenance or admin can import datasets.", 403)
    return user, target


def _body():
    body = request.get_json(silent=True)
    if body is None:
        return {}
    if not isinstance(body, dict):
        raise AnnotationError("The request must be a JSON object.", 400)
    return body


def _csv_line(values):
    buffer = io.StringIO()
    # A file name such as =cmd() must not run as a formula in a spreadsheet.
    csv.writer(buffer).writerow(
        ["'" + value if isinstance(value, str) and value[:1] in "=+-@\t\r" and value else value for value in values])
    return buffer.getvalue()
