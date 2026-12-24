"""HTTP API for dataset exports. Everyone can see them. Maintenance and admin can create, download, and remove them."""

from flask import send_file

from annotation import exporting
from annotation.datasets.routes import _body, change, read
from annotation.routes import _confirmed, _json_error, _manager
from annotation.store import AnnotationError
from project_mgmt.storage import ProjectError

BASE = "/annotation/exports"


def register_export_routes(app):
    @app.route(BASE, methods=["GET"])
    def dataset_exports():
        return read(lambda folder, project: {"exports": exporting.list_exports(folder, project)})

    @app.route(f"{BASE}/preview", methods=["POST"])
    def dataset_export_preview():
        body = _body()
        return read(lambda folder, project: {"preview": exporting.preview(folder, project, body)})

    @app.route(BASE, methods=["POST"])
    def dataset_export_start():
        body = _body()

        def run(folder, project, actor):
            _confirmed(body, "Confirm the export first.")
            return {"export": exporting.start_export(folder, project, actor, body)}

        return change(run)

    @app.route(f"{BASE}/<export_id>", methods=["GET"])
    def dataset_export(export_id):
        return read(lambda folder, project: {"export": exporting.get_export(folder, project, export_id)})

    @app.route(f"{BASE}/<export_id>/cancel", methods=["POST"])
    def dataset_export_cancel(export_id):
        return change(lambda folder, project, _actor: {"export": exporting.cancel_export(folder, project, export_id)})

    @app.route(f"{BASE}/<export_id>", methods=["DELETE"])
    def dataset_export_remove(export_id):
        return change(lambda folder, project, _actor: {"export": exporting.remove_file(folder, project, export_id)})

    @app.route(f"{BASE}/<export_id>/download", methods=["GET"])
    def dataset_export_download(export_id):
        try:
            _user, target = _manager()
            path, name = exporting.download(target["folder"], target["projectId"], export_id)
        except (AnnotationError, ProjectError) as exc:
            return _json_error(exc.message, exc.status)
        return send_file(path, mimetype="application/zip", as_attachment=True, download_name=name)
