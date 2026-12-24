"""Dashboard API."""

from flask import jsonify, request

from new_part.auth import current_user
from platform_index.index import PlatformIndex


def register_platform_routes(app, get_connection, return_connection, uses_postgres, station_models):
    index = PlatformIndex(get_connection, return_connection, uses_postgres)

    @app.route("/platform/overview", methods=["GET"])
    def platform_overview():
        if not current_user():
            return jsonify({"success": False, "error": "Please sign in."}), 401
        overview = index.overview()
        overview["totals"]["station_models"] = station_models()
        return jsonify({"success": True, **overview})

    @app.route("/platform/workflow", methods=["GET"])
    def platform_workflow():
        # Imported here because these modules register their own routes first.
        from annotation.datasets.routes import read
        from platform_index.workflow import workflow

        return read(lambda folder, project: workflow(folder, project, request.args.get("dataset")))
