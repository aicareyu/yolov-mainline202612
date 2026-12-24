"""HTTP API for automatic annotation from samples. Operators can read; maintenance and admin can start and stop it."""

from annotation.autolabel import jobs
from annotation.datasets.routes import BASE, _body, change, read
from annotation.routes import _confirmed


def register_autolabel_routes(app):
    @app.route(f"{BASE}/auto", methods=["GET"])
    def autolabel_overview(dataset_id):
        return read(lambda folder, project: {"auto": jobs.overview(folder, project, dataset_id)})

    @app.route(f"{BASE}/auto", methods=["POST"])
    def autolabel_start(dataset_id):
        body = _body()

        def run(folder, project, actor):
            _confirmed(body, "Confirm the automatic annotation.")
            return {"auto": jobs.start(folder, project, dataset_id, actor, body)}

        return change(run)

    @app.route(f"{BASE}/auto/cancel", methods=["POST"])
    def autolabel_cancel(dataset_id):
        return change(lambda folder, project, _actor: {"auto": jobs.cancel(folder, project, dataset_id)})
