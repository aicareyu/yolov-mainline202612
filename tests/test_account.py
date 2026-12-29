"""Changing the own password: rules, storage, and what happens to other sign-ins."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app
from new_part import auth

OLD, NEW = "first-password", "a much better one"


class PasswordTests(unittest.TestCase):
    def setUp(self):
        self.file = Path(tempfile.mkdtemp(prefix="users-")) / "users.json"
        users = {name: {"username": name, "role": name, "salt": "s", "password_hash": auth._hash(OLD, "s")} for name in ("admin", "operator")}
        self.file.write_text(json.dumps(users))
        for item in (patch.object(auth, "USERS_FILE", str(self.file)), patch("new_part.routes.audit")):
            self.audit = item.start()
            self.addCleanup(item.stop)

    def login(self, password=OLD, name="operator"):
        client = app.app.test_client()
        return client, client.post("/auth/login", json={"username": name, "password": password}).get_json()["success"]

    def change(self, client, status=200, **body):
        answer = client.post("/auth/password", json={"current": OLD, "new": NEW, **body})
        self.assertEqual(answer.status_code, status, answer.get_json())
        return answer.get_json()

    def signed_in(self, client):
        return client.get("/auth/me").get_json()["authenticated"]

    def test_a_new_password_replaces_the_old_one(self):
        client, other, admin = self.login()[0], self.login()[0], self.login(name="admin")[0]
        self.change(client)
        self.assertEqual([self.login()[1], self.login(NEW)[1], self.login(name="admin")[1]], [False, True, True])
        self.assertEqual([self.signed_in(item) for item in (client, other, admin)], [True, False, True])
        self.assertEqual(other.get("/projects").status_code, 401)
        text = self.file.read_text()
        self.assertNotIn(NEW, text)
        self.assertNotIn(auth._hash(NEW, "s"), text)
        self.assertEqual(json.loads(text)["operator"]["role"], "operator")
        if os.name != "nt":  # Windows has no such permission bits.
            self.assertEqual(os.stat(self.file).st_mode & 0o077, 0)
        self.assertNotIn(NEW, str(self.audit.call_args_list))
        self.change(client, current=NEW, new="and one more time")
        self.assertTrue(self.login("and one more time")[1])

    def test_refused_changes_keep_the_password(self):
        client, before = self.login()[0], self.file.read_text()
        for body, status in (({"current": "wrong"}, 403), ({"current": None}, 403), ({"new": "short"}, 400), ({"new": OLD}, 400), ({"new": None}, 400),
                             ({"new": ["x"] * 9}, 400), ({"new": "x" * 201}, 400), ({"new": " " * 9}, 400)):
            with self.subTest(str(body)[:40]):
                self.assertTrue(self.change(client, status, **body)["error"])
        self.change(app.app.test_client(), 401)
        self.assertEqual(client.post("/auth/password", json=[1]).status_code, 403)
        self.assertEqual(self.file.read_text(), before)
        self.assertTrue(self.signed_in(client))


if __name__ == "__main__":
    unittest.main()
