"""Tests sign in with accounts of their own, never with the accounts in config/users.json."""

import os
import tempfile

os.environ["AIE_USERS_FILE"] = os.path.join(tempfile.mkdtemp(prefix="test-users-"), "users.json")
for role, password in (("ADMIN", "admin123"), ("MAINTENANCE", "maint123"), ("OPERATOR", "operator123")):
    os.environ[f"AIE_{role}_PASSWORD"] = password
