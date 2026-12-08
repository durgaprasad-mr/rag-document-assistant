import hashlib
import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from backend.app import owner


class WorkspaceConfigTests(unittest.TestCase):
    def test_config_encodings(self):
        key = "x" * 40
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=key)
        raw = json.dumps({"test": key})
        for value in (raw, "  " + raw + "\n", json.dumps(raw)):
            with self.subTest(value=value), patch.dict("os.environ", {"WORKSPACE_KEYS": value}):
                self.assertEqual(owner(credentials), hashlib.sha256(b"test").hexdigest())

    def test_invalid_configuration(self):
        for value in ("broken", "[]", "null"):
            with self.subTest(value=value), patch.dict("os.environ", {"WORKSPACE_KEYS": value}):
                with self.assertRaises(HTTPException) as error:
                    owner(None)
                self.assertEqual(error.exception.status_code, 503)

    def test_wrong_key(self):
        with patch.dict("os.environ", {"WORKSPACE_KEYS": json.dumps({"test": "x" * 40})}):
            with self.assertRaises(HTTPException) as error:
                owner(HTTPAuthorizationCredentials(scheme="Bearer", credentials="y" * 40))
            self.assertEqual(error.exception.status_code, 401)
