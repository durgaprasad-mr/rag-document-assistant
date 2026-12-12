import hashlib
import hmac
import json
import os
import re
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

load_dotenv()

bearer = HTTPBearer(auto_error=False)
token_format = re.compile(r"[A-Za-z0-9_-]{32,128}")


def workspace_key(user: str) -> str:
    return hashlib.sha256(user.encode("utf-8")).hexdigest()


def configured_users() -> dict[str, str]:
    users = json.loads(os.getenv("DOCINTEL_USERS", "{}"))
    if not isinstance(users, dict) or not users:
        raise ValueError("DOCINTEL_USERS must map users to unique bearer tokens.")
    if any(
        not user.strip() or not isinstance(token, str) or not token_format.fullmatch(token)
        for user, token in users.items()
    ) or len(set(users.values())) != len(users):
        raise ValueError("DOCINTEL_USERS must map users to unique bearer tokens.")
    return users


def authenticated_workspace(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials and token_format.fullmatch(credentials.credentials):
        try:
            users = configured_users()
        except ValueError:
            raise HTTPException(status_code=503, detail="Authentication is not configured.") from None
        for user, token in users.items():
            if hmac.compare_digest(credentials.credentials, token):
                return workspace_key(user)
    raise HTTPException(
        status_code=401,
        detail="A valid bearer token is required.",
        headers={"WWW-Authenticate": "Bearer"},
    )
