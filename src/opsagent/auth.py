"""Who is calling. Identities come from bearer tokens held by the server, never from the request body.

Both sides of an approval are authenticated: if only the approver were, an approver could file a
request under an invented name and then approve it.
"""

from __future__ import annotations

import logging
import secrets
from typing import Literal

from fastapi import HTTPException

from .config import Settings

logger = logging.getLogger("opsagent.auth")

Role = Literal["requester", "approver"]


class Authenticator:
    def __init__(self, settings: Settings) -> None:
        self.demo = settings.insecure_demo_mode
        self._tokens: dict[Role, dict[str, str]] = {
            "requester": {name: token.get_secret_value() for name, token in settings.requester_tokens.items()},
            "approver": {name: token.get_secret_value() for name, token in settings.approver_tokens.items()},
        }
        if self.demo:
            logger.warning("INSECURE DEMO MODE: names are self-declared, so anyone can approve anything")
        for role, tokens in self._tokens.items():
            if not self.demo and not tokens:
                logger.warning("no %s tokens configured: every %s call will be refused", role, role)

    def identify(self, role: Role, authorization: str | None, claimed: str | None) -> str:
        """Return the caller's identity, or raise 401 (unknown caller) / 400 (name sent in the wrong mode)."""
        if self.demo:
            if claimed is None:
                raise HTTPException(400, f"demo mode: the {role}'s name is required")
            return claimed.strip()
        name = self._lookup(role, authorization)
        if name is None:
            raise HTTPException(
                401, f"a valid {role} token is required (Authorization: Bearer ...)",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if claimed is not None:
            raise HTTPException(400, "do not send a name: your identity comes from your token")
        return name

    def require_any(self, authorization: str | None) -> None:
        if not self.demo and not (self._lookup("requester", authorization) or self._lookup("approver", authorization)):
            raise HTTPException(401, "a valid token is required", headers={"WWW-Authenticate": "Bearer"})

    def _lookup(self, role: Role, authorization: str | None) -> str | None:
        scheme, _, presented = (authorization or "").partition(" ")
        if scheme.lower() != "bearer":
            return None
        found = None
        for name, token in self._tokens[role].items():  # no early exit: timing must not depend on the match
            if secrets.compare_digest(presented.strip().encode(), token.encode()):
                found = name
        return found
