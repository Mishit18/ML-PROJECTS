"""Optional API-key protection for local/container deployment."""

from __future__ import annotations

import hmac
import os
from typing import Annotated

from fastapi import Header, HTTPException, status


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    configured_key = os.getenv("CREDIT_API_KEY")
    if not configured_key:
        return
    if x_api_key is None or not hmac.compare_digest(x_api_key, configured_key):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid or missing API key")


def require_reviewer_role(x_reviewer_key: Annotated[str | None, Header()] = None) -> None:
    """Optional local reviewer boundary; production needs identity-provider roles."""
    configured_key = os.getenv("CREDIT_REVIEWER_API_KEY")
    if not configured_key:
        return
    if x_reviewer_key is None or not hmac.compare_digest(x_reviewer_key, configured_key):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="reviewer role required")
