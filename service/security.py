import os
import secrets
from datetime import UTC, datetime, timedelta
from hmac import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from .schemas import Token

oauth = OAuth2PasswordBearer(tokenUrl="/auth/token")


def settings():
    secret = os.environ.get("JWT_SECRET", "")
    password = os.environ.get("ADMIN_PASSWORD", "")
    if len(secret) < 32 or not password:
        raise RuntimeError("Set JWT_SECRET (at least 32 characters) and ADMIN_PASSWORD")
    return secret, password


def denied():
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def token(form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    secret, password = settings()
    if form.username != "admin" or not compare_digest(
        form.password.encode(), password.encode()
    ):
        raise denied()
    claims = {
        "sub": "admin",
        "exp": datetime.now(UTC) + timedelta(minutes=30),
        "jti": secrets.token_hex(12),
    }
    return Token(access_token=jwt.encode(claims, secret, algorithm="HS256"))


def require_admin(encoded: str = Depends(oauth)):
    try:
        user = jwt.decode(
            encoded,
            settings()[0],
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
    except jwt.InvalidTokenError as exc:
        raise denied() from exc
    if user["sub"] != "admin":
        raise HTTPException(403, "Нужны права администратора")
