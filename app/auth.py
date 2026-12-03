# app/auth.py
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hmac
import logging
import re
from typing import Any
from uuid import UUID

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt import InvalidTokenError
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, Field, field_validator

from app import db
from app.config import settings

logger = logging.getLogger(__name__)

# Pins HS256 explicitly so token headers cannot downgrade or switch the signing algorithm
_JWT_ALGORITHM = "HS256"
# Enforces a minimum password length to reject trivially guessable credentials
_MIN_PASSWORD_LENGTH = 8
# Rejects malformed email strings without requiring extra validation packages
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_ph = PasswordHasher()
# Uses auto_error=False so missing Authorization headers return 401 instead of FastAPI's default 403
_bearer_scheme = HTTPBearer(auto_error=False)

router = APIRouter(prefix="/auth", tags=["auth"])


# --- Schemas ---


class SignupRequest(BaseModel):
    email: str
    password: str = Field(min_length=_MIN_PASSWORD_LENGTH)
    signup_code: str | None = None

    @field_validator("email")
    @classmethod
    def normalize_and_validate_email(cls, value: str) -> str:
        email = value.strip().lower()
        if not _EMAIL_RE.match(email):
            raise ValueError("Invalid email address")
        return email


class LoginRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class UserOut(BaseModel):
    id: UUID
    email: str
    created_at: datetime


class AuthResponse(BaseModel):
    token: str
    user: UserOut


# --- Password & JWT Helpers ---


def _hash_password(password: str) -> str:
    return _ph.hash(password)


def _verify_password(password_hash: str, password: str) -> bool:
    try:
        return _ph.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def _create_access_token(user_id: UUID | str) -> str:
    now = datetime.now(timezone.utc)
    # Bounds token lifetime using JWT_EXPIRE_MINUTES from settings
    expires_at = now + timedelta(minutes=settings.jwt_expire_minutes)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "iat": now,
        "exp": expires_at,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=_JWT_ALGORITHM)


def _decode_access_token(token: str) -> UUID:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[_JWT_ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
        return UUID(str(payload["sub"]))
    except (InvalidTokenError, KeyError, ValueError) as exc:
        logger.debug("JWT verification failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


# --- Dependency ---


async def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict[str, Any]:
    """Validate Authorization: Bearer <token> and return the matching user row."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = _decode_access_token(credentials.credentials)
    user = await db.get_user(user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


# --- Routes ---


@router.post("/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def signup(body: SignupRequest) -> AuthResponse:
    if settings.signup_code is not None:
        provided = (body.signup_code or "").strip()
        if not hmac.compare_digest(provided, settings.signup_code):
            logger.warning("Signup rejected due to invalid signup code")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid signup code",
            )

    # Offloads CPU-heavy Argon2 hashing so the single uvicorn worker stays responsive
    password_hash = await asyncio.to_thread(_hash_password, body.password)
    try:
        user = await db.create_user(body.email, password_hash)
    except UniqueViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        ) from exc

    logger.info("Created user %s", user["id"])
    return AuthResponse(token=_create_access_token(user["id"]), user=UserOut(**user))


@router.post("/login", response_model=AuthResponse)
async def login(body: LoginRequest) -> AuthResponse:
    user = await db.get_user_by_email(body.email)
    valid = False
    if user is not None:
        valid = await asyncio.to_thread(
            _verify_password, user["password_hash"], body.password
        )

    if not valid or user is None:
        logger.warning("Failed login attempt")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    logger.info("User %s logged in", user["id"])
    return AuthResponse(
        token=_create_access_token(user["id"]),
        user=UserOut(
            id=user["id"],
            email=user["email"],
            created_at=user["created_at"],
        ),
    )


@router.get("/me", response_model=UserOut)
async def me(user: dict[str, Any] = Depends(current_user)) -> UserOut:
    return UserOut(**user)