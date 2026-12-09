"""User authentication and per-user SQLite database isolation helpers.

Provides PBKDF2-HMAC-SHA256 password hashing, cryptographically random bearer
tokens stored in a dedicated auth SQLite database, and strict per-user expense
database path resolution so each user can only access their own records.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3
import sys

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import DATA_DIR, WORKSPACES_DIR, get_logger

logger = get_logger(__name__)

AUTH_DB_PATH: Path = DATA_DIR / "users.db"
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
_PBKDF2_ITERATIONS: int = 200_000
_SESSION_TTL_DAYS: int = 30


class AuthError(Exception):
    """Raised when registration, login, or token validation fails."""


def normalize_username(raw_username: str) -> str:
    """Validate and normalize a username to lowercase canonical form."""
    if not isinstance(raw_username, str):
        raise AuthError("Username must be a string.")
    cleaned = raw_username.strip().lower()
    if not _USERNAME_RE.fullmatch(cleaned):
        raise AuthError(
            "Username must be 3-32 characters using letters, numbers, '.', '_', or '-'."
        )
    return cleaned


def validate_password(password: str) -> str:
    """Ensure user password meets minimum length requirements."""
    if not isinstance(password, str) or len(password) < 4:
        raise AuthError("Password must be at least 4 characters long.")
    if len(password) > 128:
        raise AuthError("Password must be at most 128 characters long.")
    return password


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return digest.hex(), salt.hex()


def get_user_db_path(username: str, workspaces_dir: Path = WORKSPACES_DIR) -> Path:
    """Return the strictly isolated SQLite DB path for one authenticated user."""
    norm = normalize_username(username)
    safe_slug = re.sub(r"[^a-z0-9_-]", "_", norm)
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    return workspaces_dir / f"user_{safe_slug}.db"


class AuthManager:
    """Manages user accounts and session tokens in an isolated auth SQLite DB."""

    def __init__(self, db_path: Path | str = AUTH_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (username) REFERENCES users(username) ON DELETE CASCADE
                );
                """
            )

    def register_user(self, username: str, password: str) -> str:
        """Create a new user account and return the normalized username."""
        norm = normalize_username(username)
        valid_pw = validate_password(password)
        pw_hash, salt_hex = _hash_password(valid_pw)
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash, salt, created_at) VALUES (?, ?, ?, ?)",
                    (norm, pw_hash, salt_hex, now),
                )
        except sqlite3.IntegrityError as exc:
            raise AuthError(f"Username '{norm}' is already registered.") from exc
        logger.info("Registered new user '%s'", norm)
        return norm

    def authenticate_user(self, username: str, password: str) -> str:
        """Verify username and password, returning normalized username on success."""
        norm = normalize_username(username)
        if not isinstance(password, str) or not password:
            raise AuthError("Invalid username or password.")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT username, password_hash, salt FROM users WHERE username = ?",
                (norm,),
            ).fetchone()
        if row is None:
            raise AuthError("Invalid username or password.")
        candidate_hash, _ = _hash_password(password, str(row["salt"]))
        if not hmac.compare_digest(candidate_hash, str(row["password_hash"])):
            raise AuthError("Invalid username or password.")
        return str(row["username"])

    def create_session(self, username: str) -> str:
        """Issue and store a new random bearer token for an authenticated user."""
        norm = normalize_username(username)
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=_SESSION_TTL_DAYS)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, username, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, norm, now.isoformat(), expires.isoformat()),
            )
        return token

    def verify_session(self, token: str | None) -> str | None:
        """Validate a bearer token and return its owner username or None."""
        if not token or not isinstance(token, str):
            return None
        cleaned = token.strip()
        if not cleaned:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT username, expires_at FROM sessions WHERE token = ?",
                (cleaned,),
            ).fetchone()
            if row is None:
                return None
            expires_at = datetime.fromisoformat(str(row["expires_at"]))
            if expires_at < datetime.now(timezone.utc):
                conn.execute("DELETE FROM sessions WHERE token = ?", (cleaned,))
                return None
            return str(row["username"])

    def revoke_session(self, token: str | None) -> None:
        """Revoke an active session token on logout."""
        if not token or not isinstance(token, str):
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
