"""Unit tests for db.auth authentication and strict per-user DB isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from db.auth import AuthError, AuthManager, get_user_db_path


def test_register_authenticate_and_session_lifecycle(tmp_path: Path) -> None:
    """Verify user signup, PBKDF2 password verification, tokens, and logout."""
    auth = AuthManager(db_path=tmp_path / "users.db")
    u1 = auth.register_user("User1", "secret123")
    assert u1 == "user1"

    with pytest.raises(AuthError):
        auth.register_user("user1", "otherpass")
    with pytest.raises(AuthError):
        auth.register_user("ab", "pass")
    with pytest.raises(AuthError):
        auth.register_user("user2", "12")

    assert auth.authenticate_user("USER1", "secret123") == "user1"
    with pytest.raises(AuthError):
        auth.authenticate_user("user1", "wrongpass")
    with pytest.raises(AuthError):
        auth.authenticate_user("unknown_user", "secret123")

    tok = auth.create_session("user1")
    assert auth.verify_session(tok) == "user1"
    assert auth.verify_session("invalid_token") is None

    auth.revoke_session(tok)
    assert auth.verify_session(tok) is None


def test_per_user_db_paths_are_isolated(tmp_path: Path) -> None:
    """Verify user1 and user2 map to strictly distinct SQLite files."""
    p1 = get_user_db_path("user1", workspaces_dir=tmp_path)
    p2 = get_user_db_path("user2", workspaces_dir=tmp_path)
    assert p1 != p2
    assert p1.name == "user_user1.db"
    assert p2.name == "user_user2.db"
