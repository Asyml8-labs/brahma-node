# SPDX-License-Identifier: AGPL-3.0-only
"""Accounts: who may use a node served to a team, how they sign in, and their sessions.

One JSON file, BRAHMA_HOME/auth/accounts.json (mode 0600, in a 0700 directory), kept by the Rust
store the node's team listener signs people in with (native/dataplane/src/auth/store.rs, through
brahma._native.AuthStore). This is the `brahma remote ...` CLI's view of it: the same rules, one
implementation.

    users       {uid: {id, name, email, role: "owner"|"member", created, last_seen}}
    identities  {"google:<sub>": uid, "passkey:<credential id>": uid, ...}
    passkeys    {credential id: {uid, public_key, sign_count, transports, aaguid, name, created, last_used}}
    invites     {sha256(token): {role, created, expires, by, note, ref}}       (single use)
    sessions    {sha256(token): {uid, created, seen, expires, method, ip, ua, ref}}
    service_tokens {sha256(token): {id, name, scope: "chat", created, expires, by, last_used}}

Only hashes of invite, session and service tokens are kept, so the file alone does not let anyone
in. Rules every caller gets: an identity belongs to one account; a node always keeps an owner;
removing an account ends its sessions and forgets its sign-in methods.
"""
from __future__ import annotations

import json
import os

from .. import _native
from . import config

ROLES = ("owner", "member")
SERVICE_PREFIX = "bst_"                # what a service token starts with, so it is easy to spot in a leak scan


class StoreError(ValueError):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _raw(fn, *a):
    try:
        return fn(*a)
    except _native.AuthStoreError as e:
        msg, status = e.args if len(e.args) == 2 else (str(e), 500)
        raise StoreError(msg, status) from None


def _call(fn, *a):
    """A store call whose answer is JSON text."""
    out = _raw(fn, *a)
    return json.loads(out) if isinstance(out, str) else out


class FileStore:
    """The account store in BRAHMA_HOME/auth/accounts.json (or `path`)."""

    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(config.auth_dir(), "accounts.json")
        self._s = _native.AuthStore(self.path)

    # -- users -----------------------------------------------------------------------------
    def users(self) -> list[dict]:
        """Every account with the sign-in methods it uses, owners first."""
        return _call(self._s.users)

    def user(self, uid: str) -> dict | None:
        return _call(self._s.user, uid)

    def create_user(self, role: str, name: str = "", email: str = "", uid: str | None = None) -> dict:
        return _call(self._s.create_user, role, name, email, uid)

    def set_role(self, uid: str, role: str) -> dict:
        return _call(self._s.set_role, uid, role)

    def rename(self, uid: str, name: str) -> dict:
        return _call(self._s.rename, uid, name)

    def remove_user(self, uid: str) -> None:
        _call(self._s.remove_user, uid)

    def link(self, key: str, uid: str) -> None:
        _call(self._s.link, key, uid)

    def unlink(self, uid: str, key: str) -> None:
        _call(self._s.unlink, uid, key)

    def user_for_identity(self, key: str) -> dict | None:
        return _call(self._s.user_for_identity, key)

    # -- invites ---------------------------------------------------------------------------
    def create_invite(self, role: str, by: str, days: float = 7, note: str = "") -> str:
        return _raw(self._s.create_invite, role, by, float(days), note)

    def invite(self, token: str) -> dict | None:
        return _call(self._s.invite, token) if isinstance(token, str) else None

    def use_invite(self, token: str) -> dict | None:
        return _call(self._s.use_invite, token) if isinstance(token, str) else None

    def invites(self) -> list[dict]:
        return _call(self._s.invites)

    def revoke_invite(self, ref: str) -> None:
        _call(self._s.revoke_invite, ref)

    # -- sessions --------------------------------------------------------------------------
    def create_session(self, uid: str, method: str, ip: str, ua: str, days: float) -> str:
        return _raw(self._s.create_session, uid, method, ip, ua, float(days))

    def session(self, token: str, idle_days: float) -> tuple[dict, dict] | None:
        got = _call(self._s.session, token, float(idle_days))
        return tuple(got) if got else None

    def end_session(self, token: str) -> None:
        _call(self._s.end_session, token)

    # -- service tokens --------------------------------------------------------------------
    def create_service_token(self, name: str, by: str, days: float = 365) -> tuple[str, dict]:
        token, rec = _call(self._s.create_service_token, name, by, float(days))
        return token, rec

    def service_token(self, token: str) -> dict | None:
        return _call(self._s.service_token, token) if isinstance(token, str) else None

    def service_tokens(self) -> list[dict]:
        return _call(self._s.service_tokens)

    def revoke_service_token(self, ref: str) -> None:
        _call(self._s.revoke_service_token, ref)
