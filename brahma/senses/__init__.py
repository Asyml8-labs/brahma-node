# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma's senses: hearing (speech-to-text), speaking (text-to-speech) and eyes.

They run in a separate process, the senses host (`brahma-expertd senses`, Rust: native/dataplane/src/senses/), never inside
the node: the node has live gRPC threads, and the host starts child processes (the ears
listener) and loads ONNX models that would compete with the node's compute pool. The node's
front (its dashboard, and speech for the mesh) talks to the host over a Unix socket in BRAHMA_HOME/run (0700 directory, 0600
socket) with a token from a 0600 file, one JSON object per line. docs/voice.md has the details.

    module      what it does
    models      the speech models: where they live, presets for `brahma models add stt|tts|vad|pocket`
    eyes_models the camera's models: `brahma models add camera|vision-perception`
    client      how the CLI, the updater and generation reach the host, and how it is started
    graph       speech models and services as graph facts
"""
from __future__ import annotations

import os
import socket

from ..osplat import WINDOWS
from ..privatefile import brahma_home

# The host listens on a Unix socket, or on a loopback port where Python has none (Windows). Both ask for the token.
UNIX_SOCKET = hasattr(socket, "AF_UNIX") and not WINDOWS


def run_dir() -> str:
    return os.path.join(brahma_home(), "run")


def socket_path() -> str:
    return os.path.join(run_dir(), "senses.sock")


def port_path() -> str:
    """The loopback port, as text, where the host has no Unix socket."""
    return os.path.join(run_dir(), "senses.port")


def token_path() -> str:
    return os.path.join(run_dir(), "senses.token")


def log_path() -> str:
    return os.path.join(run_dir(), "senses.log")
