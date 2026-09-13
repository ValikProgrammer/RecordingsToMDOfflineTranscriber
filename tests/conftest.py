"""Shared pytest setup."""
from __future__ import annotations

import functools
import subprocess
import sys

import pytest

# Touching a real Metal device is enough: mlx_whisper runs `@mx.compile` at import
# time, and with no GPU (headless SSH session, sandboxed shell, VM) that raises a
# C++ error which escapes nanobind into std::terminate and aborts the process.
_PROBE = "import mlx.core as mx; mx.eval(mx.zeros(1))"


@functools.cache
def _metal_available() -> bool:
    """Probe in a subprocess — an abort here would take the test run down with it."""
    try:
        return subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.fixture(scope="session")
def metal_device() -> None:
    """Request in any test that reaches the real mlx-whisper, so the suite stays
    runnable where there's no GPU instead of dying with SIGABRT mid-run."""
    if not _metal_available():
        pytest.skip("no Metal device — importing mlx-whisper here aborts the process")
