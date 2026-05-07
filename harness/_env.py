# harness/_env.py -- environment fingerprinting, Apache-2.0
from __future__ import annotations

import platform
import sys
from importlib.metadata import version, PackageNotFoundError

_TRACKED_PACKAGES = [
    "anthropic",
    "openai",
    "pyyaml",
    "harness",
]


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def get_env_fingerprint() -> dict:
    packages = {}
    for pkg in _TRACKED_PACKAGES:
        v = _pkg_version(pkg)
        if v is not None:
            packages[pkg] = v

    return {
        "pythonVersion": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": f"{sys.platform}-{platform.machine()}",
        "packages": packages,
    }
