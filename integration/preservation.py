"""Verify that the original project artifacts have not been altered."""

import hashlib
import json
from functools import lru_cache

from .config import MANIFEST_PATH, PROJECT_ROOT


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def check() -> dict:
    """Compare current hashes with the manifest taken before integration work."""

    if not MANIFEST_PATH.exists():
        return {
            "ok": False,
            "status": "CHANGED",
            "error": f"Manifest not found: {MANIFEST_PATH}",
            "checked": 0,
            "mismatch_count": 0,
            "missing_count": 0,
            "mismatches": [],
            "missing": [],
        }

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "status": "CHANGED",
            "error": str(exc),
            "checked": 0,
            "mismatch_count": 0,
            "missing_count": 0,
            "mismatches": [],
            "missing": [],
        }

    mismatches = []
    missing = []
    checked = 0
    for relative, expected in sorted(manifest.items()):
        path = PROJECT_ROOT / relative
        if not path.exists():
            missing.append(relative)
            continue
        checked += 1
        actual = _sha256(path)
        if actual != expected:
            mismatches.append(
                {"file": relative, "expected": expected, "actual": actual}
            )

    if mismatches:
        status = "CHANGED"
    elif missing:
        status = "LOCAL DATA MISSING"
    else:
        status = "UNCHANGED"

    return {
        "ok": not mismatches and not missing,
        "status": status,
        "manifest": str(MANIFEST_PATH.relative_to(PROJECT_ROOT)),
        "checked": checked,
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "mismatches": mismatches,
        "missing": missing,
    }
