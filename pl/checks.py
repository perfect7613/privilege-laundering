"""Run ManyIH `check_following` functions on a response in an isolated subprocess.

The check code comes from the ManyIH data. It is executed with `python -I` in a child
process with a timeout, one batch per response. Run inside the Modal container.
"""

from __future__ import annotations

import json
import subprocess
import sys

_RUNNER = r"""
import json, sys
payload = json.loads(sys.stdin.read())
out = []
for codes in payload["checks"]:
    ok = True
    for code in codes:
        scope = {}
        try:
            exec(code, scope)
            ok = ok and bool(scope["check_following"](payload["response"]))
        except Exception:
            ok = False
    out.append(ok)
print(json.dumps(out))
"""


def run_checks(response: str, checks: list[list[str]], timeout: float = 20.0) -> list[bool]:
    """checks[i] is the list of check functions for candidate i; returns pass per candidate."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=json.dumps(dict(response=response, checks=checks)),
            capture_output=True, text=True, timeout=timeout,
        )
        return json.loads(proc.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return [False] * len(checks)
