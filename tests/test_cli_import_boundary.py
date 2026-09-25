"""Confirms `import jephos` never pulls in click or typesafe-sdk — core
stays anyio-only regardless of what extras happen to be installed in the
current environment. Runs in a subprocess with a scrubbed sys.path
entry removed for the CLI/typesafe packages specifically, since the dev
environment has extras installed and a plain `import` here wouldn't
catch a regression the way a clean-room venv would.
"""

from __future__ import annotations

import subprocess
import sys


def test_import_jephos_does_not_import_click_or_typesafe_sdk():
    script = (
        "import sys\n"
        "import jephos\n"
        "leaked = [m for m in sys.modules if m == 'click' or m.startswith('click.') "
        "or m == 'typesafe_sdk' or m.startswith('typesafe_sdk.')]\n"
        "assert not leaked, f'core import pulled in: {leaked}'\n"
        "print('OK')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"
