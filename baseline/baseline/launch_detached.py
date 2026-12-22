"""Start a long shell pipeline in its own session so it survives the launching terminal or agent.

    .venv/bin/python -I baseline/launch_detached.py <log file> "<shell command>"

The command runs under `caffeinate -i` (the Mac stays awake) with stdout and stderr appended to the log;
its PID is written next to the log as <log>.pid. A final line "exit <code>" marks completion.
"""

import subprocess
import sys
from pathlib import Path

log, cmd = Path(sys.argv[1]).resolve(), sys.argv[2]
log.parent.mkdir(parents=True, exist_ok=True)
wrapped = f'caffeinate -i sh -c {cmd!r}; echo "exit $?"'
with open(log, "a") as out:
    p = subprocess.Popen(["sh", "-c", wrapped], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=Path(__file__).resolve().parents[2])
log.with_suffix(log.suffix + ".pid").write_text(str(p.pid))
print(f"started pid {p.pid}, logging to {log}")
