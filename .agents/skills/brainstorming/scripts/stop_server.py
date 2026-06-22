#!/usr/bin/env python3
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print(json.dumps({"error": "Usage: python stop_server.py <session_dir>"}))
        sys.exit(1)

    session_dir = Path(sys.argv[1])
    state_dir = session_dir / "state"
    pid_file = state_dir / "server.pid"
    server_id_file = state_dir / "server-instance-id"

    def mark_stopped(reason):
        info_file = state_dir / "server-info"
        if info_file.exists():
            info_file.unlink()
        stopped_file = state_dir / "server-stopped"
        stopped_file.write_text(
            json.dumps({"reason": reason, "timestamp": int(time.time())}) + "\n"
        )

    if not pid_file.exists():
        print(json.dumps({"status": "not_running"}))
        sys.exit(0)

    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        print(json.dumps({"status": "stale_pid"}))
        sys.exit(0)

    try:
        os.kill(pid, 0)
    except OSError:
        pid_file.unlink()
        server_id_file.unlink()
        mark_stopped("stale_pid")
        print(json.dumps({"status": "stale_pid"}))
        sys.exit(0)

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

    for _ in range(20):
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except OSError:
            break
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    try:
        os.kill(pid, 0)
        print(json.dumps({"status": "failed", "error": "process still running"}))
        sys.exit(1)
    except OSError:
        pass

    pid_file.unlink(missing_ok=True)
    server_id_file.unlink(missing_ok=True)
    (state_dir / "server.log").unlink(missing_ok=True)

    mark_stopped("stop_server.py")

    if str(session_dir).startswith("/tmp"):
        shutil.rmtree(session_dir, ignore_errors=True)

    print(json.dumps({"status": "stopped"}))


if __name__ == "__main__":
    main()
