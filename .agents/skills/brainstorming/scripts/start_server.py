#!/usr/bin/env python3
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


def main():
    args = sys.argv[1:]

    project_dir = None
    bind_host = "127.0.0.1"
    url_host = None
    idle_timeout_minutes = None
    foreground = False

    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--project-dir":
            project_dir = args[i + 1]
            i += 2
        elif arg == "--host":
            bind_host = args[i + 1]
            i += 2
        elif arg == "--url-host":
            url_host = args[i + 1]
            i += 2
        elif arg == "--idle-timeout-minutes":
            idle_timeout_minutes = args[i + 1]
            i += 2
        elif arg == "--open":
            os.environ["BRAINSTORM_OPEN"] = "1"
            i += 1
        elif arg in ("--foreground", "--no-daemon"):
            foreground = True
            i += 1
        elif arg in ("--background", "--daemon"):
            i += 1
        else:
            print(json.dumps({"error": f"Unknown argument: {arg}"}))
            sys.exit(1)

    if not url_host:
        if bind_host in ("127.0.0.1", "localhost"):
            url_host = "localhost"
        else:
            url_host = bind_host

    if idle_timeout_minutes:
        try:
            minutes = int(idle_timeout_minutes)
            if minutes < 1:
                raise ValueError
            os.environ["BRAINSTORM_IDLE_TIMEOUT_MS"] = str(minutes * 60 * 1000)
        except ValueError:
            print(json.dumps({"error": "--idle-timeout-minutes must be a positive integer"}))
            sys.exit(1)

    if "CODEX_CI" in os.environ and not foreground:
        foreground = True

    os.umask(0o077)

    session_id = f"{os.getpid()}-{int(time.time())}"

    if project_dir:
        session_dir = Path(project_dir) / ".agents" / "brainstorm" / session_id
        os.environ["BRAINSTORM_PORT_FILE"] = str(
            Path(project_dir) / ".agents" / "brainstorm" / ".last-port"
        )
        os.environ["BRAINSTORM_TOKEN_FILE"] = str(
            Path(project_dir) / ".agents" / "brainstorm" / ".last-token"
        )
    else:
        session_dir = Path("/tmp") / f"brainstorm-{session_id}"

    state_dir = session_dir / "state"
    content_dir = session_dir / "content"

    content_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    server_id = uuid.uuid4().hex

    pid_file = state_dir / "server.pid"
    log_file = state_dir / "server.log"

    with open(state_dir / "server-instance-id", "w") as f:
        f.write(server_id + "\n")

    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text().strip())
            os.kill(old_pid, signal.SIGTERM)
        except Exception:
            pass
        pid_file.unlink()

    script_dir = Path(__file__).parent
    server_script = script_dir / "server.py"

    env = os.environ.copy()
    env["BRAINSTORM_DIR"] = str(session_dir)
    env["BRAINSTORM_HOST"] = bind_host
    env["BRAINSTORM_URL_HOST"] = url_host
    env["BRAINSTORM_OWNER_PID"] = str(os.getppid())

    cmd = ["python3", str(server_script), f"--brainstorm-server-id={server_id}"]

    if foreground:
        sys.exit(subprocess.run(cmd, env=env).returncode)
    else:
        with open(log_file, "w") as log_out:
            proc = subprocess.Popen(
                cmd, env=env, stdout=log_out, stderr=log_out, start_new_session=True
            )

        pid_file.write_text(str(proc.pid))

        for _ in range(50):
            try:
                with open(log_file) as f:
                    log_content = f.read()
                    if "server-started" in log_content:
                        for line in log_content.splitlines():
                            if "server-started" in line:
                                print(line)
                                sys.exit(0)
            except Exception:
                pass
            time.sleep(0.1)

        print(json.dumps({"error": "Server failed to start within 5 seconds"}))
        sys.exit(1)


if __name__ == "__main__":
    main()
