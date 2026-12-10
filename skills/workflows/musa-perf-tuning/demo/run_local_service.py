"""Run one loopback service and its load command in owned process groups."""

import argparse
from http.client import HTTPConnection
import os
import signal
import socket
import subprocess
import sys
import time


def loopback_env():
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    return env


def group_exists(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(process):
    for sig, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=grace)
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            process.poll()
            if not group_exists(process.pid):
                return
            time.sleep(0.1)
    raise RuntimeError(f"process group {process.pid} still present after cleanup")


def wait_healthy(server, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (status := server.poll()) is not None:
            raise RuntimeError(f"service exited before readiness (rc={status})")
        connection = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            connection.request("GET", "/health")
            if connection.getresponse().status == 200 and server.poll() is None:
                return
        except OSError:
            pass
        finally:
            connection.close()
        time.sleep(0.25)
    raise TimeoutError("service did not return HTTP 200 on /health")


def interrupted(sig, _frame):
    raise InterruptedError(f"received {signal.Signals(sig).name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument(
        "--ready-timeout", type=int, default=360,
        help="readiness budget in seconds (default: %(default)s)",
    )
    parser.add_argument("--load-timeout", type=int, default=90)
    parser.add_argument("commands", nargs=argparse.REMAINDER, metavar="-- SERVER -- LOAD")
    args = parser.parse_args()
    commands = args.commands
    if commands[:1] == ["--"]:
        commands = commands[1:]
    if commands.count("--") != 1:
        parser.error("use -- SERVER [args...] -- LOAD [args...]")
    separator = commands.index("--")
    server_cmd, load_cmd = commands[:separator], commands[separator + 1:]
    if not server_cmd or not load_cmd:
        parser.error("both commands are required")
    if not 1 <= args.port <= 65535 or min(args.ready_timeout, args.load_timeout) <= 0:
        parser.error("port and deadlines must be valid positive values")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    env = loopback_env()
    # start_new_session runs setsid() before exec. The child's PID is its PGID and SID.
    server = subprocess.Popen(server_cmd, start_new_session=True, env=env)
    try:
        print(f"service_pgid={server.pid}", file=sys.stderr, flush=True)
        wait_healthy(server, args.port, args.ready_timeout)
        load = subprocess.Popen(load_cmd, start_new_session=True, env=env)
        try:
            status = load.wait(timeout=args.load_timeout)
            if status != 0:
                raise subprocess.CalledProcessError(status, load_cmd)
            if (status := server.poll()) is not None:
                raise RuntimeError(f"service exited during load (rc={status})")
        finally:
            stop_group(load)
    finally:
        stop_group(server)


if __name__ == "__main__":
    main()
