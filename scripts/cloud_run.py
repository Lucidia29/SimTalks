"""Autonomous cloud batch: power on AutoDL Pro instance, deploy, run, fetch,
power off. Fully unattended; safe to fire at night.

    python scripts/cloud_run.py --cmd "python scripts/t1_repose.py --device cuda" \
        --fetch docs/report_t1_repose [--keep-on]

Requires: ~/.autodl_token, SSH key already authorized on the instance
(scripts/deploy_key.py), tar/scp/ssh on PATH.
"""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
from autodl_power import power_on, power_off, snapshot, list_instances, _rows  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UUID_DEFAULT = "pro-7810da586e4d"


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def _retry(fn, tries=10, delay=12):
    """Call fn(), retrying on transient AutoDL API errors (SSL EOF /
    connection drops). The control-plane API has been intermittently
    dropping SSL handshakes — a single jittered call must not abort the
    whole run. ~2 min of retry window covers the observed jitter bursts."""
    last = None
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:
            last = exc
            log(f"API error ({exc.__class__.__name__}) — retry {k + 1}/{tries}")
            time.sleep(delay)
    raise last


def wait_status(uuid, want, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            rows = _rows(list_instances())
        except Exception as exc:
            log(f"poll error ({exc.__class__.__name__}: {exc}) — retrying")
            time.sleep(10)
            continue
        for it in rows:
            if it.get("uuid") == uuid and it.get("status") == want:
                return True
        time.sleep(10)
    return False


def wait_ssh(host, port, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=10):
                return True
        except OSError:
            time.sleep(10)
    return False


def ssh_args(host, port):
    # keepalive: a dead link must fail fast, not leave the GPU on all night
    return ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=accept-new",
            "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6", f"root@{host}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uuid", default=UUID_DEFAULT)
    ap.add_argument("--cmd", required=True,
                    help="command to run on the instance, from repo root, "
                         "inside the dem conda env")
    ap.add_argument("--fetch", default=None,
                    help="repo-relative dir to scp back after the run")
    ap.add_argument("--keep-on", action="store_true")
    ap.add_argument("--ref", default="HEAD",
                    help="git ref/branch to deploy (default HEAD); lets you "
                         "run a premerge branch without checking it out")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="seconds before aborting the remote command (default "
                         "1800); a hung gate must not burn the instance for hours")
    ap.add_argument("--host", default=None,
                    help="SSH host; bypasses the AutoDL control-plane API "
                         "(power_on/status/snapshot) — use when the API is "
                         "jittering and you have the endpoint + a started "
                         "instance. Implies --keep-on (you manage power).")
    ap.add_argument("--port", type=int, default=None, help="SSH port (with --host)")
    ap.add_argument("--upload", action="append", default=[],
                    help="local:remote file to scp after deploy, before the "
                         "command (e.g. case-data npz too big for git). "
                         "Repeatable.")
    args = ap.parse_args()
    if args.host:
        args.keep_on = True   # given endpoint: caller manages instance power

    uuid = args.uuid
    powered_here = False
    try:
        if args.host:
            host, port = args.host, args.port
            log(f"using given endpoint {host}:{port} (bypass AutoDL API)")
        else:
            st = [it.get("status") for it in _rows(_retry(list_instances))
                  if it.get("uuid") == uuid]
            if not st:
                log(f"instance {uuid} not found"); sys.exit(2)
            if st[0] != "running":
                log(f"power on {uuid} (status={st[0]})")
                _retry(lambda: power_on(uuid))
                powered_here = True
                if not wait_status(uuid, "running", timeout=600):
                    log("power on timeout"); sys.exit(2)
            snap = _retry(lambda: snapshot(uuid)).get("data", {})
            host, port = snap["proxy_host"], int(snap["ssh_port"])
        log(f"ssh endpoint {host}:{port}")
        if not wait_ssh(host, port):
            log("ssh unreachable"); sys.exit(2)

        log(f"deploy repo (git archive {args.ref} — committed state only)")
        tgz = os.path.join(tempfile.gettempdir(), "simtalks.tgz")
        subprocess.run(["git", "archive", "--format=tar.gz",
                        "--prefix=simtalks/", "-o", tgz, args.ref],
                       cwd=REPO, check=True)
        subprocess.run(["scp", "-P", str(port), "-o", "BatchMode=yes",
                        "-o", "StrictHostKeyChecking=accept-new", tgz,
                        f"root@{host}:/root/"], check=True)

        for spec in args.upload:
            local, _, rpath = spec.partition(":")
            if not rpath:
                rpath = "/root/" + os.path.basename(local)
            log(f"upload {local} -> {rpath}")
            subprocess.run(["scp", "-P", str(port), "-o", "BatchMode=yes",
                            local, f"root@{host}:{rpath}"], check=True)

        remote = ("cd /root && tar xzf simtalks.tgz && cd simtalks && "
                  "sed -i 's/\\r$//' gates/gate_gpu.sh && "
                  "source /root/miniconda3/etc/profile.d/conda.sh && "
                  "(conda activate dem 2>/dev/null || conda create -y -n dem python=3.11) && "
                  "conda activate dem && pip install -q -e . && "
                  + args.cmd)
        log(f"run: {args.cmd}")
        try:
            rc = subprocess.run(ssh_args(host, port) + [remote],
                                timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            log(f"REMOTE TIMEOUT (>{args.timeout}s) — aborting, instance will "
                f"power off in finally. A gate this slow means a hung test.")
            rc = 124
        log(f"remote exit code {rc}")

        if args.fetch:
            log(f"fetch {args.fetch}")
            os.makedirs(os.path.join(REPO, args.fetch), exist_ok=True)
            subprocess.run(["scp", "-P", str(port), "-o", "BatchMode=yes",
                            "-o", "StrictHostKeyChecking=accept-new", "-r",
                            f"root@{host}:/root/simtalks/{args.fetch}/.",
                            os.path.join(REPO, args.fetch)], check=False)
        sys.exit(rc)
    finally:
        if not args.keep_on:
            log(f"power off {uuid}")
            try:
                power_off(uuid)
            except Exception as exc:
                log(f"POWER OFF FAILED ({exc}) — check the console/app!")


if __name__ == "__main__":
    main()
