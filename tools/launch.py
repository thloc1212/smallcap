"""Detach one Molab job per dataset/run ID. Only tail runs in the foreground."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def acquire(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def follow(command, log, *, tail_only=False):
    if not shutil.which("tail"):
        raise SystemExit("GNU tail is required for live logs.")
    if tail_only and not log.is_file():
        raise SystemExit(f"No session log yet: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    process = None
    print("Live log:", log, flush=True)
    lock_path = log.with_suffix(".lock")
    with lock_path.open("a") as lock:
        if not tail_only and acquire(lock):
            with log.open("ab") as output:
                output.write(time.strftime("\n--- SmallCap %Y-%m-%d %H:%M:%S UTC ---\n", time.gmtime()).encode())
                output.flush()
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lock.fileno(),),
                )
            print(f"Background job started (PID {process.pid}).", flush=True)
        elif not tail_only:
            print("Job already running. Reattaching to its log.", flush=True)

    # The worker holds the lock after the launcher closes its descriptor.
    # Ctrl+C goes to the viewer's process group, never the detached job.
    print("tail -n 50 -F | Ctrl+C stops only this viewer.", flush=True)
    args = ["tail", "-n", "50", "-F", "-s", "0.2"]
    if process:
        args.append(f"--pid={process.pid}")
    viewer = subprocess.Popen([*args, str(log)])
    try:
        with lock_path.open("a") as probe:
            while viewer.poll() is None:
                if process is not None:
                    # Reap the child so GNU tail sees its PID disappear and drains the file.
                    process.poll()
                elif acquire(probe):
                    fcntl.flock(probe, fcntl.LOCK_UN)
                    # Another terminal started this worker. Its PID may no longer be
                    # available, so wait for the last tail poll after its lock releases.
                    time.sleep(0.5)
                    return 0
                time.sleep(0.2)
        if process is not None and process.poll() is not None:
            return process.returncode
        return viewer.returncode
    finally:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait()




if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["all","tail"])
    parser.add_argument("dataset", choices=["coco"])
    parser.add_argument("run")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",args.run):
        parser.error("Invalid run id")
    log = Path(os.environ["SC_HOME"])/"logs/coco"/(args.run+".log")
    if args.action == "all":
        if not args.run.startswith("base-7m-") and args.run not in {"probe-7m-01", "contrast-7m-01", "joint-7m-01", "decompose-7m-01", "decompose-ft-7m-01", "decompose-ft-7m-02", "crossed-7m-01", "ema-7m-01", "leftjoin-7m-01"}:
            parser.error("Unknown SmallCap run ID")
        for old in log.parent.glob("*.lock"):
            if old == log.with_suffix(".lock") or not old.stem.startswith(("base-7m-", "large-47m-", "probe-7m-", "contrast-7m-", "joint-7m-", "decompose-", "crossed-7m-", "ema-7m-", "leftjoin-7m-")):
                continue
            with old.open("a") as lock:
                if not acquire(lock):
                    raise SystemExit(f"{old.stem} is still active. Stop it before switching.")
    try:
        sys.exit(follow(["bash","tools/molab.sh","worker","coco",args.run],log,
                        tail_only=args.action=="tail"))
    except KeyboardInterrupt:
        print("Viewer stopped. Paste again to reattach or resume.")
