"""Wait until a GPU has enough free memory, then become the job: python -m qlane.wait --gpu 1 --mib 9000 -- command"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

POLL_S = 15


def _smi(gpu: str, *query: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--id={gpu}", *query, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30)
    if out.returncode:
        sys.exit(f"[wait-vram] nvidia-smi failed for GPU {gpu}: {(out.stderr or out.stdout).strip()}")
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def wait(gpu: str, mib: int, timeout: int) -> None:
    def say(text: str) -> None:
        print(f"[wait-vram] GPU {gpu}: {text}", file=sys.stderr, flush=True)

    started, reported = time.monotonic(), float("-inf")
    while True:
        free, total = (int(x) for x in _smi(gpu, "--query-gpu=memory.free,memory.total")[0].split(","))
        if free >= mib:
            say(f"{free} MiB free, {mib} needed; starting")
            return
        if mib > total:
            sys.exit(f"[wait-vram] GPU {gpu} has only {total} MiB in total; {mib} can never be free")
        waited = time.monotonic() - started
        if timeout and waited >= timeout:
            sys.exit(f"[wait-vram] gave up after {waited:.0f}s: GPU {gpu} has {free} MiB free, {mib} needed")
        if waited - reported >= 60:
            users = "; ".join(_smi(gpu, "--query-compute-apps=process_name,used_memory")) or "no compute process listed"
            say(f"{free} MiB free, {mib} needed; waiting (in use by {users})")
            reported = waited
        time.sleep(min(POLL_S, max(1.0, timeout - waited)) if timeout else POLL_S)


def main() -> None:
    p = argparse.ArgumentParser(prog="qlane.wait")
    p.add_argument("--gpu", required=True)
    p.add_argument("--mib", type=int, required=True)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    try:
        wait(a.gpu, a.mib, a.timeout)
        os.execvp(command[0], command)
    except FileNotFoundError as e:
        sys.exit(f"[wait-vram] {e.filename} not found")


if __name__ == "__main__":
    main()
