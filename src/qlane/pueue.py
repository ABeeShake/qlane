"""The pueue queue, through its command line."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from typing import Any

from qlane.launchers import describe
from qlane.model import Job, Machine, QlaneError

# pueue stores the submitting shell's whole environment with every task, API keys included. Pass only what is needed.
BASE_ENV = ("HOME", "USER", "LOGNAME", "SHELL", "PATH", "LANG", "LC_ALL", "TERM", "TZ", "TMPDIR",
            "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "DBUS_SESSION_BUS_ADDRESS",
            "DOCKER_HOST", "PUEUE_CONFIG_PATH", "CUDA_PATH", "LD_LIBRARY_PATH")


def _run(args: list[str], env: dict[str, str] | None = None) -> str:
    try:
        p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=60)
    except FileNotFoundError:
        raise QlaneError(f"{args[0]} is not installed") from None
    if p.returncode:
        raise QlaneError(f"{args[0]}: {(p.stderr or p.stdout).strip() or f'exit status {p.returncode}'}")
    return p.stdout


def status() -> dict[str, Any]:
    return json.loads(_run(["pueue", "status", "--json"]))


def groups() -> list[str]:
    return sorted(status()["groups"])


def group_for(job: Job, machine: Machine) -> str:
    return job.group or (machine.gpu_group if job.gpu is not None else machine.cpu_group)


def add_command(job: Job, machine: Machine, command: list[str]) -> list[str]:
    out = ["pueue", "add", "--print-task-id", "--working-directory", job.cwd,
           "--group", group_for(job, machine), "--label", job.label]
    if job.after:
        out += ["--after", *map(str, job.after)]
    return [*out, "--", shlex.join(command)]           # one string, quoted: pueue hands it to a shell


def submit(job: Job, machine: Machine, command: list[str]) -> int:
    group = group_for(job, machine)
    if group not in (known := groups()):
        raise QlaneError(f"pueue has no group {group!r}; available: {', '.join(known)}")
    if missing := [n for n in machine.pass_env if n not in os.environ]:
        raise QlaneError(f"pass_env: {', '.join(missing)} not set in this shell")
    env = {k: os.environ[k] for k in (*BASE_ENV, *machine.pass_env) if k in os.environ}
    return int(_run(add_command(job, machine, command), env).strip())


def cancel(task_id: int) -> str:
    """Remove a waiting task or stop a running one. `pueue kill` alone would leave a container running."""
    task = status()["tasks"].get(str(task_id))
    if task is None:
        raise QlaneError(f"no task {task_id}")
    state = next(iter(task["status"])) if isinstance(task["status"], dict) else task["status"]
    if state == "Done":
        return f"task {task_id} has already finished"
    if state in ("Queued", "Stashed", "Locked"):
        _run(["pueue", "remove", str(task_id)])
        return f"removed waiting task {task_id}"
    if container := describe(task["command"]).container:
        if state == "Paused":
            _run(["pueue", "start", str(task_id)])     # a paused docker client cannot report the container's end
        try:
            _run(["docker", "stop", "--time", "10", container])
            return f"stopped task {task_id} and its container"
        except QlaneError:
            pass                                       # still waiting for GPU memory: no container yet
    _run(["pueue", "kill", str(task_id)])
    return f"stopped task {task_id}"
