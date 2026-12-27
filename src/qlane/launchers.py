"""Turn a job into the exact command that runs it. Pure functions: no processes are started here."""

from __future__ import annotations

import os
import re
import shlex
import sys
from dataclasses import dataclass

from qlane.model import Job, Launcher, Machine, Memory, QlaneError, check

CONTAINER = re.compile(r"qlane-[A-Za-z0-9_-]+")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def build(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    check(job, machine)
    try:
        builder = {"systemd": _systemd, "docker": _docker, "plain": _plain}[launcher.type]
    except KeyError:
        raise QlaneError(f"launcher {launcher.name}: unknown type {launcher.type!r}") from None
    command = builder(job, machine, launcher)
    if job.wait_vram:
        return [sys.executable, "-m", "qlane.wait", f"--gpu={job.gpu}", f"--mib={job.wait_vram}",
                f"--timeout={job.wait_timeout}", "--", *command]
    return command


def _host_env(job: Job, machine: Machine) -> list[str]:
    # nvidia-smi numbers GPUs by PCI bus, CUDA by speed unless told otherwise: without CUDA_DEVICE_ORDER,
    # "GPU 1" can be a different card than the one nvidia-smi calls 1.
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": job.gpu or ""}
    env |= dict.fromkeys(THREAD_VARS, str(job.threads))
    if machine.data_dir:
        env[machine.data_env] = machine.data_dir
    env |= dict(job.env)
    return ["env", *(f"{k}={v}" for k, v in env.items())]


def _priority(launcher: Launcher) -> list[str]:
    out = ["nice", "-n", str(launcher.nice)] if launcher.nice else []
    if launcher.io_level is not None:
        out += ["ionice", "-c", "2", "-n", str(launcher.io_level)]
    return out


def _plain(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    return [*_priority(launcher), *_host_env(job, machine), *job.command]


def _systemd(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    # systemd-run expands $NAME in arguments by default, which would silently change the command.
    cmd = ["systemd-run", "--user", "--scope", "--collect", "--quiet", "--expand-environment=no", f"--unit={job.unit}"]
    if launcher.slice:
        cmd.append(f"--slice={launcher.slice}")
    cmd += [
        "-p", f"CPUQuota={job.threads * 100}%",
        "-p", f"MemoryMax={job.memory}",
        "-p", "MemorySwapMax=0",
        "-p", f"TasksMax={job.pids or machine.max_pids}",
    ]
    return [*cmd, *_plain(job, machine, launcher)]


def _docker(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    if not launcher.image:
        raise QlaneError(f"launcher {launcher.name}: set image")
    for path in filter(None, (job.cwd, machine.data_dir)):
        if ":" in path:
            raise QlaneError(f"Docker cannot mount a path containing ':': {path}")
    cmd = [
        "docker", "run", "--rm", "--init", "--name", job.unit,
        "--user", f"{os.getuid()}:{os.getgid()}",
        f"--network={launcher.network}",
        "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--tmpfs", f"/tmp:rw,nosuid,size={launcher.tmpfs_size}",
        f"--cpus={job.threads}",
        f"--memory={job.memory}", f"--memory-swap={job.memory}",      # equal values: no swap
        f"--pids-limit={job.pids or machine.max_pids}",
    ]
    if job.interactive:
        cmd.append("-it")
    if job.gpu is None:
        cmd += ["-e", "CUDA_VISIBLE_DEVICES="]
    elif launcher.gpu_flag == "cdi":
        cmd += ["--device", f"nvidia.com/gpu={job.gpu}"]
    else:
        cmd += ["--gpus", f"device={job.gpu}"]
    for var in THREAD_VARS:
        cmd += ["-e", f"{var}={job.threads}"]
    if machine.data_dir:
        cmd += ["-v", f"{machine.data_dir}:{launcher.data_mount}:rw", "-e", f"{machine.data_env}={launcher.data_mount}"]
    for name in machine.pass_env:
        cmd += ["-e", name]                                           # by name: the value stays out of the command
    for k, v in job.env:
        cmd += ["-e", f"{k}={v}"]
    cmd += [*launcher.extra_args, "-v", f"{job.cwd}:{launcher.workspace}:rw", "-w", launcher.workspace]
    return [*cmd, launcher.image, *job.command]


@dataclass(frozen=True)
class Running:
    """What a queued command line says about its job."""

    command: str                       # the job's own command, without the launcher in front
    container: str | None = None
    threads: int | None = None
    memory: Memory | None = None
    gpu: str | None = None


def describe(line: str) -> Running:
    """Read back a command built here. Any other command is returned as it is."""
    try:
        words = shlex.split(line)
    except ValueError:
        return Running(line)
    if words[1:3] == ["-m", "qlane.wait"] and "--" in words:
        words = words[words.index("--") + 1:]
    head = words[:5]
    if head == ["docker", "run", "--rm", "--init", "--name"] and len(words) > 5 and CONTAINER.fullmatch(words[5]):
        end = words.index("-w") + 3 if "-w" in words else 6        # the image follows the directory
        launcher, rest, container = words[:end], words[end:], words[5]
    elif words[:3] == ["systemd-run", "--user", "--scope"] and "env" in words:
        end = words.index("env") + 1
        while end < len(words) and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", words[end]):
            end += 1
        launcher, rest, container = words[:end], words[end:], None
    else:
        return Running(line)
    found: dict[str, str] = {}
    for word in launcher:
        for prefix in ("CPUQuota=", "MemoryMax=", "CUDA_VISIBLE_DEVICES=", "--cpus=", "--memory=", "nvidia.com/gpu=",
                       "device="):
            if word.startswith(prefix):
                found.setdefault(prefix, word.removeprefix(prefix))
    threads = found.get("--cpus=") or found.get("CPUQuota=", "").removesuffix("00%")
    memory = found.get("--memory=") or found.get("MemoryMax=")
    gpu = found.get("nvidia.com/gpu=") or found.get("device=") or found.get("CUDA_VISIBLE_DEVICES=")
    return Running(shlex.join(rest), container, int(threads) if threads.isdigit() else None,
                   Memory.parse(memory) if memory else None, gpu or None)
